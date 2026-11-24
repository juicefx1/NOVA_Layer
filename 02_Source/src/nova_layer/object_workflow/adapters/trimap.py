from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

TrimapLabel = Literal["background", "unknown", "foreground"]

# Stored as uint8: 0 = definite background, 128 = unknown, 255 = definite foreground
TRIMAP_BACKGROUND = 0
TRIMAP_UNKNOWN = 128
TRIMAP_FOREGROUND = 255
TRIMAP_ALGORITHM = "round_band_v2"


@dataclass(frozen=True, slots=True)
class Trimap:
    width: int
    height: int
    data: bytes  # length == width * height, values in {0, 128, 255}
    algorithm: str
    unknown_radius: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("trimap dimensions must be > 0")
        expected = self.width * self.height
        if len(self.data) != expected:
            raise ValueError(f"trimap data length must be {expected}, got {len(self.data)}")
        if self.unknown_radius < 0:
            raise ValueError("unknown_radius must be >= 0")

    def as_array(self) -> NDArray[np.uint8]:
        return np.frombuffer(self.data, dtype=np.uint8).reshape((self.height, self.width)).copy()


def build_trimap_from_binary_mask(
    *,
    width: int,
    height: int,
    binary_foreground: NDArray[np.bool_],
    unknown_radius: int,
) -> Trimap:
    """Derive a trimap from the confirmed binary foreground with a round edge band.

    - farther than ``unknown_radius`` outside the foreground → definite background
    - farther than ``unknown_radius`` inside the foreground → definite foreground
    - remaining band → unknown

    Distances use an octagonal chamfer metric (``chamfer_distance``), so the band keeps
    an even width around curves and corners. The image border is not treated as
    background, matching the previous edge-padded behaviour.
    """
    if binary_foreground.shape != (height, width):
        raise ValueError("binary_foreground shape must match width/height")
    if unknown_radius < 0:
        raise ValueError("unknown_radius must be >= 0")
    if unknown_radius > 64:
        raise ValueError("unknown_radius must be <= 64")

    foreground = binary_foreground.astype(bool)
    if unknown_radius == 0:
        labels = np.where(foreground, TRIMAP_FOREGROUND, TRIMAP_BACKGROUND).astype(np.uint8)
        return Trimap(
            width=width,
            height=height,
            data=labels.tobytes(),
            algorithm=TRIMAP_ALGORITHM,
            unknown_radius=0,
        )

    near_foreground = chamfer_distance(foreground, unknown_radius) <= unknown_radius
    definite_fg = chamfer_distance(~foreground, unknown_radius) > unknown_radius
    labels = np.full((height, width), TRIMAP_BACKGROUND, dtype=np.uint8)
    labels[near_foreground] = TRIMAP_UNKNOWN
    labels[definite_fg] = TRIMAP_FOREGROUND
    return Trimap(
        width=width,
        height=height,
        data=labels.tobytes(),
        algorithm=TRIMAP_ALGORITHM,
        unknown_radius=unknown_radius,
    )


def chamfer_distance(region: NDArray[np.bool_], limit: int) -> NDArray[np.float32]:
    """Approximate Euclidean distance (octagonal chamfer) from ``region``.

    Pixels inside ``region`` are 0; pixels farther than ``limit`` (or unreachable) are
    ``limit + 1``. Alternating 3x3 cross and square growth steps give an octagon,
    within about 8% of the Euclidean distance, instead of the square of a box filter.
    """
    limit = max(0, int(limit))
    distance = np.full(region.shape, float(limit + 1), dtype=np.float32)
    reached = np.asarray(region, dtype=bool).copy()
    distance[reached] = 0.0
    for step in range(1, limit + 1):
        grown = reached.copy()
        grown[1:, :] |= reached[:-1, :]
        grown[:-1, :] |= reached[1:, :]
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        if step % 2 == 0:
            grown[1:, 1:] |= reached[:-1, :-1]
            grown[1:, :-1] |= reached[:-1, 1:]
            grown[:-1, 1:] |= reached[1:, :-1]
            grown[:-1, :-1] |= reached[1:, 1:]
        new = grown & ~reached
        if not new.any():
            break
        distance[new] = float(step)
        reached = grown
    return distance


def trimap_region_counts(trimap: Trimap) -> dict[str, int]:
    arr = np.frombuffer(trimap.data, dtype=np.uint8)
    return {
        "background": int(np.count_nonzero(arr == TRIMAP_BACKGROUND)),
        "unknown": int(np.count_nonzero(arr == TRIMAP_UNKNOWN)),
        "foreground": int(np.count_nonzero(arr == TRIMAP_FOREGROUND)),
    }


def morphological_dilate(binary: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    if radius <= 0:
        return binary
    image = binary.astype(np.uint8)
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    height, width = image.shape
    window = 2 * radius + 1
    horizontal = np.empty_like(image)
    for x in range(width):
        horizontal[:, x] = np.max(padded[:, x : x + window], axis=1)
    padded_v = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(image)
    for y in range(height):
        out[y, :] = np.max(padded_v[y : y + window, :], axis=0)
    return out.astype(bool)


def morphological_erode(binary: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    if radius <= 0:
        return binary
    image = binary.astype(np.uint8)
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    height, width = image.shape
    window = 2 * radius + 1
    horizontal = np.empty_like(image)
    for x in range(width):
        horizontal[:, x] = np.min(padded[:, x : x + window], axis=1)
    padded_v = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(image)
    for y in range(height):
        out[y, :] = np.min(padded_v[y : y + window, :], axis=0)
    return out.astype(bool)


# Keep private aliases used inside this module.
_morphological_dilate = morphological_dilate
_morphological_erode = morphological_erode
