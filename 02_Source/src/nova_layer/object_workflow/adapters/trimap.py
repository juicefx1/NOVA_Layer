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
TRIMAP_ALGORITHM = "round_band_v3"  # v3: exact Euclidean distances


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

    Distances are exact Euclidean (``chamfer_distance``), so the band keeps an even
    width around curves and corners. The image border is not treated as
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
    """Exact Euclidean distance from ``region``, computed up to ``limit``.

    Pixels inside ``region`` are 0; pixels farther than ``limit`` (or unreachable) are
    ``limit + 1``. Two separable passes: the vertical distance to the region within each
    column, then the minimum of ``dx^2 + dy^2`` over horizontal offsets up to ``limit``.
    Exact distances keep falloff contours round; the former octagonal approximation
    showed straight 0°/45° steps where a model's alpha extends past the edge band.
    (The name is kept for API stability.)
    """
    limit = max(0, int(limit))
    inside = np.asarray(region, dtype=bool)
    unreached = float(limit + 1)
    if not inside.any():
        return np.full(inside.shape, unreached, dtype=np.float32)
    height, width = inside.shape
    cap = float(limit + 1)
    vertical = np.empty((height, width), dtype=np.float32)
    previous = np.full(width, cap, dtype=np.float32)
    for y in range(height):
        previous = np.where(inside[y], 0.0, np.minimum(previous + 1.0, cap))
        vertical[y] = previous
    following = np.full(width, cap, dtype=np.float32)
    for y in range(height - 1, -1, -1):
        following = np.minimum(vertical[y], np.minimum(following + 1.0, cap))
        vertical[y] = following
    squared = np.square(vertical)
    best = squared.copy()
    for dx in range(1, min(limit, width - 1) + 1):
        offset = float(dx * dx)
        np.minimum(best[:, dx:], squared[:, :-dx] + offset, out=best[:, dx:])
        np.minimum(best[:, :-dx], squared[:, dx:] + offset, out=best[:, :-dx])
    distance = np.sqrt(best, dtype=np.float32)
    distance[distance > limit] = unreached
    return distance.astype(np.float32)


def letterbox_bars(
    rgb: NDArray[np.uint8],
    foreground: NDArray[np.bool_] | None = None,
    *,
    level: int = 40,
    coverage: float = 0.6,
    median_level: int = 20,
    max_fraction: float = 0.25,
) -> dict[str, int]:
    """Thickness of black letterbox/pillarbox bars at each frame edge.

    A row (column) belongs to a bar when its median brightness is at most
    ``median_level`` and at least ``coverage`` of its pixels have every channel at or
    below ``level`` (dark-grey slate bands with burned-in text qualify), counting inward
    from the edge. A side is ignored when its bar would exceed ``max_fraction`` of the
    frame (dark scenes) or when the confirmed foreground reaches into it.
    """
    brightness = np.asarray(rgb).max(axis=2)
    dark = brightness <= level
    height, width = dark.shape
    rows = (dark.mean(axis=1) >= coverage) & (np.median(brightness, axis=1) <= median_level)
    cols = (dark.mean(axis=0) >= coverage) & (np.median(brightness, axis=0) <= median_level)

    def run(flags: NDArray[np.bool_]) -> int:
        blocked = np.nonzero(~flags)[0]
        return int(blocked[0]) if blocked.size else int(flags.size)

    bars = {
        "top": run(rows), "bottom": run(rows[::-1]),
        "left": run(cols), "right": run(cols[::-1]),
    }
    limits = {"top": height, "bottom": height, "left": width, "right": width}
    for side, size in bars.items():
        if size > max_fraction * limits[side]:
            bars[side] = 0
    if foreground is not None:
        fg = np.asarray(foreground, dtype=bool)
        regions = {
            "top": fg[: bars["top"]], "bottom": fg[height - bars["bottom"]:],
            "left": fg[:, : bars["left"]], "right": fg[:, width - bars["right"]:],
        }
        for side, region in regions.items():
            if bars[side] and region.any():
                bars[side] = 0
    return bars


def letterbox_mask(shape: tuple[int, int], bars: dict[str, int]) -> NDArray[np.bool_]:
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    mask[: bars["top"]] = True
    mask[height - bars["bottom"]:] = True
    mask[:, : bars["left"]] = True
    mask[:, width - bars["right"]:] = True
    return mask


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
