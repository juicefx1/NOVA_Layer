"""Local diffuse preview from explicit sRGB base color and OpenGL normal PNGs.

This is a single-frame Lambert preview, not SwitchLight inference or a PBR renderer.
"""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

PassArrays = tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]


def load_passes(base_color: Path, normal: Path, alpha: Path) -> PassArrays:
    arrays: list[NDArray[np.uint8]] = []
    for path, mode in ((base_color, "RGB"), (normal, "RGB"), (alpha, "L")):
        with path.open("rb") as stream:
            header = stream.read(25)
        if (len(header) != 25 or header[:8] != b"\x89PNG\r\n\x1a\n"
                or header[24] != 8):
            raise ValueError("Use 8-bit PNG passes; high-bit-depth import is not supported yet.")
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode not in {"RGB", "RGBA", "L"}:
                raise ValueError("Use 8-bit PNG passes (RGB Normal/Base Color, grayscale Alpha).")
            if image.width * image.height > 16_777_216:
                raise ValueError("Preview supports at most 16 megapixels per pass.")
            if mode == "RGB" and image.mode not in {"RGB", "RGBA"}:
                raise ValueError("Base Color and Normal must be RGB PNGs.")
            arrays.append(np.asarray(image.convert(mode)).copy())
    if len({item.shape[:2] for item in arrays}) != 1:
        raise ValueError("All passes must have identical dimensions and describe the same frame.")
    return arrays[0], arrays[1], arrays[2]


def relight_preview(
    base: NDArray[Any],
    normals: NDArray[Any],
    alpha: NDArray[Any],
    *,
    azimuth: float = 0.0,
    elevation: float = 0.0,
    intensity: float = 1.0,
    ambient: float = 0.15,
) -> NDArray[np.uint8]:
    """Return straight RGBA, with normal data decoded without a color transform."""
    if not np.isfinite([azimuth, elevation, intensity, ambient]).all():
        raise ValueError("Light parameters must be finite.")
    if intensity < 0 or ambient < 0:
        raise ValueError("Light intensity must be nonnegative.")
    color = base.astype(np.float32) / 255.0
    linear = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    vectors = normals.astype(np.float32) / 127.5 - 1.0
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    az, el = np.deg2rad([azimuth, elevation])
    light = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    diffuse = np.maximum(vectors @ light, 0)
    shaded = np.clip(linear * (ambient + intensity * diffuse[:, :, None]), 0, 1)
    srgb = np.where(shaded <= 0.0031308, shaded * 12.92,
                    1.055 * shaded ** (1 / 2.4) - 0.055)
    result: NDArray[np.uint8] = np.dstack((np.rint(srgb * 255).astype(np.uint8), alpha))
    return result
