"""Foreground colour estimation (edge decontamination) for straight-alpha output.

Given a source image I and an alpha matte, estimate the foreground colour F of
each partially transparent pixel so that I = alpha * F + (1 - alpha) * B. Using
source RGB directly as F keeps the old background mixed into edge pixels, which
shows up as a halo when the layer is composited over a new background.

Method: fast multi-level foreground estimation (Germer, Uelwer, Conrad and
Harmeling, ICPR 2020). Coarse-to-fine levels, each refined with red-black
Gauss-Seidel sweeps that minimise the compositing residual plus a smoothness
term weighted by alpha discontinuity. This is an independent NumPy
implementation of the published algorithm; no third-party code is included.

Estimation runs in linear light (sRGB transfer assumed for 8-bit sources)
and only inside the bounding box of soft alpha. Fully opaque pixels keep their
exact source values; fully transparent pixels keep source RGB.
"""

from __future__ import annotations

from collections.abc import Callable
from math import ceil, log2

import numpy as np
from numpy.typing import NDArray
from PIL import Image

ALGORITHM_ID = "multilevel_foreground_v1"
REGULARIZATION = 1e-5
GRADIENT_WEIGHT = 1.0
SMALL_SIZE = 32
SMALL_ITERATIONS = 10
BIG_ITERATIONS = 2
CROP_MARGIN = 16
OPAQUE = 1.0 - 1.0 / 512.0
TRANSPARENT = 1.0 / 512.0


class ForegroundEstimationCancelled(Exception):
    pass


def srgb_to_linear(values: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.where(
        values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4
    ).astype(np.float32)


def linear_to_srgb(values: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(values, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308, clipped * 12.92, 1.055 * clipped ** (1 / 2.4) - 0.055
    ).astype(np.float32)


def _resize(array: NDArray[np.float32], height: int, width: int) -> NDArray[np.float32]:
    """Bilinear resize of a float HxW or HxWxC array."""
    if array.shape[:2] == (height, width):
        return array
    if array.ndim == 2:
        return np.asarray(
            Image.fromarray(array).resize((width, height), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    return np.dstack([_resize(array[..., c], height, width) for c in range(array.shape[2])])


def _neighbour_weights(
    alpha: NDArray[np.float32],
) -> list[tuple[NDArray[np.float32], tuple[int, int]]]:
    """Weights to the up/down/left/right neighbour; zero across the image border."""
    height, width = alpha.shape
    weights = []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.roll(alpha, (-dy, -dx), axis=(0, 1))
        weight = REGULARIZATION + GRADIENT_WEIGHT * np.abs(alpha - shifted)
        if dy == -1:
            weight[0, :] = 0.0
        elif dy == 1:
            weight[height - 1, :] = 0.0
        elif dx == -1:
            weight[:, 0] = 0.0
        else:
            weight[:, width - 1] = 0.0
        weights.append((weight.astype(np.float32), (dy, dx)))
    return weights


def _refine(
    image: NDArray[np.float32],
    alpha: NDArray[np.float32],
    foreground: NDArray[np.float32],
    background: NDArray[np.float32],
    iterations: int,
    should_cancel: Callable[[], bool],
) -> None:
    """In-place red-black Gauss-Seidel sweeps of the per-pixel 2x2 normal equations."""
    height, width = alpha.shape
    weights = _neighbour_weights(alpha)
    total = sum(weight for weight, _ in weights)
    a0 = alpha
    a1 = 1.0 - alpha
    m00 = a0 * a0 + total
    m01 = a0 * a1
    m11 = a1 * a1 + total
    determinant = m00 * m11 - m01 * m01
    determinant = np.where(np.abs(determinant) < 1e-12, 1e-12, determinant)
    parity = (np.add.outer(np.arange(height), np.arange(width)) % 2).astype(bool)
    colour = (parity[..., None], ~parity[..., None])
    for _ in range(iterations):
        if should_cancel():
            raise ForegroundEstimationCancelled()
        for active in colour:
            sum_f = np.zeros_like(foreground)
            sum_b = np.zeros_like(background)
            for weight, (dy, dx) in weights:
                sum_f += weight[..., None] * np.roll(foreground, (-dy, -dx), axis=(0, 1))
                sum_b += weight[..., None] * np.roll(background, (-dy, -dx), axis=(0, 1))
            r0 = a0[..., None] * image + sum_f
            r1 = a1[..., None] * image + sum_b
            new_f = (m11[..., None] * r0 - m01[..., None] * r1) / determinant[..., None]
            new_b = (m00[..., None] * r1 - m01[..., None] * r0) / determinant[..., None]
            np.copyto(foreground, np.clip(new_f, 0.0, 1.0), where=active)
            np.copyto(background, np.clip(new_b, 0.0, 1.0), where=active)


def estimate_foreground_linear(
    image: NDArray[np.float32],
    alpha: NDArray[np.float32],
    *,
    should_cancel: Callable[[], bool] = lambda: False,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return (foreground, background) estimates for a linear HxWx3 image in 0..1."""
    if image.ndim != 3 or image.shape[2] != 3 or alpha.shape != image.shape[:2]:
        raise ValueError("image must be HxWx3 and alpha HxW with matching size")
    height, width = alpha.shape
    weight_fg = float(alpha.sum())
    weight_bg = float((1.0 - alpha).sum())
    mean_fg = (image * alpha[..., None]).sum((0, 1)) / max(weight_fg, 1e-6)
    mean_bg = (image * (1.0 - alpha)[..., None]).sum((0, 1)) / max(weight_bg, 1e-6)
    foreground = np.broadcast_to(mean_fg.astype(np.float32), (1, 1, 3)).copy()
    background = np.broadcast_to(mean_bg.astype(np.float32), (1, 1, 3)).copy()
    levels = max(1, ceil(log2(max(height, width, 2))))
    for level in range(levels + 1):
        level_h = max(1, round(height ** (level / levels)))
        level_w = max(1, round(width ** (level / levels)))
        level_image = _resize(image, level_h, level_w)
        level_alpha = _resize(alpha, level_h, level_w)
        foreground = _resize(foreground, level_h, level_w).copy()
        background = _resize(background, level_h, level_w).copy()
        iterations = SMALL_ITERATIONS if min(level_h, level_w) <= SMALL_SIZE else BIG_ITERATIONS
        _refine(level_image, level_alpha, foreground, background, iterations, should_cancel)
    return foreground, background


def decontaminate_rgb(
    source_rgb: NDArray[np.uint8],
    alpha: NDArray[np.float32],
    *,
    should_cancel: Callable[[], bool] = lambda: False,
) -> tuple[NDArray[np.uint8], dict[str, object]]:
    """Return straight-alpha RGB with estimated foreground colour on soft edges."""
    if source_rgb.dtype != np.uint8 or source_rgb.ndim != 3 or source_rgb.shape[2] != 3:
        raise ValueError("source_rgb must be HxWx3 uint8")
    if alpha.shape != source_rgb.shape[:2]:
        raise ValueError("alpha must match source dimensions")
    alpha = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    soft = (alpha > TRANSPARENT) & (alpha < OPAQUE)
    output = source_rgb.copy()
    info: dict[str, object] = {"algorithm": ALGORITHM_ID, "soft_pixels": int(soft.sum())}
    if not soft.any():
        info["region"] = None
        return output, info
    ys, xs = np.nonzero(soft)
    height, width = alpha.shape
    y0, y1 = max(0, int(ys.min()) - CROP_MARGIN), min(height, int(ys.max()) + 1 + CROP_MARGIN)
    x0, x1 = max(0, int(xs.min()) - CROP_MARGIN), min(width, int(xs.max()) + 1 + CROP_MARGIN)
    crop_rgb = source_rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    crop_alpha = alpha[y0:y1, x0:x1]
    foreground, _ = estimate_foreground_linear(
        srgb_to_linear(crop_rgb), crop_alpha, should_cancel=should_cancel
    )
    estimated = np.rint(linear_to_srgb(foreground) * 255.0).astype(np.uint8)
    crop_soft = soft[y0:y1, x0:x1]
    region = output[y0:y1, x0:x1]
    region[crop_soft] = estimated[crop_soft]
    info["region"] = [x0, y0, x1 - x0, y1 - y0]
    info["color_space"] = "srgb_transfer_linearized"
    return output, info
