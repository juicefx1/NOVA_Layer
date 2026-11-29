"""Local colour-mixture alpha fitting and noise-aware edge regularization.

Depth is optional guidance for smoothing, never treated as a physical alpha.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


def refine_statistical_alpha(
    rgb: NDArray[Any],
    labels: NDArray[Any],
    radius: int,
    mean: Callable[..., Any],
    blur: Callable[..., Any],
    cancel: Callable[[], bool],
    depth: NDArray[Any] | None = None,
) -> FloatArray:
    from nova_layer.object_workflow.adapters.neural_matting import MattingCancelled

    def check() -> None:
        if cancel():
            raise MattingCancelled()

    check()
    rgb = rgb.astype(np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    fg, bg, unknown = labels == 255, labels == 0, labels == 128
    if depth is not None:
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != labels.shape or not np.isfinite(depth).all():
            raise ValueError('Depth must be finite and match the source image dimensions')
        lo, hi = np.percentile(depth, [2, 98])
        depth = (depth - lo) / max(float(hi-lo), 1e-6)
    if not fg.any() or not bg.any():
        flat: FloatArray = np.where(fg, 1., np.where(bg, 0., .5)).astype(np.float32)
        return flat
    r = max(4, 2 * radius + 1)
    f = mean(linear, fg, r, should_cancel=cancel)
    b = mean(linear, bg, r, should_cancel=cancel)
    # Display-referred sources may already contain gamma-space compositing.
    # Select the colour-line model with the smaller normalized residual.
    ef = mean(rgb, fg, r, should_cancel=cancel)
    eb = mean(rgb, bg, r, should_cancel=cancel)
    def residual(image: NDArray[Any], foreground: NDArray[Any], background: NDArray[Any]) -> float:
        direction = foreground - background
        energy = np.sum(direction**2, axis=2)
        estimate = np.clip(
            np.sum((image - background) * direction, axis=2) / np.maximum(energy, 1e-8), 0, 1
        )
        error = np.sum(
            (image - background - estimate[..., None] * direction) ** 2, axis=2
        ) / np.maximum(energy, 1e-6)
        return float(np.mean(np.minimum(error[unknown], 1))) if unknown.any() else 0.0
    if residual(rgb, ef, eb) < residual(linear, f, b):
        linear, f, b = rgb, ef, eb
    delta = f - b
    contrast = np.sum(delta * delta, axis=2)
    # Estimate local mixture fraction by projecting onto the F-B colour line.
    projection = np.sum((linear-b)*delta, axis=2) / np.maximum(contrast, 1e-8)
    wf = blur(fg.astype(np.float32), r, should_cancel=cancel)
    wb = blur(bg.astype(np.float32), r, should_cancel=cancel)
    spatial = wf / np.maximum(wf+wb, 1e-8)
    known_pairs = (fg[:, 1:] & fg[:, :-1]) | (bg[:, 1:] & bg[:, :-1])
    differences = np.abs(linear[:, 1:] - linear[:, :-1])[known_pairs]
    noise = max(.002, float(np.median(differences)) / .954) if differences.size else .01
    confidence = contrast / (contrast + 12 * noise**2 + 1e-6)
    alpha = confidence * np.clip(projection, 0, 1) + (1-confidence)*spatial
    alpha[fg] = 1
    alpha[bg] = 0
    # Small support avoids turning a narrow strand into a wide uniform feather.
    # Colour/depth discontinuities inhibit diffusion; flat noisy areas share samples.
    sigma2 = max((3*noise)**2, .0001)
    colour = np.pad(linear, ((1,1),(1,1),(0,0)), mode='edge')
    guidance = None if depth is None else np.pad(depth, 1, mode='edge')
    h, w = labels.shape
    weights: list[tuple[int, int, NDArray[Any]]] = []
    for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
        neighbour = colour[1+dy:1+dy+h,1+dx:1+dx+w]
        weight = np.exp(-np.sum((linear-neighbour)**2, axis=2)/(2*sigma2))
        if guidance is not None:
            nd = guidance[1+dy:1+dy+h,1+dx:1+dx+w]
            weight *= np.exp(-(depth-nd)**2/(2*.03**2))
        weights.append((dy, dx, weight))
    data = alpha.copy()
    for _ in range(4):
        check()
        padded = np.pad(alpha, 1, mode='edge')
        total = data.copy()
        weight_sum = np.ones_like(alpha)
        for dy, dx, weight in weights:
            total += weight * padded[1+dy:1+dy+h,1+dx:1+dx+w]
            weight_sum += weight
        alpha[unknown] = (total/weight_sum)[unknown]
    result: FloatArray = np.clip(alpha, 0, 1).astype(np.float32)
    return result
