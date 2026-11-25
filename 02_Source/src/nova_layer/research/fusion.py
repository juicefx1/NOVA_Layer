"""Fuse an object-aware matte prior with NOVA's per-frame detail matte.

The prior (MatAnyone 2, VideoMaMa, GVM or ZIM) knows *which* object a pixel belongs
to: it tracks the subject through time and does not bleed into a neighbouring
person's hair of the same colour. The detail matte (BiRefNet HR inside NOVA's trimap
band) resolves finer structure (glasses arms, single strands) but has no object
memory, so it leaks into lookalike background.

``fuse_prior_detail`` keeps the prior's low frequencies (where the object is) and the
detail matte's high frequencies (how its edge looks), then gates the result by how
close each pixel is to the prior's object, so detail cannot survive far from it.
The default ``fringe_gate`` keeps the detail matte near the prior's object, lets
sparse hair fringe reach further out than opaque lookalike blobs, and lets a confident
prior fill what the detail pass missed (fast hair whips outside the mask band).
Measured on a keyed presenter composited over a real crowd plate (edge-band MAE
against the key, 22 frames; gross = share of band pixels off by > 0.3; dtSSD =
temporal error):

    BiRefNet HR   0.045  3.8%  0.083
    MatAnyone 2   0.039  3.6%  0.069
    gate_fill     0.031  2.2%  0.070
    fringe_gate   0.032  2.4%  0.072   (default: also keeps long-hair wisps that
                                         gate_fill cuts on the real hair plate)
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from nova_layer.temporal_smoothing import box_blur

FusionMode = Literal[
    "prior_only", "detail_only", "lowhigh", "gate", "lowhigh_gate", "gate_fill", "fringe_gate",
]
FUSION_MODES: tuple[FusionMode, ...] = (
    "prior_only", "detail_only", "lowhigh", "gate", "lowhigh_gate", "gate_fill", "fringe_gate",
)
# gate_fill: where the prior is confident (alpha 0.5 -> 0.95 ramp) it may add matte the
# detail pass never saw, e.g. a hair whip outside NOVA's mask band.
FILL_LOW, FILL_HIGH = 0.5, 0.95
# fringe_gate: past the tight gate, detail may still reach ``fringe_radius`` pixels out
# when the matte there is a sparse fringe (hair wisps), not an opaque blob (a lookalike
# neighbour). "Mass" is the detail's local mean outside the prior's object.
FRINGE_RADIUS, MASS_RADIUS, MASS_HIGH, MASS_SPAN = 24, 16, 0.35, 0.2


def max_filter(image: NDArray[np.float32], radius: int) -> NDArray[np.float32]:
    """Separable square grey dilation (max over a (2r+1)^2 window), edge-clamped."""
    if radius <= 0:
        return image.astype(np.float32, copy=True)
    out = image.astype(np.float32, copy=True)
    for axis in (0, 1):
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)],
                        mode="edge")
        length = out.shape[axis]
        result = np.take(padded, range(0, length), axis=axis)
        for offset in range(1, 2 * radius + 1):
            np.maximum(result, np.take(padded, range(offset, offset + length), axis=axis),
                       out=result)
        out = result
    return out


def smooth(image: NDArray[np.float32], radius: int) -> NDArray[np.float32]:
    """Near-Gaussian blur (three box passes); radius 0 returns a copy."""
    if radius <= 0:
        return image.astype(np.float32, copy=True)
    return box_blur(image.astype(np.float32), radius, passes=3)


def prior_reach(
    prior: NDArray[np.float32], radius: int, low: float = 0.05, high: float = 0.35,
) -> NDArray[np.float32]:
    """0..1 weight: 1 on or near the prior's object, 0 well away from it."""
    reach = smooth(max_filter(prior, radius), max(1, radius // 2))
    return np.asarray(np.clip((reach - low) / (high - low), 0.0, 1.0), dtype=np.float32)


def fuse_prior_detail(
    prior: NDArray[np.floating],
    detail: NDArray[np.floating],
    *,
    mode: FusionMode = "fringe_gate",
    frequency_radius: int = 4,
    gate_radius: int = 3,
) -> NDArray[np.float32]:
    """Combine two HxW alpha mattes in 0..1 (see module docstring)."""
    if prior.shape != detail.shape or prior.ndim != 2:
        raise ValueError("prior and detail must be matching HxW arrays")
    if mode not in FUSION_MODES:
        raise ValueError(f"unsupported fusion mode: {mode!r}")
    p = np.clip(prior.astype(np.float32), 0.0, 1.0)
    d = np.clip(detail.astype(np.float32), 0.0, 1.0)
    if mode == "prior_only":
        return p
    if mode == "detail_only":
        return d
    if mode == "fringe_gate":
        near = prior_reach(p, gate_radius)
        mass = smooth(d * (1.0 - near), MASS_RADIUS)
        sparse = np.clip((MASS_HIGH - mass) / MASS_SPAN, 0.0, 1.0)
        weight = near + (1.0 - near) * prior_reach(p, FRINGE_RADIUS) * sparse
        confident = np.clip((p - FILL_LOW) / (FILL_HIGH - FILL_LOW), 0.0, 1.0)
        return np.asarray(np.maximum(d * weight, confident * p), dtype=np.float32)
    if mode in {"gate", "gate_fill"}:
        gated = d * prior_reach(p, gate_radius)
        if mode == "gate_fill":
            confident = np.clip((p - FILL_LOW) / (FILL_HIGH - FILL_LOW), 0.0, 1.0)
            gated = np.maximum(gated, confident * p)
        return np.asarray(gated, dtype=np.float32)
    fused = smooth(p, frequency_radius) + d - smooth(d, frequency_radius)
    fused = np.clip(fused, 0.0, 1.0)
    if mode == "lowhigh_gate":
        fused = fused * prior_reach(p, gate_radius)
    return np.asarray(fused, dtype=np.float32)
