"""Clip-level glue: build the recipe's research prior and fuse it into each frame.

Used by ``nova_layer.app.alpha_clip_service`` when ``recipe.research_prior`` is not
"off". Fusion runs on NOVA's finished frame alpha (after BiRefNet, falloffs and
letterbox handling) and before temporal smoothing, so the smoother sees the fused
matte.
"""
from __future__ import annotations

import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.research.fusion import FusionMode, fuse_prior_detail
from nova_layer.research.licensing import require_research_model, research_provenance
from nova_layer.research.video_prior import VideoAlphaPrior

# Chosen on the keyed-presenter-over-crowd benchmark (see the 2026-11-26 research note).
DEFAULT_FUSION: FusionMode = "fringe_gate"
DEFAULT_FREQUENCY_RADIUS = 4
DEFAULT_GATE_RADIUS = 3
GVM_RESTRICT_RADIUS = 24

PriorFactory = Callable[[str], VideoAlphaPrior]


def create_research_prior(
    setting: str,
    *,
    frame_numbers: Sequence[int] = (),
    read_frame: Callable[[int], NDArray[np.uint8]] | None = None,
    read_mask: Callable[[int], NDArray[np.bool_]] | None = None,
    work_dir: Path | None = None,
) -> VideoAlphaPrior | None:
    if setting == "off":
        return None
    require_research_model(setting)
    if setting == "matanyone2":
        from nova_layer.research.video_prior import MatAnyone2Prior

        return MatAnyone2Prior()
    if setting == "zim":
        from nova_layer.research.zim_prior import ZimPrior

        return ZimPrior()
    if setting in {"videomama", "gvm"}:
        if read_frame is None or read_mask is None:
            raise ValueError(f"{setting} needs the whole clip up front")
        from nova_layer.research.external_runner import run_clip
        from nova_layer.research.video_prior import FolderPrior

        folder = work_dir or Path(tempfile.mkdtemp(prefix=f"nova_{setting}_"))
        alphas = run_clip(setting, frame_numbers, read_frame, read_mask, folder)
        radius = GVM_RESTRICT_RADIUS if setting == "gvm" else 0
        return FolderPrior(setting, alphas, restrict_radius=radius)
    raise ValueError(f"unsupported research prior: {setting!r}")


def bar_mask(shape: tuple[int, int], bars: Any) -> NDArray[np.bool_] | None:
    if not isinstance(bars, dict) or not any(bars.values()):
        return None
    from nova_layer.object_workflow.adapters.trimap import letterbox_mask

    return letterbox_mask(shape, bars)


def fuse_frame_alpha(
    prior_alpha: NDArray[np.float32],
    rgba: NDArray[np.uint8],
    diagnostics: dict[str, Any],
    *,
    mode: FusionMode = DEFAULT_FUSION,
    frequency_radius: int = DEFAULT_FREQUENCY_RADIUS,
    gate_radius: int = DEFAULT_GATE_RADIUS,
) -> NDArray[np.uint8]:
    """Return a copy of ``rgba`` whose alpha is the fused matte."""
    detail = rgba[..., 3].astype(np.float32) / 255.0
    fused = fuse_prior_detail(prior_alpha, detail, mode=mode,
                              frequency_radius=frequency_radius, gate_radius=gate_radius)
    bars = bar_mask(detail.shape, diagnostics.get("letterbox_bars"))
    if bars is not None:
        fused[bars] = 0.0
    result = rgba.copy()
    result[..., 3] = np.rint(np.clip(fused, 0.0, 1.0) * 255.0).astype(np.uint8)
    return result


def prior_diagnostics(prior: VideoAlphaPrior) -> dict[str, Any]:
    return {
        **research_provenance(prior.model_id),
        "prior": prior.metadata(),
        "fusion": {"mode": DEFAULT_FUSION, "frequency_radius": DEFAULT_FREQUENCY_RADIUS,
                   "gate_radius": DEFAULT_GATE_RADIUS},
    }
