"""Shot analysis and matte-setting recommendations (v1, measurement-driven rules).

NOVA measures a few properties of the shot from sample frames and the subject mask, then
recommends Matte Edge Settings with the reason and the measurement each rule rests on.
Nothing is applied automatically: the artist accepts or ignores the recommendation, and an
accepted recommendation is an ordinary recipe change (recorded with every render).

Rules come from the research archive (00_Project/09_Research_Archive/):
- 2026-11-26 green-screen trial: screen preset beats a chroma key on flicker and edges.
- 2026-11-29 resampling trial + keyed benchmarks: bicubic input lowers edge MAE on 6 of 7
  keyed clips (short hair -5%), but raises reference-free flicker 2-5% on screen clips.
- 2026-11-28/29 ComfyUI parity: same matte as ONNX, about 4x faster on Apple GPU.
Thresholds are first estimates from 9 clips; ``RULES_VERSION`` changes when they change.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import AlphaExtractionRecipe

RULES_VERSION = "shot_rules_v1"
MODEL_INPUT_SIZE = 1280  # BiRefNet HR-2K default inference size

# Rule thresholds (first estimates, see module docstring).
# Share of the ring around the subject that is screen-coloured. Measured: real screens
# 0.40-1.00, a bluish sky behind a composite 0.33-0.34; 0.30-0.45 is reported as borderline.
SCREEN_COVERAGE_MIN = 0.38
SCREEN_BORDERLINE = (0.30, 0.45)
FAST_MOTION_SHIFT = 0.04  # centroid shift per frame, as a share of the subject's size
FAST_MOTION_IOU = 0.85  # mask overlap between consecutive samples
FINE_DETAIL_MIN = 1.6  # edge-band high-frequency energy relative to the whole frame


@dataclass(frozen=True, slots=True)
class ShotFeatures:
    screen: str  # "blue" | "green" | "none"
    screen_coverage: float  # 0..1, ring 15-80 px outside the subject
    subject_fraction: float  # mask area / frame area
    crop_to_model_scale: float  # >1: the crop is enlarged to the model size
    edge_detail: float  # boundary high-frequency energy / whole-frame energy
    motion_shift: float  # mean centroid shift per frame / subject size (0 for one frame)
    motion_iou: float  # mean IoU of consecutive masks (1 for one frame)
    frames: int


@dataclass(frozen=True, slots=True)
class Recommendation:
    setting: str  # "preset" | "matting_input_resample" | "inference"
    value: str
    reason: str
    evidence: str  # research archive entry


@dataclass(frozen=True, slots=True)
class ShotReport:
    features: ShotFeatures
    recommendations: tuple[Recommendation, ...]
    scene: tuple[str, ...] = field(default_factory=tuple)
    rules_version: str = RULES_VERSION

    def recommendation(self, setting: str) -> Recommendation | None:
        return next((r for r in self.recommendations if r.setting == setting), None)


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - OpenCV ships with the matting extra
        raise RuntimeError("Shot analysis needs OpenCV (pip install opencv-python)") from exc
    return cv2


def _ring(mask: NDArray[np.bool_], inner: int, outer: int) -> NDArray[np.bool_]:
    cv2 = _cv2()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = mask.astype(np.uint8)
    far = cv2.dilate(m, kernel, iterations=outer) > 0
    near = cv2.dilate(m, kernel, iterations=inner) > 0
    ring: NDArray[np.bool_] = far & ~near
    return ring


def _screen(rgb: NDArray[np.uint8], mask: NDArray[np.bool_]) -> tuple[str, float]:
    ring = _ring(mask, 15, 80)
    if not ring.any():
        return "none", 0.0
    pixels = rgb[ring].astype(np.float32) / 255.0
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    # Flat (log) plates are low in saturation: thresholds are set for those.
    blue = float(((b - r > 0.08) & (b >= g * 0.95)).mean())
    green = float(((g - np.maximum(r, b)) > 0.05).mean())
    kind, coverage = ("blue", blue) if blue >= green else ("green", green)
    return (kind if coverage >= SCREEN_COVERAGE_MIN else "none"), coverage


def _edge_detail(rgb: NDArray[np.uint8], mask: NDArray[np.bool_]) -> float:
    cv2 = _cv2()
    luma = cv2.GaussianBlur(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, (0, 0), 1.0
    )
    energy = np.abs(cv2.Laplacian(luma, cv2.CV_32F))
    kernel = np.ones((3, 3), np.uint8)
    m = mask.astype(np.uint8)
    band = (cv2.dilate(m, kernel, iterations=8) > 0) & ~(cv2.erode(m, kernel, iterations=8) > 0)
    overall = float(energy.mean())
    if not band.any() or overall <= 1e-6:
        return 0.0
    return float(energy[band].mean()) / overall


def _crop_scale(mask: NDArray[np.bool_]) -> float:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 1.0
    margin = 2 * 48  # crop context of the hair/screen presets (2 x edge region)
    height = min(mask.shape[0], int(ys.max() - ys.min()) + 1 + 2 * margin)
    width = min(mask.shape[1], int(xs.max() - xs.min()) + 1 + 2 * margin)
    return float(MODEL_INPUT_SIZE) / float(max(height, width))


def analyze_shot(
    samples: Sequence[tuple[NDArray[np.uint8], NDArray[np.bool_]]],
) -> ShotFeatures:
    """Measure a shot from (RGB frame, subject mask) samples in frame order."""
    if not samples:
        raise ValueError("analyze_shot needs at least one sample")
    screens: list[tuple[str, float]] = []
    details: list[float] = []
    scales: list[float] = []
    fractions: list[float] = []
    shifts: list[float] = []
    ious: list[float] = []
    previous: NDArray[np.bool_] | None = None
    for rgb, mask in samples:
        if rgb.shape[:2] != mask.shape:
            raise ValueError("frame and mask sizes differ")
        mask = mask.astype(bool)
        if not mask.any():
            continue
        screens.append(_screen(rgb, mask))
        details.append(_edge_detail(rgb, mask))
        scales.append(_crop_scale(mask))
        fractions.append(float(mask.mean()))
        if previous is not None:
            union = int((mask | previous).sum())
            ious.append(float((mask & previous).sum() / union) if union else 1.0)
            ys, xs = np.nonzero(mask)
            pys, pxs = np.nonzero(previous)
            size = float(np.sqrt(mask.sum()))
            shift = float(np.hypot(ys.mean() - pys.mean(), xs.mean() - pxs.mean()))
            shifts.append(shift / max(size, 1.0))
        previous = mask
    if not screens:
        raise ValueError("every sample mask is empty")
    coverage = {kind: [c for k, c in screens if k == kind] for kind in ("blue", "green")}
    kinds = [k for k, _ in screens]
    screen = max(set(kinds), key=kinds.count)
    screen_coverage = float(np.mean([c for _, c in screens]))
    if screen != "none":
        screen_coverage = float(np.mean(coverage[screen]))
    return ShotFeatures(
        screen=screen,
        screen_coverage=round(screen_coverage, 3),
        subject_fraction=round(float(np.mean(fractions)), 4),
        crop_to_model_scale=round(float(np.median(scales)), 3),
        edge_detail=round(float(np.median(details)), 3),
        motion_shift=round(float(np.mean(shifts)), 4) if shifts else 0.0,
        motion_iou=round(float(np.mean(ious)), 4) if ious else 1.0,
        frames=len(screens),
    )


def recommend(
    features: ShotFeatures, *, comfyui_fast_available: bool | None = None
) -> ShotReport:
    """Turn measured features into recommendations with reasons (rules ``RULES_VERSION``)."""
    fast = (
        features.motion_shift > FAST_MOTION_SHIFT or features.motion_iou < FAST_MOTION_IOU
    )
    fine = features.edge_detail >= FINE_DETAIL_MIN
    scene: list[str] = []
    recs: list[Recommendation] = []
    low, high = SCREEN_BORDERLINE
    borderline = low <= features.screen_coverage < high
    if borderline:
        scene.append(
            f"borderline screen detection ({features.screen_coverage:.0%}): check the preset"
        )
    if features.screen != "none":
        scene.append(f"{features.screen} screen ({features.screen_coverage:.0%} around subject)")
        recs.append(Recommendation(
            "preset", "screen",
            f"{features.screen.title()} screen fills {features.screen_coverage:.0%} of the "
            "area around the subject.",
            "2026-11-26 green-screen trial (20261126_GREENSCREEN_TEST_AND_HAIR_RESEARCH.md)",
        ))
    elif fast:
        recs.append(Recommendation(
            "preset", "motion",
            "The subject moves fast between samples; temporal smoothing steadies the edge.",
            "Matte Edge presets (20261124_BIREFNET_EDGE_TRIAL.md)",
        ))
    elif fine:
        recs.append(Recommendation(
            "preset", "hair",
            "Fine detail along the subject's edge (hair, fur, fringe).",
            "Matte Edge presets (20261124_BIREFNET_EDGE_TRIAL.md)",
        ))
    else:
        recs.append(Recommendation(
            "preset", "default", "Clean, simple edge: the defaults are enough.",
            "Matte Edge presets (20261124_BIREFNET_EDGE_TRIAL.md)",
        ))
    if fast:
        scene.append("fast motion")
    if fine:
        scene.append("fine edge detail")

    if features.screen != "none" or fast:
        recs.append(Recommendation(
            "matting_input_resample", "bilinear",
            "Screen or fast motion: the sharper bicubic input added 2-5% flicker on screen "
            "clips.",
            "2026-11-29_birefnet_resampling",
        ))
    else:
        recs.append(Recommendation(
            "matting_input_resample", "bicubic",
            "Natural background, steady subject: a sharper input lowered edge error on 6 of 7 "
            "keyed clips (short hair -5%).",
            "2026-11-29_keyed_benchmarks_from_assets",
        ))

    if comfyui_fast_available is not None:
        recs.append(Recommendation(
            "inference", "comfyui_fast" if comfyui_fast_available else "onnx",
            "ComfyUI is ready: same matte about 4x faster." if comfyui_fast_available
            else "ComfyUI is not ready: render on this computer.",
            "2026-11-28_greenscreen_comfyui (parity profile)",
        ))
    return ShotReport(features, tuple(recs), tuple(scene))


def apply_recommendations(
    recipe: AlphaExtractionRecipe, report: ShotReport, *, hr_model: bool
) -> AlphaExtractionRecipe:
    """Recipe with the report's preset and input resample applied (mode unchanged)."""
    from nova_layer.app.alpha_presets import apply_alpha_preset

    preset = report.recommendation("preset")
    if preset is not None:
        recipe = apply_alpha_preset(recipe, preset.value, hr_model=hr_model)
    resample = report.recommendation("matting_input_resample")
    if resample is not None and recipe.mode == "birefnet_onnx":
        recipe = recipe.model_copy(update={"matting_input_resample": resample.value})
    return AlphaExtractionRecipe.model_validate(recipe.model_dump())
