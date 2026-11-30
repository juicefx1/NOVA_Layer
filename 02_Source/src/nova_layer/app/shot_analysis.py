"""Shot analysis and matte-setting recommendations (measurement-driven rules).

NOVA measures a few properties of the shot from sample frames and the subject mask, then
recommends individual Matte Edge Settings (edge region, temporal smoothing, edge colour,
input resize) with the reason and the research entry each rule rests on. Nothing is applied
automatically: the artist accepts or ignores the recommendation, and an accepted
recommendation is an ordinary recipe change (recorded with every render).

Evidence (00_Project/09_Research_Archive/):
- 2026-11-29_preset_validation: on keyed ground truth the narrow 8 px edge region beat the
  48 px region everywhere except long, fast-moving hair; 48 px was steadier on screen plates.
- 2026-11-29_birefnet_resampling + keyed benchmarks: bicubic input sharpens edges but adds
  2-5% reference-free flicker on screen clips.
- 2026-11-26 green-screen trial: edge colour estimation removes screen colour (HR model).
- 2026-11-28/29 ComfyUI parity: same matte as ONNX, about 4x faster on Apple GPU.
v1 recommended whole presets; v2 recommends settings after the preset check showed the
presets' 48 px region is wrong for most shots; v3 (``RULES_VERSION``) ties the wide region to
shape change instead of movement, after synthetic fast-motion benchmarks
(2026-11-29_motion_benchmarks). v4 (``RULES_VERSION``) always recommends 8 px: the first
held-out clip (wind-blown long hair, shape change 0.040 >= threshold) was 27% worse with 48 px
(0.114 vs 0.084), so shape change alone does not predict when the wide region helps
(2026-11-29_heldout_windhair). v5 (``RULES_VERSION``) restores v3's rule: that held-out test used
ideal masks cut from the key, which favour 8 px. With realistic model masks (IoU 0.95-0.98, edges
off by about 2 px like a tracker's) the wide region won on both long-hair clips and lost on the
short-hair ones (2026-11-29_model_mask_validation); the shape-change rule picked the better region
on 4 of 5 clips, mean edge MAE 0.0796 vs 0.0791 for the best per clip and 0.0880 for "always 8 px".
v6 (``RULES_VERSION``; not the rejected "mask rejection" candidate of the archive) recommends 8 px
on every shot again, now from real tracker masks: over 23 runs with SAM 2.1 masks on keyed,
camera-original (linear) and production-matte truths, "always 8 px" had mean edge MAE 0.0764 vs
0.0809 for the v5 rule and 0.0748 for the best per run; 48 px won 3 times (long hair moving away
from the body) and no measured signal (shape change, matte outside the mask) picked those cases
(2026-11-30_exr_linear_truth). When the silhouette changes shape, the reason now offers the Flying
hair region (48 px) as the steadier choice instead of recommending it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import AlphaExtractionRecipe

RULES_VERSION = "shot_rules_v6"
MODEL_INPUT_SIZE = 1280  # BiRefNet HR-2K default inference size

# Rule thresholds (first estimates, see module docstring).
# Share of the ring around the subject that is screen-coloured. Measured: real screens
# 0.40-1.00, a bluish sky behind a composite 0.33-0.34; 0.30-0.45 is reported as borderline.
SCREEN_COVERAGE_MIN = 0.38
SCREEN_BORDERLINE = (0.30, 0.45)
FAST_MOTION_SHIFT = 0.04  # centroid shift per frame, as a share of the subject's size
FAST_MOTION_IOU = 0.85  # mask overlap between consecutive samples
# Shape change between consecutive masks after aligning their centres (1 - IoU). Measured:
# flying long hair 0.067-0.075; every other clip, including rigid motion at 48 px/frame,
# <= 0.017. v3-v5 recommended the wide region above this; v6 only reports it (with real SAM masks
# 8 px was more accurate on 7 of 9 runs above it).
DEFORMATION_MIN = 0.035
FINE_DETAIL_MIN = 1.6  # edge-band high-frequency energy relative to the whole frame (info)
NARROW_EDGE_REGION = 8  # NOVA default edge region (px)
WIDE_EDGE_REGION = 48  # hair/screen/motion presets
BICUBIC_REASON = (
    "Natural background, steady subject: a sharper input never raised edge error on 7 keyed "
    "clips with the 8 px region (0-1.3% lower; up to 5% with 48 px)."
)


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
    deformation: float = 0.0  # mean 1 - IoU of consecutive masks after centring (0 for one)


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
    frame_numbers: Sequence[int] | None = None,
) -> ShotFeatures:
    """Measure a shot from (RGB frame, subject mask) samples in frame order.

    Motion and shape change are measured only between samples whose ``frame_numbers``
    differ by one (consecutive frames); without numbers every neighbour pair counts.
    """
    if not samples:
        raise ValueError("analyze_shot needs at least one sample")
    if frame_numbers is not None and len(frame_numbers) != len(samples):
        raise ValueError("frame_numbers must match samples")
    screens: list[tuple[str, float]] = []
    details: list[float] = []
    scales: list[float] = []
    fractions: list[float] = []
    shifts: list[float] = []
    ious: list[float] = []
    deformations: list[float] = []
    previous: NDArray[np.bool_] | None = None
    previous_number: int | None = None
    for index, (rgb, mask) in enumerate(samples):
        number = None if frame_numbers is None else int(frame_numbers[index])
        consecutive = number is None or (
            previous_number is not None and number == previous_number + 1
        )
        if rgb.shape[:2] != mask.shape:
            raise ValueError("frame and mask sizes differ")
        mask = mask.astype(bool)
        if not mask.any():
            continue
        screens.append(_screen(rgb, mask))
        details.append(_edge_detail(rgb, mask))
        scales.append(_crop_scale(mask))
        fractions.append(float(mask.mean()))
        if previous is not None and consecutive:
            union = int((mask | previous).sum())
            ious.append(float((mask & previous).sum() / union) if union else 1.0)
            ys, xs = np.nonzero(mask)
            pys, pxs = np.nonzero(previous)
            size = float(np.sqrt(mask.sum()))
            shift = float(np.hypot(ys.mean() - pys.mean(), xs.mean() - pxs.mean()))
            shifts.append(shift / max(size, 1.0))
            dy = int(round(ys.mean() - pys.mean()))
            dx = int(round(xs.mean() - pxs.mean()))
            centred = np.roll(np.roll(previous, dy, axis=0), dx, axis=1)
            union = int((mask | centred).sum())
            deformations.append(1.0 - float((mask & centred).sum() / union) if union else 0.0)
        previous = mask
        previous_number = number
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
        deformation=round(float(np.mean(deformations)), 4) if deformations else 0.0,
    )


def recommend(
    features: ShotFeatures, *, comfyui_fast_available: bool | None = None
) -> ShotReport:
    """Turn measured features into per-setting recommendations (rules ``RULES_VERSION``)."""
    fast = (
        features.motion_shift > FAST_MOTION_SHIFT or features.motion_iou < FAST_MOTION_IOU
    )
    scene: list[str] = []
    recs: list[Recommendation] = []
    low, high = SCREEN_BORDERLINE
    if low <= features.screen_coverage < high:
        scene.append(
            f"borderline screen detection ({features.screen_coverage:.0%}): check yourself"
        )
    if features.screen != "none":
        scene.append(f"{features.screen} screen ({features.screen_coverage:.0%} around subject)")
    if fast:
        scene.append("fast motion")
    if features.edge_detail >= FINE_DETAIL_MIN:
        scene.append("fine edge detail")

    # Edge region (v6): 8 px on every shot. With real SAM 2.1 masks the narrow region had the lower
    # edge error on 20 of 23 runs (always-8 0.0764 vs v5 0.0809 vs best-per-run 0.0748); 48 px was
    # steadier on most runs and more accurate only on long hair moving away from the body.
    deforming = features.deformation >= DEFORMATION_MIN
    if deforming:
        scene.append(f"shape changes between frames ({features.deformation:.0%})")
    notes = []
    if deforming:
        notes.append(
            " The silhouette changes shape between frames (flying hair or cloth): 8 px was still "
            "more accurate on most such runs, but the 48 px region (Flying hair preset) flickered "
            "about 15-25% less and won on long hair moving away from the body; choose it if the "
            "edge flickers."
        )
    elif features.screen != "none":
        notes.append(
            " On screen plates the 48 px region was steadier over time; choose it if the edge "
            "flickers."
        )
    if fast:
        notes.append(
            " Fast rigid motion with blur also matted better with 8 px (about half the error "
            "at 24-48 px/frame)."
        )
    recs.append(Recommendation(
        "edge_region", str(NARROW_EDGE_REGION),
        "The narrow region gave the lower edge error on 20 of 23 clips with real tracker masks "
        "(mean 0.076 vs 0.099 for 48 px)." + "".join(notes),
        "2026-11-30_exr_linear_truth",
    ))
    if fast or deforming:
        recs.append(Recommendation(
            "temporal_smoothing", "standard",
            "Moving subject: smoothing along optical flow is cheap and never hurt (dtSSD -0-2%).",
            "2026-11-29_motion_benchmarks",
        ))
    else:
        recs.append(Recommendation(
            "temporal_smoothing", "off", "Steady subject: no smoothing needed.",
            "2026-11-29_preset_validation",
        ))
    if features.screen != "none":
        recs.append(Recommendation(
            "edge_colour", "estimated",
            "Removes the screen colour from semi-transparent edges (with the HR model).",
            "2026-11-26 green-screen trial (20261126_GREENSCREEN_TEST_AND_HAIR_RESEARCH.md)",
        ))

    if features.screen != "none" or fast or deforming:
        recs.append(Recommendation(
            "matting_input_resample", "bilinear",
            "Screen or moving subject: the sharper bicubic input added 2-5% flicker on screen "
            "clips.",
            "2026-11-29_birefnet_resampling",
        ))
    else:
        recs.append(Recommendation(
            "matting_input_resample", "bicubic", BICUBIC_REASON,
            "2026-11-29_preset_validation",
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
    recipe: AlphaExtractionRecipe, report: ShotReport, *, hr_model: bool = True
) -> AlphaExtractionRecipe:
    """Recipe with the report's settings applied; the alpha mode is unchanged.

    ``hr_model`` is kept for callers; edge colour is only recommended for screens, where
    the HR model handles it (the lite model leaves screen colour to comp despill).
    """
    values: dict[str, object] = {}
    region = report.recommendation("edge_region")
    if region is not None:
        values["matting_unknown_radius"] = int(region.value)
    smoothing = report.recommendation("temporal_smoothing")
    if smoothing is not None:
        values["temporal_smoothing"] = smoothing.value
    colour = report.recommendation("edge_colour")
    if colour is not None and hr_model:
        values["foreground_color"] = colour.value
    resample = report.recommendation("matting_input_resample")
    if resample is not None and recipe.mode == "birefnet_onnx":
        values["matting_input_resample"] = resample.value
    return AlphaExtractionRecipe.model_validate({**recipe.model_dump(), **values})
