"""Recommended Matte Edge Settings, from the 2026-11 plate separation trials.

Presets change only the edge settings of a recipe; the alpha mode (BiRefNet, Neural,
Colour) stays as the artist chose it. Evidence: 00_Project/01_Implementation/
20261124_BIREFNET_EDGE_TRIAL.md and 05_Documents/User/SMART_LAYER_ALPHA_WORKFLOW.md.

2026-11-29 (00_Project/09_Research_Archive/2026-11-29_preset_validation): on keyed ground
truth the 48 px edge region beat 8 px only for fast, flying long hair; for steady hair it
added error (short hair 0.0407 vs 0.0322, also with SAM 2.1 masks). The Hair preset now uses
the narrow region; Screen keeps 48 px (8 px was more accurate on 4 of 5 screen plates but
48 px steadier over time on 4 of 5).
2026-11-29 (…/2026-11-29_motion_benchmarks): with rigid motion and physically blurred keyed
subjects at 0-48 px/frame, 8 px had about half the edge error of 48 px. The wide region pays
off only when the silhouette changes shape (hair flying past the mask), so Motion is now 8 px
+ smoothing and the new Flying hair preset carries 48 px + smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass

from nova_layer.domain.models import AlphaExtractionRecipe

HAIR_EDGE_REGION = 48  # wide region (Screen, Flying hair); name kept for compatibility
WIDE_EDGE_REGION = HAIR_EDGE_REGION
NARROW_EDGE_REGION = 8  # Hair and Motion presets since 2026-11-29 (= NOVA default)
_WIDE_PRESETS = ("screen", "flying_hair")
_SMOOTHED_PRESETS = ("motion", "flying_hair")


@dataclass(frozen=True, slots=True)
class AlphaPreset:
    key: str
    label: str
    description: str


PRESETS: tuple[AlphaPreset, ...] = (
    AlphaPreset(
        "hair", "Hair / natural background",
        "8 px edge region and edge colour estimation to remove the old background from "
        "semi-transparent hair. For hair flying out past the mask use Flying hair (48 px): "
        "on tested shots the wide region helped only there.",
    ),
    AlphaPreset(
        "screen", "Blue / green screen",
        "Wide edge region. With the BiRefNet HR model, edge colour estimation removes the "
        "screen colour; with the lite model it is left off (despill in comp instead).",
    ),
    AlphaPreset(
        "motion", "Fast motion / motion blur",
        "8 px edge region and standard temporal smoothing (a wide region doubled the edge "
        "error on fast, blurred test shots). Edge colour estimation only with the HR model: "
        "the lite model under-estimates blurred alpha, which edge colour turns into dark or "
        "complementary-coloured patches.",
    ),
    AlphaPreset(
        "flying_hair", "Flying hair / changing silhouette",
        "Wide 48 px edge region and standard temporal smoothing, for hair or cloth that flies "
        "out past the mask and changes shape between frames (the only case where the wide "
        "region lowered edge error). Edge colour estimation only with the HR model.",
    ),
    AlphaPreset(
        "default", "Defaults",
        "NOVA defaults: 8 px edge region, source edge colour, no temporal smoothing.",
    ),
)
PRESET_KEYS = tuple(preset.key for preset in PRESETS)


def hr_matting_model_installed() -> bool:
    """True when BiRefNet resolves to an HR (Swin-L) matting model (1024 or 2K)."""
    try:
        from nova_layer.object_workflow.adapters.birefnet_matting import (
            HR_MODEL_FILENAMES,
            resolve_birefnet_model,
        )
        from nova_layer.object_workflow.adapters.comfyui_birefnet import (
            RUNTIME_COMFYUI,
            birefnet_runtime,
        )
        from nova_layer.object_workflow.adapters.neural_matting import MattingBackendError
    except ImportError:  # pragma: no cover - optional dependency missing
        return False
    try:
        if birefnet_runtime() == RUNTIME_COMFYUI:
            return True  # ComfyUI's core BiRefNet is always the Swin-L (HR-class) network
    except MattingBackendError:
        return False
    resolved = resolve_birefnet_model()
    return resolved is not None and resolved.name in HR_MODEL_FILENAMES


def apply_alpha_preset(
    recipe: AlphaExtractionRecipe, preset: str, *, hr_model: bool
) -> AlphaExtractionRecipe:
    """Return ``recipe`` with the preset's edge settings; the alpha mode is kept."""
    if preset not in PRESET_KEYS:
        raise ValueError(f"Unknown alpha preset: {preset!r}")
    defaults = AlphaExtractionRecipe()
    if preset == "default":
        values = {
            "matting_unknown_radius": defaults.matting_unknown_radius,
            "matting_refinement_strength": defaults.matting_refinement_strength,
            "matting_preserve_known_regions": defaults.matting_preserve_known_regions,
            "foreground_color": defaults.foreground_color,
            "temporal_smoothing": defaults.temporal_smoothing,
        }
    else:
        estimated = preset == "hair" or hr_model
        values = {
            "matting_unknown_radius": (
                WIDE_EDGE_REGION if preset in _WIDE_PRESETS else NARROW_EDGE_REGION
            ),
            "matting_refinement_strength": 1.0,
            "matting_preserve_known_regions": True,
            "foreground_color": "estimated" if estimated else "source",
            "temporal_smoothing": "standard" if preset in _SMOOTHED_PRESETS else "off",
        }
    return AlphaExtractionRecipe.model_validate({**recipe.model_dump(), **values})
