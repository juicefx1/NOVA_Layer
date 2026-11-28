"""Recommended Matte Edge Settings, from the 2026-11 plate separation trials.

Presets change only the edge settings of a recipe; the alpha mode (BiRefNet, Neural,
Colour) stays as the artist chose it. Evidence: 00_Project/01_Implementation/
20261124_BIREFNET_EDGE_TRIAL.md and 05_Documents/User/SMART_LAYER_ALPHA_WORKFLOW.md.

2026-11-29 (00_Project/09_Research_Archive/2026-11-29_preset_validation): on keyed ground
truth the 48 px edge region beat 8 px only for fast, flying long hair; for steady hair it
added error (short hair 0.0407 vs 0.0322, also with SAM 2.1 masks). The Hair preset now uses
the narrow region; Motion keeps 48 px; Screen keeps 48 px (8 px was more accurate on 4 of 5
screen plates but 48 px steadier over time on 4 of 5).
"""

from __future__ import annotations

from dataclasses import dataclass

from nova_layer.domain.models import AlphaExtractionRecipe

HAIR_EDGE_REGION = 48  # wide region (Screen, Motion); name kept for compatibility
WIDE_EDGE_REGION = HAIR_EDGE_REGION
NARROW_EDGE_REGION = 8  # Hair preset since 2026-11-29 (= NOVA default)


@dataclass(frozen=True, slots=True)
class AlphaPreset:
    key: str
    label: str
    description: str


PRESETS: tuple[AlphaPreset, ...] = (
    AlphaPreset(
        "hair", "Hair / natural background",
        "8 px edge region and edge colour estimation to remove the old background from "
        "semi-transparent hair. For long hair flying in fast motion use Fast motion (48 px): "
        "on tested shots the wide region helped only there.",
    ),
    AlphaPreset(
        "screen", "Blue / green screen",
        "Wide edge region. With the BiRefNet HR model, edge colour estimation removes the "
        "screen colour; with the lite model it is left off (despill in comp instead).",
    ),
    AlphaPreset(
        "motion", "Fast motion / motion blur",
        "Wide edge region and standard temporal smoothing. Edge colour estimation only "
        "with the HR model: the lite model under-estimates blurred alpha, which edge "
        "colour turns into dark or complementary-coloured patches.",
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
                NARROW_EDGE_REGION if preset == "hair" else WIDE_EDGE_REGION
            ),
            "matting_refinement_strength": 1.0,
            "matting_preserve_known_regions": True,
            "foreground_color": "estimated" if estimated else "source",
            "temporal_smoothing": "standard" if preset == "motion" else "off",
        }
    return AlphaExtractionRecipe.model_validate({**recipe.model_dump(), **values})
