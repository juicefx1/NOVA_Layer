"""Explicit alpha extraction choices for the Smart Layer video workflow."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import AlphaExtractionMode as AlphaExtractionMode
from nova_layer.domain.models import AlphaExtractionRecipe, AlphaExtractionRecord
from nova_layer.object_workflow.adapters.birefnet_matting import probe_birefnet_availability
from nova_layer.object_workflow.adapters.comfyui_birefnet import (
    RUNTIME_COMFYUI,
    birefnet_runtime,
    probe_comfyui_birefnet,
)
from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LocalMattingExtractionEngine,
)
from nova_layer.object_workflow.adapters.neural_matting import (
    MattingBackendError,
    probe_neural_matting_availability,
)

ALPHA_EXTRACTION_MODES = ("mask_refine", "color_affinity", "neural_onnx", "birefnet_onnx")


def recipe_options(recipe: AlphaExtractionRecipe) -> dict[str, Any]:
    if recipe.mode == "mask_refine":
        return {"mask_policy_preserve_interior": True}
    return {"extraction_settings": {
        "edge_blur_radius": 0.0,
        "expand_contract_pixels": 0,
        "cleanup_radius": 0,
        "premultiply_alpha": False,
        "feather_radius": 0.0,
        "matting_foreground_threshold": 0.95,
        "matting_background_threshold": 0.05,
        "matting_backend": recipe.mode,
        # Temporal smoothing and the research prior run across frames in the clip
        # service, not in the provider.
        **recipe.model_dump(
            exclude={"mode", "recipe_version", "temporal_smoothing", "research_prior"},
        ),
    }}


def extraction_record(
    recipe: AlphaExtractionRecipe, diagnostics: dict[str, Any],
) -> AlphaExtractionRecord:
    """Select durable provenance only; never serialize provider model paths."""
    return AlphaExtractionRecord(
        recipe=recipe,
        algorithm=str(diagnostics.get("algorithm", diagnostics.get("mask_policy_id", "unknown"))),
        provider_id=str(diagnostics["provider_id"]),
        provider_version=str(diagnostics["provider_version"]),
        backend=diagnostics.get("backend_id", diagnostics.get("backend")),
        model_fingerprint=diagnostics.get("model_fingerprint"),
    )


def matting_availability(mode: AlphaExtractionMode) -> tuple[bool, str]:
    if mode == "color_affinity":
        return True, (
            "Statistical RGB color matting with adaptive edge smoothing; "
            "preserves known foreground/background."
        )
    if mode == "neural_onnx":
        status, message = probe_neural_matting_availability()
        return status == "available", message
    if mode == "birefnet_onnx":
        try:
            runtime = birefnet_runtime()
        except MattingBackendError as exc:
            return False, f"{exc.code}: {exc.message}"
        if runtime == RUNTIME_COMFYUI:
            status, message = probe_comfyui_birefnet()
        else:
            status, message = probe_birefnet_availability()
        return status == "available", message
    raise ValueError(f"Not a matting mode: {mode}")


def create_matting_engine(mode: AlphaExtractionMode) -> LocalMattingExtractionEngine:
    available, message = matting_availability(mode)
    if not available:
        raise ValueError(message)
    return LocalMattingExtractionEngine(matting_backend=mode)


def composite_alpha_preview(rgba: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Display straight RGBA over a checkerboard without altering export pixels."""
    height, width = rgba.shape[:2]
    yy, xx = np.indices((height, width))
    checks = np.where(((xx // 12 + yy // 12) % 2) == 0, 48, 72)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    composited = (
        np.rint(rgba[:, :, :3].astype(np.float32) * alpha + checks[:, :, None] * (1.0 - alpha))
        .clip(0, 255)
        .astype(np.uint8)
    )
    return np.asarray(composited, dtype=np.uint8)


# Ways to look at a straight-alpha RGBA result in the viewer (display only).
MATTE_VIEW_MODES: tuple[str, ...] = ("composite", "alpha", "overlay", "black", "source")
MATTE_VIEW_LABELS: dict[str, str] = {
    "composite": "Checkerboard",
    "alpha": "Alpha",
    "overlay": "Red Overlay",
    "black": "Over Black",
    "source": "Source RGB",
}


def render_matte_view(
    rgba: NDArray[np.uint8], mode: str, *, source_rgb: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    """Return an RGB image showing ``rgba`` in one matte review mode.

    composite: over a checkerboard; alpha: the matte in grey; overlay: the picture with
    everything the matte excludes tinted red (roto-style review of hair edges); black:
    premultiplied over black; source: the RGB channels without alpha.
    ``source_rgb`` (the plate frame) is used for overlay and source when given, because a
    render's RGB outside the matte may hold estimated edge colour, not the plate.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("rgba must be HxWx4")
    if mode not in MATTE_VIEW_MODES:
        raise ValueError(f"unknown matte view mode: {mode!r}")
    if mode == "composite":
        return composite_alpha_preview(rgba)
    if source_rgb is not None and source_rgb.shape != (*rgba.shape[:2], 3):
        source_rgb = None
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    if mode == "alpha":
        grey = np.repeat(rgba[:, :, 3:4], 3, axis=2)
        return np.ascontiguousarray(grey, dtype=np.uint8)
    if mode == "source":
        plate = rgba[:, :, :3] if source_rgb is None else source_rgb
        return np.ascontiguousarray(plate, dtype=np.uint8)
    if mode == "black":
        result = rgb * alpha
    else:  # overlay
        red = np.array([220.0, 30.0, 30.0], dtype=np.float32)
        base: NDArray[np.float32] = (
            rgb if source_rgb is None else source_rgb.astype(np.float32)
        )
        tinted = base * 0.45 + red * 0.55
        result = base * alpha + tinted * (1.0 - alpha)
    return np.asarray(np.rint(result).clip(0, 255), dtype=np.uint8)
