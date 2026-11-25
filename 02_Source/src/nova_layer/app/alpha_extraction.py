"""Explicit alpha extraction choices for the Smart Layer video workflow."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import AlphaExtractionMode as AlphaExtractionMode
from nova_layer.domain.models import AlphaExtractionRecipe, AlphaExtractionRecord
from nova_layer.object_workflow.adapters.birefnet_matting import probe_birefnet_availability
from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LocalMattingExtractionEngine,
)
from nova_layer.object_workflow.adapters.neural_matting import probe_neural_matting_availability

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
