"""Foreground colour estimation (edge decontamination) for straight-alpha renders."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from nova_layer.app.alpha_extraction import recipe_options
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.object_workflow.adapters.foreground_estimation import (
    ForegroundEstimationCancelled,
    decontaminate_rgb,
    linear_to_srgb,
    srgb_to_linear,
)
from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LocalMattingExtractionEngine,
)
from nova_layer.object_workflow.adapters.trimap import TRIMAP_FOREGROUND, TRIMAP_UNKNOWN
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.ports.precision_extraction import PrecisionExtractionRequest


def _scene(height: int = 120, width: int = 200):
    """Composite of a known foreground over a green background with a soft, hairy edge."""
    yy, xx = np.indices((height, width))
    foreground = np.dstack([
        0.55 + 0.2 * np.sin(xx / 15), 0.35 + 0.1 * np.cos(yy / 11), 0.25 + 0.05 * np.sin(xx / 9)
    ]).astype(np.float32)
    background = np.dstack([
        0.05 + 0.04 * np.sin(yy / 7), 0.6 + 0.2 * np.cos(xx / 20), 0.1 + 0.05 * np.sin(xx / 8)
    ]).astype(np.float32)
    radius = np.hypot(xx - width / 2, yy - height / 2)
    alpha = np.clip((40 - radius) / 14, 0, 1)
    strands = (np.sin(np.arctan2(yy - height / 2, xx - width / 2) * 40) > 0.6)
    strands &= (radius > 33) & (radius < 58)
    alpha = np.where(strands, np.maximum(alpha, np.clip((60 - radius) / 27, 0, 1) * 0.8), alpha)
    alpha = alpha.astype(np.float32)
    image = alpha[..., None] * foreground + (1 - alpha[..., None]) * background
    source = np.rint(linear_to_srgb(image) * 255).astype(np.uint8)
    return source, alpha, foreground


def _composite_error(rgb, alpha, foreground, mask):
    linear = srgb_to_linear(rgb.astype(np.float32) / 255.0)
    over_white = alpha[..., None] * linear + (1 - alpha[..., None])
    truth = alpha[..., None] * foreground + (1 - alpha[..., None])
    return float(np.abs(over_white - truth)[mask].mean())


def test_estimated_foreground_removes_background_halo():
    source, alpha, foreground = _scene()
    soft = (alpha > 0.05) & (alpha < 0.95)
    output, info = decontaminate_rgb(source, alpha)
    naive = _composite_error(source, alpha, foreground, soft)
    estimated = _composite_error(output, alpha, foreground, soft)
    assert estimated < naive * 0.35
    assert info["algorithm"] == "multilevel_foreground_v1"
    assert info["soft_pixels"] > 0


def test_opaque_and_transparent_pixels_keep_exact_source_values():
    source, alpha, _ = _scene()
    output, _ = decontaminate_rgb(source, alpha)
    assert np.array_equal(output[alpha >= 1.0], source[alpha >= 1.0])
    assert np.array_equal(output[alpha <= 0.0], source[alpha <= 0.0])
    assert output.dtype == np.uint8 and output.shape == source.shape


def test_hard_mask_is_returned_unchanged_without_work():
    source, alpha, _ = _scene()
    binary = (alpha > 0.5).astype(np.float32)
    output, info = decontaminate_rgb(source, binary)
    assert np.array_equal(output, source)
    assert info["region"] is None


def test_estimation_honours_cancellation_and_validates_input():
    source, alpha, _ = _scene()
    with pytest.raises(ForegroundEstimationCancelled):
        decontaminate_rgb(source, alpha, should_cancel=lambda: True)
    with pytest.raises(ValueError):
        decontaminate_rgb(source[..., :2], alpha)
    with pytest.raises(ValueError):
        decontaminate_rgb(source, alpha[:-1])


class _SceneBackend:
    algorithm_name = "scene_alpha"

    def __init__(self, alpha):
        self.alpha = alpha

    def estimate_alpha(self, *, source_rgb, trimap, should_cancel):
        labels = trimap.as_array()
        alpha = np.where(labels == TRIMAP_FOREGROUND, 1.0, 0.0).astype(np.float32)
        unknown = labels == TRIMAP_UNKNOWN
        alpha[unknown] = self.alpha[unknown]
        return alpha


def _extract(foreground_color=None, via_settings=False):
    source, alpha, foreground = _scene()
    height, width = alpha.shape
    mask = BinaryMask.from_pixels(width, height, ((alpha > 0.5) * 255).astype(np.uint8).tobytes())
    kwargs = {"foreground_color": foreground_color} if foreground_color and not via_settings else {}
    engine = LocalMattingExtractionEngine(
        matting_unknown_radius=24, backend=_SceneBackend(alpha), **kwargs
    )
    options = (
        {"extraction_settings": {"foreground_color": foreground_color}} if via_settings else {}
    )
    result = engine.extract(PrecisionExtractionRequest(
        request_id=str(uuid4()), source_width=width, source_height=height,
        source_rgb=source.tobytes(), mask=mask, provider_options=options,
    ))
    rgba = np.frombuffer(result.image.data, dtype=np.uint8).reshape(height, width, 4)
    return result, rgba, source, foreground


@pytest.mark.parametrize("via_settings", [False, True])
def test_engine_applies_estimated_foreground_and_reports_policy(via_settings):
    result, rgba, source, foreground = _extract("estimated", via_settings=via_settings)
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    soft = (alpha > 0.05) & (alpha < 0.95)
    assert result.diagnostics["rgb_policy"] == "estimated_foreground"
    assert result.diagnostics["foreground_color"] == "estimated"
    assert result.diagnostics["foreground_estimation"]["soft_pixels"] > 0
    assert _composite_error(rgba[..., :3], alpha, foreground, soft) < _composite_error(
        source, alpha, foreground, soft
    )


def test_engine_default_keeps_source_rgb():
    result, rgba, source, _ = _extract()
    assert result.diagnostics["rgb_policy"] == "preserve_source"
    assert result.diagnostics["foreground_estimation"] is None
    assert np.array_equal(rgba[..., :3], source)


def test_engine_rejects_unknown_policy():
    with pytest.raises(ValueError, match="foreground_color"):
        LocalMattingExtractionEngine(foreground_color="magic")


def test_recipe_defaults_to_source_and_flows_to_engine_settings():
    assert AlphaExtractionRecipe().foreground_color == "source"
    recipe = AlphaExtractionRecipe(mode="neural_onnx", foreground_color="estimated")
    settings = recipe_options(recipe)["extraction_settings"]
    assert settings["foreground_color"] == "estimated"
    assert settings["matting_backend"] == "neural_onnx"
    with pytest.raises(ValueError):
        AlphaExtractionRecipe(foreground_color="other")
