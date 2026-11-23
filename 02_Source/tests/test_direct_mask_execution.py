from threading import Event

import numpy as np
import pytest

from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
from nova_layer.app.video_extraction_service import (
    DirectMaskExtractionService,
    FrameExtractionInput,
    VideoExtractionError,
)
from nova_layer.domain.models import AlphaExtractionRecipe


def test_direct_copy_preserves_fractional_alpha_and_unpremultiplied_rgb():
    rgb = np.array([[[180, 90, 40], [50, 60, 70], [10, 20, 30]]], np.uint8)
    mask = np.array([[0, 127, 255]], np.uint8)
    original_rgb, original_mask = rgb.copy(), mask.copy()
    result = DirectMaskExtractionService().extract_frame(FrameExtractionInput(3, rgb, mask))
    np.testing.assert_array_equal(result.rgba[:, :, :3], original_rgb)
    np.testing.assert_array_equal(result.rgba[:, :, 3], original_mask)
    result.rgba[:] = 0
    np.testing.assert_array_equal(rgb, original_rgb)
    np.testing.assert_array_equal(mask, original_mask)


def test_effective_record_ignores_unused_matting_parameters():
    staged = []
    recipe = AlphaExtractionRecipe(matting_unknown_radius=42, matting_refinement_strength=0.2)
    result = extract_alpha_clip(
        AlphaClipRequest(0, 0, ((0, "mask.png"),), recipe), DirectMaskExtractionService(),
        read_frame=lambda _: np.full((1, 2, 3), 120, np.uint8),
        read_mask=lambda _: np.array([[1, 254]], np.uint8),
        stage_frame=lambda output: staged.append(output) or "frame.png",
        should_cancel=lambda: False, report_progress=lambda *_: None,
    )
    assert result.alpha_extraction.recipe == AlphaExtractionRecipe()
    assert result.alpha_extraction.algorithm == "direct_mask_rgba_v1"
    np.testing.assert_array_equal(staged[0].rgba[:, :, 3], [[1, 254]])


def test_direct_mask_cannot_silently_replace_matting():
    with pytest.raises(VideoExtractionError) as error:
        DirectMaskExtractionService().extract_frame(
            FrameExtractionInput(0, np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.uint8)),
            provider_options={"extraction_settings": {"matting_backend": "neural_onnx"}},
        )
    assert error.value.code == "MODE_MISMATCH"


def test_cancelled_direct_work_does_not_stage():
    cancelled = Event()
    cancelled.set()
    with pytest.raises(VideoExtractionError) as error:
        DirectMaskExtractionService().extract_frame(
            FrameExtractionInput(0, np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.uint8)),
            should_cancel=cancelled.is_set,
        )
    assert error.value.code == "CANCELLED"


@pytest.mark.parametrize("rgb, mask", [
    (np.zeros((2, 2, 3), np.float32), np.zeros((2, 2), np.uint8)),
    (np.zeros((2, 2, 3), np.uint8), np.zeros((3, 2), np.uint8)),
    (np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), np.float32)),
])
def test_invalid_pixels_are_rejected(rgb, mask):
    with pytest.raises(ValueError):
        DirectMaskExtractionService().extract_frame(FrameExtractionInput(0, rgb, mask))
