from threading import Event

import numpy as np
import pytest

from nova_layer.app.alpha_extraction import composite_alpha_preview
from nova_layer.app.project_controller import ProjectController
from nova_layer.app.video_extraction_service import FrameExtractionInput, VideoExtractionError


def test_color_matting_estimates_continuous_alpha_and_keeps_source():
    controller = ProjectController()
    assert controller.set_alpha_extraction_mode("color_affinity")
    rgb = np.full((64, 64, 3), 40, np.uint8)
    rgb[16:48, 16:48] = 220
    rgb[14:18, 16:48] = 130
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 16:48] = 255
    try:
        result = controller._background_removal().extract_frame(FrameExtractionInput(0, rgb, mask))
        alpha = result.rgba[:, :, 3]
        assert np.any((alpha > 0) & (alpha < 255))
        assert alpha[32, 32] == 255
        assert alpha[0, 0] == 0
        np.testing.assert_array_equal(result.rgba[:, :, :3], rgb)
        assert result.diagnostics["provider_id"] == "local.matting"
        assert controller.background_removal_provider_available()[0]
    finally:
        assert controller.shutdown()


def test_unavailable_neural_matting_does_not_fall_back(monkeypatch):
    import nova_layer.app.alpha_extraction as module

    monkeypatch.setattr(module, "probe_neural_matting_availability", lambda: (
        "unavailable", "MODEL_MISSING: no ONNX matting model configured"
    ))
    controller = ProjectController()
    try:
        assert controller.set_alpha_extraction_mode("neural_onnx")
        assert not controller.background_removal_provider_available()[0]
        with pytest.raises(VideoExtractionError, match="MODEL_MISSING"):
            controller._background_removal()
        assert controller.alpha_extraction_mode == "neural_onnx"
    finally:
        assert controller.shutdown()


def test_mode_is_locked_during_processing(qtbot):
    controller = ProjectController()
    release = Event()
    try:
        assert controller._jobs.start("alpha", lambda *_: release.wait(5))
        assert not controller.set_alpha_extraction_mode("color_affinity")
        assert controller.alpha_extraction_mode == "mask_refine"
    finally:
        release.set()
        assert controller.shutdown()


def test_changing_mode_releases_engine():
    controller = ProjectController()
    assert controller.set_alpha_extraction_mode("color_affinity")
    controller._background_removal()
    engine = controller._alpha_extraction_engine
    assert engine._backend_cache
    assert controller.set_alpha_extraction_mode("mask_refine")
    assert not engine._backend_cache
    assert controller._background_removal_service is None
    assert controller.shutdown()


def test_preview_composites_fractional_alpha_without_modifying_rgba():
    rgba = np.array([[[200, 100, 0, 255], [200, 100, 0, 0], [200, 100, 0, 128]]], np.uint8)
    before = rgba.copy()
    preview = composite_alpha_preview(rgba)
    np.testing.assert_array_equal(preview[0, 0], [200, 100, 0])
    np.testing.assert_array_equal(preview[0, 1], [48, 48, 48])
    np.testing.assert_array_equal(preview[0, 2], [124, 74, 24])
    np.testing.assert_array_equal(rgba, before)


def test_color_matting_improves_a_known_soft_edge_over_binary_alpha():
    from nova_layer.app.alpha_extraction import create_matting_engine
    from nova_layer.app.video_extraction_service import VideoExtractionService

    truth = np.clip((np.arange(64, dtype=np.float32) - 24) / 16, 0, 1)
    truth = np.broadcast_to(truth, (64, 64))
    foreground = np.array([220, 170, 90], np.float32)
    background = np.array([20, 50, 120], np.float32)
    rgb = np.rint(truth[:, :, None] * foreground + (1 - truth[:, :, None]) * background)
    rgb = rgb.astype(np.uint8)
    mask = np.where(truth >= 0.5, 255, 0).astype(np.uint8)
    engine = create_matting_engine("color_affinity")
    try:
        result = VideoExtractionService(engine).extract_frame(FrameExtractionInput(0, rgb, mask))
        alpha = result.rgba[:, :, 3].astype(np.float32) / 255
        region = (truth > 0) & (truth < 1)
        binary_error = np.mean(np.abs(mask.astype(np.float32)[region] / 255 - truth[region]))
        matte_error = np.mean(np.abs(alpha[region] - truth[region]))
        assert matte_error < binary_error * 0.25
    finally:
        engine.shutdown()
