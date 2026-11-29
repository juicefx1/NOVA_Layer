import numpy as np
import pytest

from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LegacyColorAffinityMattingBackend,
    _box_blur_2d,
    _local_colour_mean,
)
from nova_layer.object_workflow.adapters.statistical_edge import refine_statistical_alpha
from nova_layer.object_workflow.adapters.trimap import build_trimap_from_binary_mask


def fixture(soft=True, noise=0):
    y, x = np.mgrid[:64, :96]
    alpha = np.clip((x - 42) / 12, 0, 1) if soft else (x >= 48).astype(float)
    linear = np.array([0.05, 0.12, 0.3]) + alpha[..., None] * np.array([0.65, 0.25, -0.27])
    linear += np.random.default_rng(7).normal(0, noise, linear.shape)
    linear = np.clip(linear, 0, 1)
    rgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    rgb = np.rint(rgb * 255).astype(np.uint8)
    trimap = build_trimap_from_binary_mask(
        width=96, height=64, binary_foreground=x >= 48, unknown_radius=8
    )
    return rgb, alpha, trimap


def run(rgb, trimap, depth=None):
    return refine_statistical_alpha(
        rgb,
        trimap.as_array(),
        trimap.unknown_radius,
        _local_colour_mean,
        _box_blur_2d,
        lambda: False,
        depth,
    )


@pytest.mark.parametrize("noise", [0, 0.008])
def test_soft_edge_error_improves_over_distance_ratio(noise):
    rgb, expected, trimap = fixture(noise=noise)
    old = LegacyColorAffinityMattingBackend().estimate_alpha(
        source_rgb=rgb, trimap=trimap, should_cancel=lambda: False
    )
    result = run(rgb, trimap)
    band = trimap.as_array() == 128
    old_mae = np.mean(abs(old[band] - expected[band]))
    new_mae = np.mean(abs(result[band] - expected[band]))
    print({"noise": noise, "old_mae": float(old_mae), "new_mae": float(new_mae)})
    assert new_mae < old_mae * 0.75
    assert new_mae < 0.03
    np.testing.assert_array_equal(result[trimap.as_array() == 255], 1)
    np.testing.assert_array_equal(result[trimap.as_array() == 0], 0)


def test_sharp_edge_is_not_uniformly_feathered():
    rgb, expected, trimap = fixture(soft=False, noise=0.004)
    result = run(rgb, trimap)
    assert np.mean(abs(result - expected)) < 0.01
    assert np.max(result[:, 47]) < 0.05
    assert np.min(result[:, 48]) > 0.95


def test_depth_validation_and_determinism():
    rgb, _, trimap = fixture()
    depth = np.zeros((64, 96), np.float32)
    depth[:, 48:] = 1
    np.testing.assert_array_equal(run(rgb, trimap, depth), run(rgb, trimap, depth))
    with pytest.raises(ValueError):
        run(rgb, trimap, depth[:2])
    depth[0, 0] = np.nan
    with pytest.raises(ValueError):
        run(rgb, trimap, depth)


def test_one_pixel_strand_keeps_coverage_without_side_halo():
    from nova_layer.object_workflow.adapters.trimap import Trimap

    truth = np.zeros((64, 96))
    truth[:, 70:] = 1
    truth[:, 48] = 1
    rgb = np.rint(np.array([20, 40, 90]) + truth[..., None] * np.array([190, 120, -50])).astype(
        np.uint8
    )
    labels = np.full(truth.shape, 128, np.uint8)
    labels[:, :20] = 0
    labels[:, 70:] = 255
    trimap = Trimap(96, 64, labels.tobytes(), "test", 8)
    result = run(rgb, trimap)
    assert result[:, 48].min() > 0.98
    assert result[:, 47].max() < 0.02 and result[:, 49].max() < 0.02


def test_depth_discontinuity_reduces_cross_boundary_smoothing():
    rgb, truth, trimap = fixture(soft=False, noise=0.008)
    rgb = (rgb.astype(float) * 0.05 + 120).astype(np.uint8)
    depth = np.zeros(truth.shape)
    depth[:, 48:] = 1
    without = run(rgb, trimap)
    with_depth = run(rgb, trimap, depth)
    assert np.mean(abs(with_depth[:, 46:50] - truth[:, 46:50])) < np.mean(
        abs(without[:, 46:50] - truth[:, 46:50])
    )


def test_real_engine_preserves_rgb_and_records_optional_depth():
    from nova_layer.object_workflow.adapters.local_matting_extraction import (
        LocalMattingExtractionEngine,
    )
    from nova_layer.object_workflow.domain.binary_mask import BinaryMask
    from nova_layer.object_workflow.ports.precision_extraction import (
        PrecisionExtractionRequest,
        PrecisionExtractionSuccess,
    )

    rgb, truth, _ = fixture()
    request = PrecisionExtractionRequest(
        "statistics-test",
        96,
        64,
        rgb.tobytes(),
        BinaryMask.from_pixels(96, 64, np.where(truth >= 0.5, 255, 0).astype(np.uint8).tobytes()),
        {"depth_guidance": np.zeros(truth.shape, np.float32)},
    )
    result = LocalMattingExtractionEngine().extract(request)
    assert isinstance(result, PrecisionExtractionSuccess)
    assert result.diagnostics["algorithm"] == "statistical_color_matting_v2"
    assert result.diagnostics["depth_guidance_used"]
    np.testing.assert_array_equal(
        np.frombuffer(result.image.data, np.uint8).reshape(64, 96, 4)[:, :, :3], rgb
    )


def test_cancel_stops_refinement_before_publishing_result():
    from nova_layer.object_workflow.adapters.local_matting_extraction import (
        LocalMattingExtractionEngine,
    )
    from nova_layer.object_workflow.domain.binary_mask import BinaryMask
    from nova_layer.object_workflow.ports.precision_extraction import (
        PrecisionExtractionError,
        PrecisionExtractionRequest,
    )

    rgb, truth, _ = fixture()
    request = PrecisionExtractionRequest(
        "cancel-edge",
        96,
        64,
        rgb.tobytes(),
        BinaryMask.from_pixels(96, 64, np.where(truth >= 0.5, 255, 0).astype(np.uint8).tobytes()),
        {"should_cancel": lambda: True},
    )
    result = LocalMattingExtractionEngine().extract(request)
    assert isinstance(result, PrecisionExtractionError)
    assert result.error_code == "CANCELLED"
