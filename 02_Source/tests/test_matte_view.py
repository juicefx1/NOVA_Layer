"""Matte review renderings of a straight-alpha RGBA preview (display only)."""

import numpy as np
import pytest

from nova_layer.app.alpha_extraction import (
    MATTE_VIEW_MODES,
    composite_alpha_preview,
    render_matte_view,
)


def _rgba() -> np.ndarray:
    rgba = np.zeros((4, 6, 4), np.uint8)
    rgba[..., :3] = (100, 200, 50)
    rgba[:, 3:, 3] = 255
    rgba[:, 2, 3] = 128
    return rgba


def test_each_mode() -> None:
    rgba = _rgba()
    np.testing.assert_array_equal(render_matte_view(rgba, "composite"),
                                  composite_alpha_preview(rgba))
    alpha = render_matte_view(rgba, "alpha")
    assert alpha[0, 0].tolist() == [0, 0, 0] and alpha[0, 2].tolist() == [128] * 3
    assert render_matte_view(rgba, "black")[0, 0].tolist() == [0, 0, 0]
    assert render_matte_view(rgba, "black")[0, 5].tolist() == [100, 200, 50]
    assert render_matte_view(rgba, "source")[0, 0].tolist() == [100, 200, 50]
    overlay = render_matte_view(rgba, "overlay")
    assert overlay[0, 5].tolist() == [100, 200, 50]
    assert overlay[0, 0, 0] > 100 and overlay[0, 0, 1] < 200
    for mode in MATTE_VIEW_MODES:
        out = render_matte_view(rgba, mode)
        assert out.shape == (4, 6, 3) and out.dtype == np.uint8


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        render_matte_view(np.zeros((4, 4, 3), np.uint8), "alpha")
    with pytest.raises(ValueError):
        render_matte_view(_rgba(), "difference")


def test_overlay_and_source_use_the_plate_when_given() -> None:
    rgba = _rgba()
    plate = np.full((4, 6, 3), 10, np.uint8)
    assert render_matte_view(rgba, "source", source_rgb=plate)[0, 0].tolist() == [10, 10, 10]
    overlay = render_matte_view(rgba, "overlay", source_rgb=plate)
    assert overlay[0, 5].tolist() == [10, 10, 10]  # inside the matte: plate untouched
    wrong = np.zeros((2, 2, 3), np.uint8)  # mismatched plate is ignored
    assert render_matte_view(rgba, "source", source_rgb=wrong)[0, 0].tolist() == [100, 200, 50]
