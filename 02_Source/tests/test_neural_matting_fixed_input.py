"""Fixed-resolution model geometry and numerical output contracts."""
from types import SimpleNamespace

import numpy as np
import pytest

from nova_layer.object_workflow.adapters.neural_matting import (
    MattingBackendError,
    _extract_alpha_map,
    _fit_session_input,
    _resize_alpha,
)


class FixedSession:
    def get_inputs(self):
        return [SimpleNamespace(shape=[1, 4, 32, 32], name="input")]


@pytest.mark.parametrize("height,width,content", [(20, 80, (8, 32)), (80, 20, (32, 8))])
def test_letterbox_keeps_aspect_and_marks_padding_background(height, width, content):
    rgb = np.full((height, width, 3), 180, dtype=np.uint8)
    labels = np.full((height, width), 128, dtype=np.uint8)
    result, trimap, size = _fit_session_input(rgb, labels, FixedSession())
    assert size == content
    h, w = content
    assert result.shape == (32, 32, 3)
    assert np.all(result[:h, :w] == 180)
    assert np.all(trimap[:h, :w] == 128)
    assert np.all(trimap[h:, :] == 0)
    assert np.all(trimap[:, w:] == 0)


def test_alpha_resize_keeps_continuous_edges():
    alpha = _resize_alpha(np.array([[0., 1.], [0., 1.]]), height=8, width=8)
    assert np.any((alpha > 0) & (alpha < 1))
    assert np.all(alpha[:, 0] == 0)
    assert np.all(alpha[:, -1] == 1)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_model_output_is_rejected(bad):
    with pytest.raises(MattingBackendError, match="finite"):
        _extract_alpha_map(np.full((1, 1, 4, 4), bad), 4, 4)
