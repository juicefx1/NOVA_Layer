"""High-resolution tiled inference for fixed-input matting models."""

from types import SimpleNamespace

import numpy as np
import pytest

from nova_layer.object_workflow.adapters.neural_matting import (
    ALGORITHM_NAME,
    TILED_ALGORITHM_NAME,
    MattingBackendError,
    MattingCancelled,
    NeuralMattingBackend,
    plan_tiles,
    resolve_tile_mode,
)
from nova_layer.object_workflow.adapters.trimap import (
    TRIMAP_BACKGROUND,
    TRIMAP_FOREGROUND,
    TRIMAP_UNKNOWN,
)

MODEL = 32


class NativeResolutionSession:
    """Fixed-size model that is exact at native resolution: alpha = red channel.

    Any downscaling before inference loses the fine detail, which makes
    resolution loss directly measurable.
    """

    def __init__(self, size: int = MODEL, constant: float | None = None) -> None:
        self.size, self.constant, self.calls = size, constant, 0

    def get_inputs(self):
        return [SimpleNamespace(shape=[1, 4, self.size, self.size], name="rgb_trimap")]

    def get_outputs(self):
        return [SimpleNamespace(shape=[1, 1, self.size, self.size], name="alpha")]

    def run(self, _names, feed):
        self.calls += 1
        tensor = feed["rgb_trimap"]
        assert tensor.shape == (1, 4, self.size, self.size)
        alpha = tensor[0, 0].copy() if self.constant is None else np.full(
            tensor.shape[2:], self.constant, dtype=np.float32
        )
        return [alpha[np.newaxis, np.newaxis]]


class LabelTrimap:
    def __init__(self, labels):
        self.labels = labels

    def as_array(self):
        return self.labels


def _scene(height: int = 96, width: int = 160):
    """Fine stripes inside an unknown band around a foreground block."""
    yy, xx = np.indices((height, width))
    detail = ((np.sin(xx * 1.7) * np.cos(yy * 1.3) + 1.0) * 127.5).astype(np.uint8)
    rgb = np.dstack([detail, detail // 2, np.full_like(detail, 40)])
    labels = np.full((height, width), TRIMAP_BACKGROUND, dtype=np.uint8)
    labels[20:76, 40:120] = TRIMAP_UNKNOWN
    labels[32:64, 56:104] = TRIMAP_FOREGROUND
    expected = rgb[..., 0].astype(np.float32) / 255.0
    expected[labels == TRIMAP_FOREGROUND] = 1.0
    expected[labels == TRIMAP_BACKGROUND] = 0.0
    return rgb, labels, expected


def _backend(session, **kwargs):
    return NeuralMattingBackend(
        model_path="unused.onnx", session_factory=lambda _path: session, environ={}, **kwargs
    )


def _run(backend, rgb, labels, cancel=lambda: False):
    backend._resolved_model, backend._fingerprint = None, "test"
    backend._session = backend._session_factory(None)
    return backend.estimate_alpha(source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=cancel)


def test_tiled_inference_keeps_native_detail_that_global_letterbox_loses():
    rgb, labels, expected = _scene()
    unknown = labels == TRIMAP_UNKNOWN
    global_alpha = _run(_backend(NativeResolutionSession(), tile_mode="global"), rgb, labels)
    tiled_backend = _backend(NativeResolutionSession())
    tiled_alpha = _run(tiled_backend, rgb, labels)
    global_error = float(np.abs(global_alpha - expected)[unknown].mean())
    tiled_error = float(np.abs(tiled_alpha - expected)[unknown].mean())
    assert tiled_error < 1e-3
    assert global_error > 0.1
    assert tiled_backend.algorithm_name == TILED_ALGORITHM_NAME
    meta = tiled_backend.last_run_metadata
    assert meta["tiling"]["mode"] == "tiled"
    assert meta["tiling"]["processing_scale"] == 1.0
    assert meta["inference_resolution"] == [160, 96]
    assert meta["resized_for_inference"] is False


def test_overlap_blending_is_seamless():
    rgb, labels, _ = _scene()
    session = NativeResolutionSession(constant=0.55)
    alpha = _run(_backend(session), rgb, labels)
    unknown = labels == TRIMAP_UNKNOWN
    assert np.allclose(alpha[unknown], 0.55, atol=1e-5)
    assert np.all(alpha[labels == TRIMAP_FOREGROUND] == 1.0)
    assert np.all(alpha[labels == TRIMAP_BACKGROUND] == 0.0)
    assert session.calls > 1


def test_plan_tiles_covers_every_unknown_pixel_and_skips_empty_tiles():
    unknown = np.zeros((200, 300), dtype=bool)
    unknown[10:15, 10:290] = True  # thin top edge
    unknown[180:185, 10:290] = True  # thin bottom edge
    tiles = plan_tiles(unknown, (64, 64))
    covered = np.zeros_like(unknown)
    for y0, x0, y1, x1 in tiles:
        assert (y1 - y0, x1 - x0) == (64, 64)
        assert unknown[y0:y1, x0:x1].any()
        covered[y0:y1, x0:x1] = True
    assert covered[unknown].all()
    # The empty middle rows need no tiles.
    assert all(not (y0 >= 70 and y1 <= 150) for y0, _, y1, _ in tiles)
    assert plan_tiles(np.zeros((10, 10), dtype=bool), (4, 4)) == []


def test_tile_budget_lowers_processing_scale_but_not_below_global():
    rgb, labels, _ = _scene()
    backend = _backend(NativeResolutionSession(), max_tiles=2)
    _run(backend, rgb, labels)
    tiling = backend.last_run_metadata["tiling"]
    assert tiling["tile_count"] <= 2 or tiling["processing_scale"] == tiling["global_scale"]
    assert tiling["global_scale"] <= tiling["processing_scale"] < 1.0
    assert backend.last_run_metadata["resized_for_inference"] is True


def test_small_frames_stay_on_global_path_with_original_algorithm_name():
    rgb, labels, _ = _scene(height=24, width=30)
    backend = _backend(NativeResolutionSession())
    _run(backend, rgb, labels)
    assert backend.algorithm_name == ALGORITHM_NAME
    assert backend.last_run_metadata["tiling"]["mode"] == "global"


def test_tile_mode_is_decided_by_geometry_even_without_unknown_pixels():
    rgb, labels, _ = _scene()
    labels[labels == TRIMAP_UNKNOWN] = TRIMAP_BACKGROUND
    session = NativeResolutionSession()
    backend = _backend(session)
    alpha = _run(backend, rgb, labels)
    assert session.calls == 0
    assert backend.algorithm_name == TILED_ALGORITHM_NAME
    assert set(np.unique(alpha)) <= {0.0, 1.0}


def test_cancellation_between_tiles():
    rgb, labels, _ = _scene()
    session = NativeResolutionSession()
    backend = _backend(session)
    with pytest.raises(MattingCancelled):
        _run(backend, rgb, labels, cancel=lambda: session.calls >= 1)
    assert session.calls == 1


def test_tile_mode_resolution_from_argument_and_environment():
    assert resolve_tile_mode(None, {}) == "auto"
    assert resolve_tile_mode(None, {"NOVA_MATTING_TILE_MODE": "GLOBAL"}) == "global"
    assert resolve_tile_mode("tiled", {"NOVA_MATTING_TILE_MODE": "global"}) == "tiled"
    with pytest.raises(MattingBackendError, match="tile mode"):
        resolve_tile_mode("fast", {})
