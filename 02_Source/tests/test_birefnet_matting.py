"""BiRefNet crop matting backend (trimap-constrained, fixed-size ONNX)."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from nova_layer.app.alpha_extraction import ALPHA_EXTRACTION_MODES, matting_availability
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.object_workflow.adapters.birefnet_matting import (
    ALGORITHM_NAME,
    BiRefNetMattingBackend,
    crop_box,
    probe_birefnet_availability,
    resolve_birefnet_model,
)
from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LocalMattingExtractionEngine,
)
from nova_layer.object_workflow.adapters.neural_matting import MattingBackendError
from nova_layer.object_workflow.adapters.trimap import (
    TRIMAP_BACKGROUND,
    TRIMAP_FOREGROUND,
    TRIMAP_UNKNOWN,
)
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.ports.precision_extraction import PrecisionExtractionRequest

SIZE = 64


class RedChannelSession:
    """Fixed 64x64 model whose alpha is the de-normalised red channel."""

    def __init__(self, size: int = SIZE, logits: bool = False) -> None:
        self.size, self.logits, self.feeds = size, logits, []

    def get_inputs(self):
        return [SimpleNamespace(shape=[1, 3, self.size, self.size], name="image")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _names, feed):
        tensor = feed["image"]
        self.feeds.append(tensor)
        red = tensor[0, 0] * 0.229 + 0.485
        alpha = (red * 12.0 - 6.0) if self.logits else red
        return [alpha[None, None].astype(np.float32)]


class LabelTrimap:
    def __init__(self, labels):
        self.labels = labels

    def as_array(self):
        return self.labels


def _scene(height: int = 120, width: int = 160):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[30:90, 50:110, 0] = 255
    labels = np.full((height, width), TRIMAP_BACKGROUND, dtype=np.uint8)
    labels[26:94, 46:114] = TRIMAP_UNKNOWN
    labels[34:86, 54:106] = TRIMAP_FOREGROUND
    return rgb, labels


def _backend(session):
    backend = BiRefNetMattingBackend(model_path="m.onnx", session_factory=lambda _p: session)
    backend._session, backend._fingerprint = session, "fp"
    return backend


def test_crop_box_adds_context_and_clamps():
    _, labels = _scene()
    assert crop_box(labels) == (0, 14, 120, 146)  # 32 px minimum context, clamped
    assert crop_box(np.zeros((5, 5), dtype=np.uint8)) is None


def test_backend_infers_on_crop_and_places_alpha():
    rgb, labels = _scene()
    session = RedChannelSession()
    backend = _backend(session)
    alpha = backend.estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
    )
    assert session.feeds[0].shape == (1, 3, SIZE, SIZE)
    assert alpha.shape == labels.shape and alpha.dtype == np.float32
    assert alpha[60, 80] > 0.95 and alpha[60, 20] == 0.0  # outside crop stays zero
    meta = backend.last_run_metadata
    assert meta["crop"] == [14, 0, 132, 120]
    assert meta["inference_resolution"] == [SIZE, SIZE]
    assert meta["execution_provider"] == "CPUExecutionProvider"


def test_backend_accepts_logit_outputs_and_empty_trimap():
    rgb, labels = _scene()
    alpha = _backend(RedChannelSession(logits=True)).estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
    )
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0 and alpha[60, 80] > 0.95
    empty = np.full_like(labels, TRIMAP_BACKGROUND)
    session = RedChannelSession()
    backend = _backend(session)
    assert not backend.estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(empty), should_cancel=lambda: False
    ).any()
    assert session.feeds == [] and backend.last_run_metadata["crop"] is None


def test_dynamic_or_non_rgb_models_are_rejected():
    class Dynamic(RedChannelSession):
        def get_inputs(self):
            return [SimpleNamespace(shape=[1, 3, None, None], name="image")]

    rgb, labels = _scene()
    with pytest.raises(MattingBackendError, match="fixed"):
        _backend(Dynamic()).estimate_alpha(
            source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
        )


def test_model_resolution_and_probe(tmp_path):
    model = tmp_path / "birefnet.onnx"
    model.write_bytes(b"x" * 64)
    env = {"NOVA_BIREFNET_ONNX_MODEL": str(model)}
    assert resolve_birefnet_model(environ=env) == model.resolve()
    missing = {"NOVA_BIREFNET_ONNX_MODEL": str(tmp_path / "no")}
    assert resolve_birefnet_model(environ=missing) is None
    status, message = probe_birefnet_availability(environ={"NOVA_BIREFNET_ONNX_MODEL": "/nope"})
    assert status == "unavailable" and "prepare_birefnet_onnx" in message
    assert probe_birefnet_availability(environ=env)[0] == "available"
    with pytest.raises(MattingBackendError, match="MODEL_MISSING|no BiRefNet"):
        BiRefNetMattingBackend(environ={"NOVA_BIREFNET_ONNX_MODEL": "/nope"}).ensure_session()


def test_engine_runs_birefnet_mode_and_keeps_known_regions(monkeypatch, tmp_path):
    model = tmp_path / "birefnet.onnx"
    model.write_bytes(b"x" * 64)
    monkeypatch.setenv("NOVA_BIREFNET_ONNX_MODEL", str(model))
    rgb, labels = _scene()
    height, width = labels.shape
    binary = BinaryMask.from_pixels(
        width, height, (np.where(labels == TRIMAP_FOREGROUND, 255, 0)).astype(np.uint8).tobytes()
    )
    engine = LocalMattingExtractionEngine(
        matting_backend="birefnet_onnx",
        matting_unknown_radius=6,
        neural_session_factory=lambda _p: RedChannelSession(),
    )
    result = engine.extract(PrecisionExtractionRequest(
        request_id=str(uuid4()), source_width=width, source_height=height,
        source_rgb=rgb.tobytes(), mask=binary,
    ))
    assert result.diagnostics["algorithm"] == ALGORITHM_NAME
    assert result.diagnostics["backend_id"] == "birefnet_onnx"
    rgba = np.frombuffer(result.image.data, dtype=np.uint8).reshape(height, width, 4)
    assert rgba[60, 80, 3] == 255 and rgba[5, 5, 3] == 0


def test_recipe_and_mode_registry_include_birefnet(monkeypatch):
    assert "birefnet_onnx" in ALPHA_EXTRACTION_MODES
    assert AlphaExtractionRecipe(mode="birefnet_onnx").mode == "birefnet_onnx"
    monkeypatch.setenv("NOVA_BIREFNET_ONNX_MODEL", "/does/not/exist.onnx")
    available, message = matting_availability("birefnet_onnx")
    assert not available and "MODEL_MISSING" in message
