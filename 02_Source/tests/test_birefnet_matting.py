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
    apply_inner_falloff,
    apply_outer_falloff,
    crop_box,
    inner_falloff_pixels,
    outside_distance,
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
    def __init__(self, labels, unknown_radius: int = 4):
        self.labels = labels
        self.unknown_radius = unknown_radius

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


def test_crop_margin_covers_outer_falloff():
    _, labels = _scene()
    assert crop_box(labels, min_margin=40) == (0, 6, 120, 154)


def test_outside_distance_is_close_to_round():
    region = np.zeros((101, 101), dtype=bool)
    region[50, 50] = True
    distance = outside_distance(region, 40)
    assert distance[50, 50] == 0
    assert distance[50, 80] == pytest.approx(30, abs=1)  # axis
    diagonal = distance[50 + 21, 50 + 21]  # true distance 29.7
    assert 27 <= diagonal <= 33  # square kernels would give 21, cross kernels 42
    assert distance[0, 0] == 40  # capped


def test_outer_falloff_fades_instead_of_cutting():
    labels = np.full((20, 60), TRIMAP_BACKGROUND, dtype=np.uint8)
    labels[:, :20] = TRIMAP_UNKNOWN
    alpha = np.full(labels.shape, 0.8, dtype=np.float32)
    faded = apply_outer_falloff(alpha, labels, falloff=10)
    row = faded[10]
    assert np.allclose(row[:20], 0.8)  # band untouched
    assert 0.0 < row[22] < row[21] < 0.8  # gradual fade just outside the band
    assert np.all(row[30:] == 0.0)  # fully faded beyond the falloff
    hard = apply_outer_falloff(alpha, labels, falloff=0)
    assert np.all(hard[:, 20:] == 0.0)


def test_engine_reports_outer_falloff_for_birefnet(monkeypatch, tmp_path):
    model = tmp_path / "birefnet.onnx"
    model.write_bytes(b"x" * 64)
    monkeypatch.setenv("NOVA_BIREFNET_ONNX_MODEL", str(model))
    rgb, labels = _scene()
    rgb[:, :, 0] = 200  # model alpha ~0.78 everywhere, including far background
    height, width = labels.shape
    binary = BinaryMask.from_pixels(
        width, height, (np.where(labels == TRIMAP_FOREGROUND, 255, 0)).astype(np.uint8).tobytes()
    )
    engine = LocalMattingExtractionEngine(
        matting_backend="birefnet_onnx", matting_unknown_radius=6,
        neural_session_factory=lambda _p: RedChannelSession(),
    )
    result = engine.extract(PrecisionExtractionRequest(
        request_id=str(uuid4()), source_width=width, source_height=height,
        source_rgb=rgb.tobytes(), mask=binary,
    ))
    assert result.diagnostics["outer_falloff_pixels"] == 6
    assert result.diagnostics["inner_falloff_pixels"] == 1
    rgba = np.frombuffer(result.image.data, dtype=np.uint8).reshape(height, width, 4)
    row = rgba[60, :, 3].astype(int)
    edge = 54 - 6  # band starts 6 px outside the definite foreground
    assert row[edge] > row[edge - 2] > row[edge - 5] > 0 == row[edge - 6]  # gradual fade
    assert row[5] == 0  # far background stays transparent


def test_inner_falloff_eases_into_definite_foreground():
    labels = np.full((20, 60), TRIMAP_FOREGROUND, dtype=np.uint8)
    labels[:, :20] = TRIMAP_UNKNOWN
    alpha = np.full(labels.shape, 0.8, dtype=np.float32)
    eased = apply_inner_falloff(alpha, labels, falloff=8)
    row = eased[10]
    assert np.allclose(row[:20], 0.8)  # band untouched
    assert 0.8 < row[20] < row[21] < row[23] < 1.0  # continuous, no step at the band edge
    assert np.all(row[28:] == 1.0)  # solid from the falloff depth on
    assert np.all(apply_inner_falloff(alpha, labels, falloff=0)[:, 20:] == 1.0)


def test_inner_falloff_never_lowers_alpha():
    labels = np.full((10, 30), TRIMAP_FOREGROUND, dtype=np.uint8)
    labels[:, :10] = TRIMAP_UNKNOWN
    alpha = np.ones(labels.shape, dtype=np.float32)
    alpha[:, 12] = 0.2  # model hole right inside the definite foreground
    eased = apply_inner_falloff(alpha, labels, falloff=8)
    assert np.all(eased >= alpha)
    assert np.all(eased[:, 13:] == 1.0)


def test_inner_falloff_scales_with_band():
    assert [inner_falloff_pixels(r) for r in (0, 3, 8, 48)] == [0, 1, 2, 12]


def test_installed_hr_model_is_preferred_over_lite(monkeypatch, tmp_path):
    folder = tmp_path / ".nova_layer" / "models" / "matting"
    folder.mkdir(parents=True)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    lite = folder / "birefnet_lite_matting_1024.onnx"
    lite.write_bytes(b"x" * 64)
    assert resolve_birefnet_model(environ={}) == lite.resolve()
    hr = folder / "birefnet_hr_matting_1024.onnx"
    hr.write_bytes(b"x" * 64)
    assert resolve_birefnet_model(environ={}) == hr.resolve()
    assert resolve_birefnet_model(environ={"NOVA_BIREFNET_ONNX_MODEL": str(lite)}) == lite.resolve()


def test_engine_keeps_letterbox_bars_transparent(monkeypatch, tmp_path):
    model = tmp_path / "birefnet.onnx"
    model.write_bytes(b"x" * 64)
    monkeypatch.setenv("NOVA_BIREFNET_ONNX_MODEL", str(model))
    rgb, labels = _scene()
    rgb[:, :, 0] = 200  # model alpha ~0.78 everywhere
    rgb[-10:] = 0  # black letterbox bar along the bottom edge
    height, width = labels.shape
    foreground = labels == TRIMAP_FOREGROUND
    foreground[-10:] = False
    binary = BinaryMask.from_pixels(
        width, height, (np.where(foreground, 255, 0)).astype(np.uint8).tobytes()
    )
    engine = LocalMattingExtractionEngine(
        matting_backend="birefnet_onnx", matting_unknown_radius=6,
        neural_session_factory=lambda _p: RedChannelSession(),
    )
    result = engine.extract(PrecisionExtractionRequest(
        request_id=str(uuid4()), source_width=width, source_height=height,
        source_rgb=rgb.tobytes(), mask=binary,
    ))
    assert result.diagnostics["letterbox_bars"]["bottom"] == 10
    rgba = np.frombuffer(result.image.data, dtype=np.uint8).reshape(height, width, 4)
    assert rgba[-10:, :, 3].max() == 0


def test_application_models_prefer_hr2k_then_hr_then_lite(monkeypatch, tmp_path):
    from nova_layer.object_workflow.adapters import birefnet_matting as module

    folder = tmp_path / ".nova_layer" / "models" / "matting"
    folder.mkdir(parents=True)
    monkeypatch.setattr(module.Path, "home", classmethod(lambda cls: tmp_path))
    names = [module.MODEL_FILENAME, module.HR_MODEL_FILENAME, module.HR2K_MODEL_FILENAME]
    for name in names:
        (folder / name).write_bytes(b"x" * 64)
        assert resolve_birefnet_model(environ={}) == (folder / name).resolve()
