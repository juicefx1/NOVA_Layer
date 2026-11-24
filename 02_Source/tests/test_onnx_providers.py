"""ONNX Runtime execution-provider selection for matting models."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nova_layer.object_workflow.adapters import neural_matting
from nova_layer.object_workflow.adapters.neural_matting import (
    COREML_PROVIDER_OPTIONS,
    MattingBackendError,
    create_onnx_session,
    select_onnx_providers,
)

CPU, CUDA, COREML = "CPUExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider"


def test_auto_keeps_existing_default():
    assert select_onnx_providers([CPU], environ={}) == [CPU]
    assert select_onnx_providers([CUDA, CPU], environ={}) == [CUDA, CPU]
    # CoreML is opt-in even when the build offers it.
    assert select_onnx_providers([COREML, CPU], environ={}) == [CPU]


def test_explicit_choices_and_environment():
    assert select_onnx_providers([COREML, CPU], "coreml") == [
        (COREML, COREML_PROVIDER_OPTIONS), CPU,
    ]
    assert COREML_PROVIDER_OPTIONS["AllowLowPrecisionAccumulationOnGPU"] == "0"
    env = {"NOVA_ONNX_PROVIDER": "CoreML"}
    assert select_onnx_providers([COREML, CPU], environ=env)[0][0] == COREML
    assert select_onnx_providers([CUDA, CPU], "cpu") == [CPU]
    with pytest.raises(MattingBackendError, match="not available"):
        select_onnx_providers([CPU], "coreml")
    with pytest.raises(MattingBackendError, match="must be one of"):
        select_onnx_providers([CPU], "metal")


class _FakeOrt:
    def __init__(self, available, reject_options=False):
        self.available, self.reject_options, self.calls = available, reject_options, []

    def get_available_providers(self):
        return self.available

    def InferenceSession(self, path, providers):  # noqa: N802 - onnxruntime API name
        self.calls.append(providers)
        if self.reject_options and isinstance(providers[0], tuple):
            raise RuntimeError("unknown provider option")
        return SimpleNamespace(path=path, providers=providers)


def _patch_ort(monkeypatch, fake):
    monkeypatch.setattr(neural_matting, "onnx_runtime_available", lambda: True)
    monkeypatch.setattr(neural_matting.importlib, "import_module", lambda _name: fake)


def test_session_uses_selected_providers(monkeypatch, tmp_path):
    fake = _FakeOrt([COREML, CPU])
    _patch_ort(monkeypatch, fake)
    monkeypatch.setenv("NOVA_ONNX_PROVIDER", "coreml")
    session = create_onnx_session(tmp_path / "m.onnx")
    assert session.providers[0] == (COREML, COREML_PROVIDER_OPTIONS)


def test_coreml_options_rejected_by_older_runtime_retry_plain(monkeypatch, tmp_path):
    fake = _FakeOrt([COREML, CPU], reject_options=True)
    _patch_ort(monkeypatch, fake)
    monkeypatch.setenv("NOVA_ONNX_PROVIDER", "coreml")
    session = create_onnx_session(tmp_path / "m.onnx")
    assert session.providers == [COREML, CPU]
    assert len(fake.calls) == 2
