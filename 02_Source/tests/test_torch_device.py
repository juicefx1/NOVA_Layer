from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nova_layer.adapters.capabilities.sam2_video import Sam2VideoPropagationCapability
from nova_layer.adapters.capabilities.torch_device import (
    TorchDeviceError,
    bf16_enabled,
    inference_context,
    offload_to_cpu,
    resolve_torch_device,
)
from nova_layer.app import capability_selection
from nova_layer.app.capability_selection import (
    default_checkpoint,
    sam2_model_label,
    select_interactive_segmentation,
    select_temporal_propagation,
)
from nova_layer.ports.capabilities import VideoFrame


def fake_torch(*, cuda: bool, mps: bool, memory_gb: float = 24.0) -> Any:
    properties = SimpleNamespace(
        name="NVIDIA GeForce RTX 3090 Ti", total_memory=int(memory_gb * 1024**3), major=8
    )
    return SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            get_device_properties=lambda index: properties,
            is_bf16_supported=lambda: True,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NOVA_TORCH_DEVICE", "NOVA_SAM2_OFFLOAD", "NOVA_SAM2_CUDA_BF16",
                 "NOVA_SAM2_CHECKPOINT", "NOVA_SAM2_MODEL_CONFIG"):
        monkeypatch.delenv(name, raising=False)


def test_auto_prefers_cuda_then_mps() -> None:
    device = resolve_torch_device(fake_torch(cuda=True, mps=True))
    assert device is not None and device.name == "cuda"
    assert device.label == "NVIDIA GeForce RTX 3090 Ti (24 GB)"
    assert device.bf16
    mps = resolve_torch_device(fake_torch(cuda=False, mps=True))
    assert mps is not None and mps.name == "mps"
    assert resolve_torch_device(fake_torch(cuda=False, mps=False)) is None


def test_explicit_device_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = resolve_torch_device(fake_torch(cuda=True, mps=True), "cpu")
    assert cpu is not None and cpu.name == "cpu"
    mps = resolve_torch_device(fake_torch(cuda=True, mps=True), "mps")
    assert mps is not None and mps.name == "mps"
    with pytest.raises(TorchDeviceError, match="CUDA"):
        resolve_torch_device(fake_torch(cuda=False, mps=True), "cuda")
    monkeypatch.setenv("NOVA_TORCH_DEVICE", "vulkan")
    with pytest.raises(TorchDeviceError, match="NOVA_TORCH_DEVICE"):
        resolve_torch_device(fake_torch(cuda=True, mps=False))


def test_offload_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert offload_to_cpu("mps") is True
    assert offload_to_cpu("cuda", 24.0) is False
    assert offload_to_cpu("cuda", 8.0) is True
    monkeypatch.setenv("NOVA_SAM2_OFFLOAD", "1")
    assert offload_to_cpu("cuda", 24.0) is True
    monkeypatch.setenv("NOVA_SAM2_OFFLOAD", "0")
    assert offload_to_cpu("mps") is False


def test_non_cuda_inference_context_is_noop() -> None:
    assert bf16_enabled("mps") is False
    with inference_context("mps"):
        pass


def test_cuda_profile_picks_largest_installed_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(capability_selection, "_models_dir", lambda: tmp_path)
    for size in ("tiny", "small", "large"):
        (tmp_path / f"sam2.1_hiera_{size}.pt").touch()
    assert default_checkpoint("cuda").name == "sam2.1_hiera_large.pt"
    assert default_checkpoint("mps").name == "sam2.1_hiera_tiny.pt"
    assert default_checkpoint().name == "sam2.1_hiera_tiny.pt"
    assert sam2_model_label(tmp_path / "sam2.1_hiera_base_plus.pt") == "SAM 2.1 Base Plus"


def test_selection_runs_sam2_on_nvidia(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(capability_selection, "_models_dir", lambda: tmp_path)
    for size in ("tiny", "large"):
        (tmp_path / f"sam2.1_hiera_{size}.pt").touch()
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    torch_stub = fake_torch(cuda=True, mps=False)
    monkeypatch.setattr(
        capability_selection.importlib, "import_module",
        lambda name: torch_stub if name == "torch" else None,
    )
    monkeypatch.setattr(capability_selection.importlib.util, "find_spec", lambda name: object())

    image = select_interactive_segmentation()
    video = select_temporal_propagation()

    assert image.mode == "sam2_cuda"
    assert video.mode == "sam2_video_cuda"
    assert image.capability.device == "cuda"  # type: ignore[attr-defined]
    config = image.capability.model_config  # type: ignore[attr-defined]
    assert config == "configs/sam2.1/sam2.1_hiera_l.yaml"
    assert "RTX 3090 Ti" in image.message and "SAM 2.1 Large" in image.message


def test_explicit_cuda_without_gpu_reports_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(capability_selection, "_models_dir", lambda: tmp_path)
    (tmp_path / "sam2.1_hiera_tiny.pt").touch()
    monkeypatch.setenv("NOVA_TORCH_DEVICE", "cuda")
    torch_stub = fake_torch(cuda=False, mps=True)
    monkeypatch.setattr(
        capability_selection.importlib, "import_module",
        lambda name: torch_stub if name == "torch" else None,
    )
    monkeypatch.setattr(capability_selection.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    assert "CUDA was requested" in select_interactive_segmentation().message
    monkeypatch.setenv("NOVA_AI_MODE", "sam2")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        select_temporal_propagation()


class _BFloat16Like:
    """Mimics a bfloat16 tensor: NumPy conversion only works after .float()."""

    def __init__(self, data: np.ndarray, converted: bool = False) -> None:
        self.data = data
        self.converted = converted

    def float(self) -> _BFloat16Like:
        return _BFloat16Like(self.data, True)

    def cpu(self) -> _BFloat16Like:
        return self

    def numpy(self) -> np.ndarray:
        if not self.converted:
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self.data


class _Predictor:
    def init_state(self, path: str, **kwargs: object) -> object:
        self.kwargs = kwargs
        return object()

    def add_new_mask(self, state: object, index: int, obj: int, mask: np.ndarray) -> None:
        self.mask = mask

    def propagate_in_video(self, state: object, **kwargs: object):  # type: ignore[no-untyped-def]
        logits = np.where(self.mask, 4.0, -4.0).astype(np.float32)[None, None]
        for index in range(3):
            yield index, [1], _BFloat16Like(logits)


def test_video_adapter_converts_bfloat16_logits_and_honours_offload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NOVA_SAM2_OFFLOAD", "0")
    predictor = _Predictor()
    adapter = Sam2VideoPropagationCapability(
        tmp_path / "sam2.1_hiera_tiny.pt",
        device="mps",
        predictor=predictor,  # type: ignore[arg-type]
        tracking_selection="sam2",
    )
    mask = np.zeros((8, 8), np.uint8)
    mask[2:6, 2:6] = 255
    frames = [VideoFrame(frame_number=n, image=np.zeros((8, 8, 3), np.uint8)) for n in range(3)]
    results = adapter.propagate(
        master_frame=0, target_frames=[1, 2], reference_mask="m.png",
        reference_mask_data=mask, frames=frames,
    )
    assert len(results) == 2
    assert predictor.kwargs["offload_video_to_cpu"] is False
    assert adapter.provenance.settings["video_frames_cpu_offload"] is False
