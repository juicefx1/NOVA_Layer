"""Platform-aware PyTorch device selection for SAM 2 (CUDA, Apple MPS, CPU).

``NOVA_TORCH_DEVICE`` = ``auto`` (default) | ``cuda`` | ``mps`` | ``cpu``.
``auto`` prefers an NVIDIA GPU, then Apple MPS. CPU is used only when requested
explicitly, because interactive SAM 2 on CPU is too slow to be the silent default.

On CUDA, inference runs under bfloat16 autocast when the GPU supports it (Ampere or
newer, e.g. RTX 30xx/40xx), as recommended by the SAM 2 authors, and TF32 matmuls are
enabled. ``NOVA_SAM2_CUDA_BF16=0`` keeps full float32.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

DEVICE_ENV = "NOVA_TORCH_DEVICE"
BF16_ENV = "NOVA_SAM2_CUDA_BF16"
OFFLOAD_ENV = "NOVA_SAM2_OFFLOAD"
# GPUs with at least this much memory keep SAM 2 video frames/state on the device.
KEEP_ON_GPU_MIN_GB = 16.0
DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


class TorchDeviceError(RuntimeError):
    """Raised when an explicitly requested device is not available."""


@dataclass(frozen=True, slots=True)
class TorchDevice:
    name: str  # "cuda" | "mps" | "cpu"
    label: str  # human readable, e.g. "NVIDIA GeForce RTX 3090 Ti (24 GB)"
    total_memory_gb: float | None = None
    bf16: bool = False


def _mps_available(torch: Any) -> bool:
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    try:
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def _cuda_available(torch: Any) -> bool:
    cuda = getattr(torch, "cuda", None)
    try:
        return bool(cuda is not None and cuda.is_available())
    except Exception:
        return False


def _cuda_device(torch: Any) -> TorchDevice:
    name = "NVIDIA GPU"
    memory_gb: float | None = None
    bf16 = False
    with contextlib.suppress(Exception):
        properties = torch.cuda.get_device_properties(0)
        name = str(properties.name)
        memory_gb = round(float(properties.total_memory) / 1024**3, 1)
    with contextlib.suppress(Exception):
        bf16 = bool(torch.cuda.is_bf16_supported())
    label = f"{name} ({memory_gb:.0f} GB)" if memory_gb else name
    return TorchDevice("cuda", label, memory_gb, bf16)


def requested_device(value: str | None = None) -> str:
    choice = (value if value is not None else os.environ.get(DEVICE_ENV, "auto")).strip().lower()
    if choice not in DEVICE_CHOICES:
        raise TorchDeviceError(
            f"{DEVICE_ENV} must be one of {', '.join(DEVICE_CHOICES)}; got {choice!r}."
        )
    return choice


def resolve_torch_device(torch: Any, requested: str | None = None) -> TorchDevice | None:
    """Return the device to run SAM 2 on, or ``None`` when ``auto`` finds no accelerator."""
    choice = requested_device(requested)
    if choice in {"auto", "cuda"} and _cuda_available(torch):
        return _cuda_device(torch)
    if choice == "cuda":
        raise TorchDeviceError("CUDA was requested but no NVIDIA GPU is available to PyTorch.")
    if choice in {"auto", "mps"} and _mps_available(torch):
        return TorchDevice("mps", "Apple MPS")
    if choice == "mps":
        raise TorchDeviceError("MPS was requested but Apple MPS is not available.")
    if choice == "cpu":
        return TorchDevice("cpu", "CPU")
    return None


def bf16_enabled(device: str) -> bool:
    if not device.startswith("cuda") or os.environ.get(BF16_ENV, "1").strip() == "0":
        return False
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception:
        return False


@contextlib.contextmanager
def inference_context(device: str) -> Iterator[None]:
    """bfloat16 autocast + TF32 on capable CUDA GPUs; a no-op elsewhere."""
    if not bf16_enabled(device):
        yield
        return
    import torch

    with contextlib.suppress(Exception):
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yield


def offload_to_cpu(device: str, total_memory_gb: float | None = None) -> bool:
    """Whether SAM 2 video frames/state should live in system memory."""
    setting = os.environ.get(OFFLOAD_ENV, "auto").strip().lower()
    if setting in {"1", "true", "yes", "on"}:
        return True
    if setting in {"0", "false", "no", "off"}:
        return False
    if not device.startswith("cuda"):
        return True
    if total_memory_gb is None:
        try:
            import torch

            total_memory_gb = float(torch.cuda.get_device_properties(0).total_memory) / 1024**3
        except Exception:
            return True
    return total_memory_gb < KEEP_ON_GPU_MIN_GB
