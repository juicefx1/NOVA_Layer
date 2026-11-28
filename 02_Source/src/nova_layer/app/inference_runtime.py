"""Per-computer choice of where BiRefNet matting inference runs (not part of any project).

``onnx`` (default): ONNX Runtime in this process (CPU on the Mac).
``comfyui_fast``: a running ComfyUI server with the "parity" profile, measured 2026-11-28/29
to reproduce the ONNX default (hair edge MAE 0.0407/0.0957 vs 0.0406/0.0953; green-screen
flicker 0.0167/0.0134 vs 0.0166/0.0133) about 4x faster on an M1 Pro (MPS).

The choice is stored in ``~/.nova_layer/settings.json`` and applied to this process's
environment at startup. Environment variables set before NOVA starts always win, so scripts
and CI stay explicit. Renders record the runtime they actually used in their diagnostics.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MattingRuntimeChoice = Literal["onnx", "comfyui_fast"]
MATTING_RUNTIME_CHOICES: tuple[MattingRuntimeChoice, ...] = ("onnx", "comfyui_fast")
SETTINGS_KEY = "matting_runtime"
RUNTIME_ENV = "NOVA_BIREFNET_RUNTIME"

# Environment for the ComfyUI "parity" profile. The model is left to the backend's choice,
# which prefers files named *hr*matting*normfold* (tools/convert_birefnet_for_comfyui.py).
COMFYUI_FAST_ENV: Mapping[str, str] = {
    RUNTIME_ENV: "comfyui",
    "NOVA_COMFYUI_BIREFNET_SIZE": "1280",
    "NOVA_COMFYUI_MASK_BITS": "16",
    "NOVA_COMFYUI_BIREFNET_RESAMPLE": "nova",
}

LABELS: Mapping[MattingRuntimeChoice, str] = {
    "onnx": "This computer (ONNX)",
    "comfyui_fast": "ComfyUI fast (same result, needs ComfyUI running)",
}


def settings_path() -> Path:
    return Path.home() / ".nova_layer" / "settings.json"


def _read_settings(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def saved_matting_runtime(path: Path | None = None) -> MattingRuntimeChoice:
    value = _read_settings(path or settings_path()).get(SETTINGS_KEY)
    return "comfyui_fast" if value == "comfyui_fast" else "onnx"


def save_matting_runtime(choice: MattingRuntimeChoice, path: Path | None = None) -> None:
    if choice not in MATTING_RUNTIME_CHOICES:
        raise ValueError(f"unknown matting runtime {choice!r}")
    target = path or settings_path()
    data = _read_settings(target)
    data[SETTINGS_KEY] = choice
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)


CurrentRuntime = Literal["onnx", "comfyui_fast", "comfyui_custom"]


@dataclass(frozen=True)
class RuntimeState:
    current: CurrentRuntime
    from_environment: bool  # True: set outside NOVA, so the saved setting was not applied


def current_matting_runtime(environ: Mapping[str, str] | None = None) -> CurrentRuntime:
    """What this process will use: onnx, the fast profile, or a hand-set ComfyUI config."""
    env = environ if environ is not None else os.environ
    if env.get(RUNTIME_ENV, "").strip().lower() != "comfyui":
        return "onnx"
    if all(env.get(key) == value for key, value in COMFYUI_FAST_ENV.items()):
        return "comfyui_fast"
    return "comfyui_custom"


def apply_matting_runtime(
    choice: MattingRuntimeChoice, environ: MutableMapping[str, str] | None = None
) -> None:
    """Set this process's environment for ``choice`` (used by the settings dialog)."""
    env = environ if environ is not None else os.environ
    if choice == "comfyui_fast":
        env.update(COMFYUI_FAST_ENV)
        return
    if choice != "onnx":
        raise ValueError(f"unknown matting runtime {choice!r}")
    for key in COMFYUI_FAST_ENV:
        env.pop(key, None)


def apply_saved_matting_runtime(
    environ: MutableMapping[str, str] | None = None, path: Path | None = None
) -> RuntimeState:
    """At startup: apply the saved choice unless the runtime was set in the environment."""
    env = environ if environ is not None else os.environ
    if env.get(RUNTIME_ENV, "").strip():
        return RuntimeState(current_matting_runtime(env), from_environment=True)
    saved = saved_matting_runtime(path)
    apply_matting_runtime(saved, env)
    return RuntimeState(saved, from_environment=False)
