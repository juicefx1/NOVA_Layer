"""Per-computer matting runtime choice (Qt-free)."""

from __future__ import annotations

import json

import pytest

from nova_layer.app.inference_runtime import (
    COMFYUI_FAST_ENV,
    apply_matting_runtime,
    apply_saved_matting_runtime,
    current_matting_runtime,
    save_matting_runtime,
    saved_matting_runtime,
)


def test_default_is_onnx_and_unreadable_settings_fall_back(tmp_path):
    path = tmp_path / "settings.json"
    assert saved_matting_runtime(path) == "onnx"
    path.write_text("{not json", encoding="utf-8")
    assert saved_matting_runtime(path) == "onnx"
    path.write_text(json.dumps({"matting_runtime": "gpu_magic"}), encoding="utf-8")
    assert saved_matting_runtime(path) == "onnx"


def test_save_keeps_other_settings(tmp_path):
    path = tmp_path / "nested" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"other": 1}), encoding="utf-8")
    save_matting_runtime("comfyui_fast", path)
    assert json.loads(path.read_text()) == {"matting_runtime": "comfyui_fast", "other": 1}
    assert saved_matting_runtime(path) == "comfyui_fast"
    with pytest.raises(ValueError):
        save_matting_runtime("nope", path)  # type: ignore[arg-type]


def test_apply_sets_and_clears_the_parity_profile():
    env = {"OTHER": "x"}
    apply_matting_runtime("comfyui_fast", env)
    assert env == {"OTHER": "x", **COMFYUI_FAST_ENV}
    assert current_matting_runtime(env) == "comfyui_fast"
    apply_matting_runtime("onnx", env)
    assert env == {"OTHER": "x"}
    assert current_matting_runtime(env) == "onnx"


def test_startup_applies_saved_choice_unless_environment_set(tmp_path):
    path = tmp_path / "settings.json"
    save_matting_runtime("comfyui_fast", path)
    env: dict[str, str] = {}
    state = apply_saved_matting_runtime(env, path)
    assert state.current == "comfyui_fast" and not state.from_environment
    assert env["NOVA_COMFYUI_BIREFNET_RESAMPLE"] == "nova"

    explicit = {"NOVA_BIREFNET_RUNTIME": "onnx"}
    state = apply_saved_matting_runtime(explicit, path)
    assert state.current == "onnx" and state.from_environment
    assert explicit == {"NOVA_BIREFNET_RUNTIME": "onnx"}

    custom = {"NOVA_BIREFNET_RUNTIME": "comfyui", "NOVA_COMFYUI_BIREFNET_SIZE": "1024"}
    state = apply_saved_matting_runtime(custom, path)
    assert state.current == "comfyui_custom" and state.from_environment
