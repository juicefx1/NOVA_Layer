from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from nova_layer.render_parity import compare_directories, compare_frame, main


def _render(directory: Path, alphas: list[np.ndarray], provenance: dict | None = None) -> Path:
    directory.mkdir(parents=True)
    for index, alpha in enumerate(alphas):
        rgba = np.zeros((*alpha.shape, 4), np.uint8)
        rgba[..., :3] = (180, 90, 40)
        rgba[..., 3] = np.round(alpha * 255).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(directory / f"frame_{index:06d}.png")
    if provenance is not None:
        (directory / "color_policy.json").write_text(json.dumps(provenance))
    return directory


def _ramp() -> np.ndarray:
    alpha = np.zeros((20, 30), np.float32)
    alpha[:, 10:20] = np.linspace(0, 1, 10, dtype=np.float32)
    alpha[:, 20:] = 1.0
    return alpha


def _provenance(device: str, model: str = "abc") -> dict:
    return {"alpha_extraction_mode": "birefnet_onnx", "alpha_extraction": {
        "algorithm": "birefnet_crop_matting_v3", "provider_version": "1.6.0",
        "model_fingerprint": model, "execution_provider": device,
    }}


def test_identical_renders_on_different_devices_pass(tmp_path: Path) -> None:
    a = _render(tmp_path / "mac", [_ramp()] * 3, _provenance("CoreMLExecutionProvider"))
    b = _render(tmp_path / "pc", [_ramp()] * 3, _provenance("CUDAExecutionProvider"))
    frames, summary = compare_directories(a, b)
    assert summary.passed and summary.frames == 3
    assert summary.config_differences == {}
    assert summary.device_a["execution_provider"] != summary.device_b["execution_provider"]
    assert all(item.max_difference == 0 for item in frames)


def test_small_numeric_noise_passes_but_real_change_fails(tmp_path: Path) -> None:
    noisy = np.clip(_ramp() + 0.004, 0, 1)
    shifted = np.roll(_ramp(), 3, axis=1)
    base = _render(tmp_path / "a", [_ramp()] * 2)
    assert compare_directories(base, _render(tmp_path / "b", [noisy] * 2))[1].passed
    summary = compare_directories(base, _render(tmp_path / "c", [shifted] * 2))[1]
    assert not summary.passed and summary.max_strong_share > 0.1


def test_config_differences_and_missing_frames_are_reported(tmp_path: Path) -> None:
    a = _render(tmp_path / "a", [_ramp()] * 3, _provenance("cpu", model="lite"))
    b = _render(tmp_path / "b", [_ramp()] * 2, _provenance("cpu", model="hr"))
    _, summary = compare_directories(a, b)
    assert summary.config_differences == {"model_fingerprint": ["lite", "hr"]}
    assert summary.missing_in_b == [2] and not summary.passed


def test_rgb_difference_counts_only_visible_pixels() -> None:
    alpha = _ramp()
    rgb_a = np.zeros((20, 30, 3), np.float32)
    rgb_b = rgb_a.copy()
    rgb_b[:, :10] = 1.0  # transparent area: ignored
    assert compare_frame(0, alpha, alpha, rgb_a, rgb_b).rgb_mean == 0.0


def test_cli_exit_codes(tmp_path: Path) -> None:
    a = _render(tmp_path / "a", [_ramp()])
    b = _render(tmp_path / "b", [np.roll(_ramp(), 4, axis=1)])
    report = tmp_path / "report.json"
    assert main(["--a", str(a), "--b", str(a)]) == 0
    assert main(["--a", str(a), "--b", str(b), "--output", str(report)]) == 1
    assert json.loads(report.read_text())["summary"]["passed"] is False
    assert main(["--a", str(a), "--b", str(tmp_path / "missing")]) == 2
