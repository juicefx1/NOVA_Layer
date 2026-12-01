from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "harvest_truth.py"
_spec = importlib.util.spec_from_file_location("harvest_truth", _TOOL)
assert _spec and _spec.loader
ht = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ht)

H, W = 120, 200


def scene(frame: int) -> tuple[np.ndarray, np.ndarray]:
    """A textured background panning left and a textured oval subject moving right."""
    rng = np.random.default_rng(1)
    bg = rng.integers(40, 200, (H, W + 400, 3), dtype=np.uint8)
    skin = rng.integers(60, 250, (H, W + 400, 3), dtype=np.uint8)
    rgb = bg[:, frame * 2:frame * 2 + W].copy()
    y, x = np.mgrid[:H, :W]
    cx = 60 + frame
    alpha = (((x - cx) / 28.0) ** 2 + ((y - 62) / 50.0) ** 2 <= 1).astype(np.float32)
    texture = skin[:, 200 - cx:200 - cx + W]  # the subject's texture moves with it
    rgb[alpha > 0.5] = texture[alpha > 0.5]
    return rgb, alpha


def test_straight_cut_is_found_and_burnin_edges_are_ignored():
    _, alpha = scene(5)
    assert not ht.straight_cut(alpha, run=50)
    cut = alpha.copy()
    cut[:, :62] = 0  # the matte stops at a vertical line inside the picture
    assert ht.straight_cut(cut, run=50)


def test_harvest_finds_a_retimed_cutout_and_keeps_exact_frames(tmp_path):
    plates, mattes = tmp_path / "plates", tmp_path / "mattes"
    plates.mkdir()
    mattes.mkdir()
    for f in range(41):
        rgb, _ = scene(f)
        Image.fromarray(rgb).save(plates / f"plate_{f:04d}.png")
    for k in range(16):  # cutout k == plate 2.5 k; odd k fall between plate frames
        p = 5 * k // 2
        rgb, alpha = scene(p)
        if k % 2:
            rgb2, _ = scene(p + 1)
            rgb = ((rgb.astype(np.float32) + rgb2) / 2).astype(np.uint8)
        rgba = np.dstack([rgb, np.round(alpha * 255).astype(np.uint8)])
        Image.fromarray(rgba).save(mattes / f"cut_{k:03d}.png")
    out = tmp_path / "bench"
    assert ht.main(["--plate", str(plates), "--matte", str(mattes), "--out", str(out),
                    "--samples", "6"]) == 0
    info = json.loads((out / "benchmark.json").read_text())
    assert info["timeline"]["plate_from_matte"] == "2.5 * k + 0"
    kept = sorted(int(p.stem[-6:]) for p in (out / "keyer").glob("*.png"))
    assert kept == [5 * k // 2 for k in range(0, 16, 2)]
    assert len(list((out / "frames").glob("*.png"))) == 41 and not info["identity_only"]


def test_alpha_only_matte_with_a_frame_offset(tmp_path):
    plates, mattes = tmp_path / "plates", tmp_path / "mattes"
    plates.mkdir()
    mattes.mkdir()
    for f in range(30):
        rgb, _ = scene(f)
        Image.fromarray(rgb).save(plates / f"plate_{f:04d}.png")
    for k in range(20):  # a grey matte movie that starts at plate frame 7
        _, alpha = scene(k + 7)
        Image.fromarray(np.round(alpha * 255).astype(np.uint8)).save(mattes / f"m_{k:03d}.png")
    out = tmp_path / "bench"
    assert ht.main(["--plate", str(plates), "--matte", str(mattes), "--out", str(out),
                    "--samples", "5"]) == 0
    info = json.loads((out / "benchmark.json").read_text())
    assert info["timeline"]["plate_from_matte"] == "1 * k + 7"
    assert info["frames_kept"] >= 15


def test_refuses_to_mix_with_an_earlier_truth(tmp_path):
    import pytest

    out = tmp_path / "bench"
    (out / "keyer").mkdir(parents=True)
    (out / "keyer" / "frame_000099.png").write_bytes(b"old")
    with pytest.raises(SystemExit):
        ht.main(["--plate", str(tmp_path), "--matte", str(tmp_path), "--out", str(out)])
