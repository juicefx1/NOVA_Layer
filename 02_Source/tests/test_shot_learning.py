from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("cv2")

from nova_layer.shot_learning import ShotEdgeModel, main  # noqa: E402

H, W = 120, 160


def frame(shift: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plate, a too-hard 'NOVA' matte and the artist's soft truth for a disc moving right."""
    y, x = np.mgrid[:H, :W]
    d = np.hypot(x - (60 + shift), y - 60) - 30  # signed distance (+ outside)
    truth = np.clip(0.5 - d / 8.0, 0, 1).astype(np.float32)  # soft 8 px edge
    matte = (d < 0).astype(np.float32)  # hard edge
    rng = np.random.default_rng(shift)
    fg, bg = np.array([200, 150, 100]), np.array([40, 90, 160])
    rgb = (truth[..., None] * fg + (1 - truth[..., None]) * bg + rng.normal(0, 3, (H, W, 3)))
    return np.clip(rgb, 0, 255).astype(np.uint8), matte, truth


def test_learns_the_soft_edge_from_one_frame():
    rgb, matte, truth = frame(0)
    model = ShotEdgeModel(band=16).fit([(0, rgb, matte, truth)])
    rgb5, matte5, truth5 = frame(5)
    out = model.apply(rgb5, matte5)
    near = np.abs(truth5 - 0.5) < 0.49
    assert np.abs(out - truth5)[near].mean() < 0.5 * np.abs(matte5 - truth5)[near].mean()
    far = np.hypot(*np.mgrid[:H, :W][::-1] - np.array([65, 60])[:, None, None]) > 60
    assert (out[far] == matte5[far]).all()  # away from the edge nothing changes


def test_cli_corrects_a_sequence(tmp_path):
    from PIL import Image

    for d in ("frames", "matte", "ref"):
        (tmp_path / d).mkdir()
    for n in range(4):
        rgb, matte, truth = frame(n * 3)
        Image.fromarray(rgb).save(tmp_path / "frames" / f"f_{n:04d}.png")
        Image.fromarray((matte * 255).astype(np.uint8)).save(tmp_path / "matte" / f"m_{n:04d}.png")
        if n == 0:
            ref = (truth * 255).astype(np.uint8)
            Image.fromarray(ref).save(tmp_path / "ref" / f"r_{n:04d}.png")
    out = tmp_path / "out"
    assert main(["--frames", str(tmp_path / "frames"), "--matte", str(tmp_path / "matte"),
                 "--reference", str(tmp_path / "ref"), "--out", str(out), "--band", "16"]) == 0
    assert len(list(out.glob("*.png"))) == 4
    assert json.loads((out / "shot_learning.json").read_text())["references"] == [0]
