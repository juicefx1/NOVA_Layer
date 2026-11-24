"""Motion-compensated temporal stability (flow injected; OpenCV optional)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nova_layer import temporal_stability as ts


def _textured(height: int = 64, width: int = 96, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.random((height // 4, width // 4)).astype(np.float32)
    return np.asarray(
        Image.fromarray((base * 255).astype(np.uint8)).resize((width, height), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0


def _disc(height: int, width: int, cx: float, cy: float, r: float = 12.0) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.float32)
    return np.clip(r + 3 - np.hypot(xx - cx, yy - cy), 0, 6).astype(np.float32) / 6.0


def _shift_flow(shape, dx: float) -> np.ndarray:
    flow = np.zeros(shape + (2,), dtype=np.float32)
    flow[..., 0] = dx
    return flow


def _moving_pair(shift: int = 3):
    luma = _textured()
    height, width = luma.shape
    prev_luma = luma
    curr_luma = np.roll(luma, shift, axis=1)  # content moves right by `shift`
    prev_alpha = _disc(height, width, 40, 32)
    curr_alpha = _disc(height, width, 40 + shift, 32)
    back = _shift_flow(luma.shape, -shift)  # current pixel came from x - shift
    forward = _shift_flow(luma.shape, shift)
    return prev_alpha, curr_alpha, prev_luma, curr_luma, back, forward


def test_motion_is_compensated_and_raw_change_is_not():
    prev_alpha, curr_alpha, prev_luma, curr_luma, back, forward = _moving_pair()
    result = ts.score_pair(1, prev_alpha, curr_alpha, prev_luma, curr_luma, back, forward)
    assert result.warp_error is not None and result.warp_error < 0.01
    assert result.raw_change is not None and result.raw_change > 0.1
    assert result.reliable_share > 0.8


def test_flicker_is_detected_after_compensation():
    prev_alpha, curr_alpha, prev_luma, curr_luma, back, forward = _moving_pair()
    rng = np.random.default_rng(0)
    flicker = curr_alpha.copy()
    soft = (flicker > 0) & (flicker < 1)
    flicker[soft] = np.clip(flicker[soft] + rng.normal(0, 0.25, soft.sum()), 0, 1)
    result = ts.score_pair(1, prev_alpha, flicker, prev_luma, curr_luma, back, forward)
    assert result.warp_error > 0.05
    assert result.strong_change_share > 0.1


def test_inconsistent_flow_is_excluded():
    prev_alpha, curr_alpha, prev_luma, curr_luma, back, _ = _moving_pair()
    wrong_forward = _shift_flow(prev_luma.shape, 9.0)  # disagrees with the backward flow
    result = ts.score_pair(1, prev_alpha, curr_alpha, prev_luma, curr_luma, back, wrong_forward)
    assert result.scored_pixels == 0 and result.warp_error is None
    summary = ts.summarize([result])
    assert summary.mean_warp_error is None and summary.pairs == 1


def test_warp_matches_integer_shift():
    image = _textured()
    shifted = ts.warp(image, _shift_flow(image.shape, 2.0))
    assert np.allclose(shifted[:, :-2], image[:, 2:], atol=1e-6)


def _write_sequence(root: Path, shift: int = 2, frames: int = 4):
    (root / "src").mkdir(parents=True)
    (root / "alpha").mkdir()
    luma = _textured()
    height, width = luma.shape
    for n in range(frames):
        frame = np.roll(luma, shift * n, axis=1)
        Image.fromarray((np.dstack([frame] * 3) * 255).astype(np.uint8)).save(
            root / "src" / f"frame_{n:04d}.png"
        )
        alpha = _disc(height, width, 30 + shift * n, 32)
        Image.fromarray((alpha * 255).astype(np.uint8)).save(root / "alpha" / f"a_{n:04d}.png")
    return root / "src", root / "alpha"


def test_directory_evaluation_with_injected_flow(tmp_path):
    src, alpha = _write_sequence(tmp_path)

    def known_flow(curr, other):
        # Consecutive frames move right by 2 px: curr->prev = -2, prev->curr = +2.
        direction = -2.0 if np.allclose(np.roll(other, 2, axis=1), curr, atol=0.02) else 2.0
        return _shift_flow(curr.shape, direction)

    pairs, summary = ts.evaluate_directories(src, alpha, flow=known_flow)
    assert summary.pairs == 3 and len(pairs) == 3
    assert summary.mean_warp_error is not None and summary.mean_warp_error < 0.02
    with pytest.raises(ts.TemporalStabilityError, match="two consecutive"):
        ts.evaluate_directories(src, alpha, flow=known_flow, first_frame=3)


def test_cli_with_opencv(tmp_path):
    pytest.importorskip("cv2")
    src, alpha = _write_sequence(tmp_path)
    assert ts.main(["--source", str(src), "--alpha", str(alpha), "--suite", "demo",
                    "--output", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "temporal_stability_demo_latest.json").is_file()
    assert ts.main(["--source", str(tmp_path / "nope"), "--alpha", str(alpha)]) == 2
