from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nova_layer.sequence_quality import load_alpha
from nova_layer.temporal_smoothing import (
    box_blur,
    neighbour_weight,
    smooth_directories,
    smooth_frame,
)
from nova_layer.temporal_stability import TemporalStabilityError


def zero_flow(curr: np.ndarray, other: np.ndarray) -> np.ndarray:
    return np.zeros((*curr.shape, 2), dtype=np.float32)


def _write_sequence(
    root: Path, alphas: list[np.ndarray], *, rgba: bool = False
) -> tuple[Path, Path]:
    source, alpha_dir = root / "src", root / "alpha"
    source.mkdir()
    alpha_dir.mkdir()
    for index, alpha in enumerate(alphas):
        h, w = alpha.shape
        Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(source / f"f_{index:04d}.png")
        a8 = np.round(alpha * 255).astype(np.uint8)
        if rgba:
            rgb = np.zeros((h, w, 4), np.uint8)
            rgb[..., 0] = 200
            rgb[..., 3] = a8
            Image.fromarray(rgb, "RGBA").save(alpha_dir / f"f_{index:04d}.png")
        else:
            Image.fromarray(a8).save(alpha_dir / f"f_{index:04d}.png")
    return source, alpha_dir


def test_box_blur_preserves_mass_and_constants() -> None:
    impulse = np.zeros((9, 11), np.float32)
    impulse[4, 5] = 1
    assert box_blur(impulse, 2).sum() == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(box_blur(np.full((5, 6), 0.3), 3), 0.3)


def test_small_flicker_is_blended_and_real_change_is_kept() -> None:
    luma = np.full((16, 16), 0.5, np.float32)
    curr = np.full((16, 16), 0.5, np.float32)
    flicker = np.full((16, 16), 0.56, np.float32)
    changed = np.full((16, 16), 1.0, np.float32)
    flow = np.zeros((16, 16, 2), np.float32)
    _, small = neighbour_weight(curr, luma, flicker, luma, flow, flow, strength=0.5, tau=0.12)
    _, large = neighbour_weight(curr, luma, changed, luma, flow, flow, strength=0.5, tau=0.12)
    assert small.mean() > 0.3
    assert large.max() < 1e-6


def test_unreliable_flow_gets_no_weight() -> None:
    alpha = np.full((8, 8), 0.5, np.float32)
    luma_curr = np.full((8, 8), 0.2, np.float32)
    luma_other = np.full((8, 8), 0.8, np.float32)  # warped source does not match
    flow = np.zeros((8, 8, 2), np.float32)
    _, weight = neighbour_weight(alpha, luma_curr, alpha, luma_other, flow, flow)
    assert weight.max() < 1e-6


def test_smooth_frame_is_normalised_blend() -> None:
    alpha = np.full((4, 4), 0.4, np.float32)
    neighbour = (np.full((4, 4), 0.6, np.float32), np.full((4, 4), 1.0, np.float32))
    out = smooth_frame(alpha, [neighbour])
    assert np.allclose(out, 0.5)


def test_directories_reduce_flicker_and_preserve_rgb(tmp_path: Path) -> None:
    base = np.full((24, 24), 0.5, np.float32)
    alphas = [base + (0.04 if i % 2 else -0.04) for i in range(5)]
    source, alpha_dir = _write_sequence(tmp_path, alphas, rgba=True)
    out = tmp_path / "out"
    stats = smooth_directories(source, alpha_dir, out, flow=zero_flow)
    assert [s.frame for s in stats] == [0, 1, 2, 3, 4]
    raw = [load_alpha(alpha_dir / f"f_{i:04d}.png") for i in (1, 2)]
    before = np.abs(raw[1] - raw[0]).mean()
    after = np.abs(load_alpha(out / "f_0002.png") - load_alpha(out / "f_0001.png")).mean()
    assert after < 0.5 * before
    rgba = np.asarray(Image.open(out / "f_0002.png"))
    assert rgba.shape[-1] == 4 and (rgba[..., 0] == 200).all()


def test_chunked_processing_matches_full_run(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    alphas = [
        np.clip(0.5 + 0.05 * rng.standard_normal((20, 20)), 0, 1).astype(np.float32)
        for _ in range(6)
    ]
    source, alpha_dir = _write_sequence(tmp_path, alphas)
    smooth_directories(source, alpha_dir, tmp_path / "full", flow=zero_flow)
    smooth_directories(source, alpha_dir, tmp_path / "chunk", flow=zero_flow, last_frame=2)
    smooth_directories(source, alpha_dir, tmp_path / "chunk", flow=zero_flow, first_frame=3)
    for index in range(6):
        name = f"f_{index:04d}.png"
        full, chunk = load_alpha(tmp_path / "full" / name), load_alpha(tmp_path / "chunk" / name)
        assert np.array_equal(full, chunk)


def test_invalid_settings_are_rejected(tmp_path: Path) -> None:
    source, alpha_dir = _write_sequence(tmp_path, [np.zeros((4, 4), np.float32)] * 2)
    with pytest.raises(TemporalStabilityError):
        smooth_directories(source, alpha_dir, tmp_path / "o", flow=zero_flow, strength=1.5)
    with pytest.raises(TemporalStabilityError):
        smooth_directories(source, alpha_dir, tmp_path / "o", flow=zero_flow, tau=0)


def test_hard_edge_is_not_moved_by_neighbouring_weight() -> None:
    """A half-pixel misaligned hard edge must not leak weight across the edge."""
    luma = np.full((12, 12), 0.5, np.float32)
    curr = np.zeros((12, 12), np.float32)
    curr[:, 6:] = 1.0
    other = np.zeros((12, 12), np.float32)
    other[:, 5:] = 1.0  # edge one pixel to the left in the neighbour
    flow = np.zeros((12, 12, 2), np.float32)
    warped, weight = neighbour_weight(curr, luma, other, luma, flow, flow, strength=0.8, tau=0.3)
    out = smooth_frame(curr, [(warped, weight)])
    assert out[:, 5].max() < 0.01
