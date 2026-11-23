from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nova_layer.sequence_quality import (
    SequenceGates,
    SequenceQualityError,
    evaluate_sequences,
    frame_metrics,
    load_alpha,
    main,
)

HUMAN = "independent_human_authored"
SEEDED = "model_seeded_review_only"


def _square(size: int = 32, offset: int = 0, value: int = 255) -> np.ndarray:
    alpha = np.zeros((size, size), dtype=np.uint8)
    alpha[8 + offset:24 + offset, 8:24] = value
    return alpha


def _write(directory: Path, frames: dict[int, np.ndarray], *, rgba: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for number, alpha in frames.items():
        if rgba:
            rgba_image = np.dstack([np.full_like(alpha, 90)] * 3 + [alpha])
            Image.fromarray(rgba_image, "RGBA").save(directory / f"render_{number:04d}.png")
        else:
            Image.fromarray(alpha, "L").save(directory / f"alpha_{number:06d}.png")
    return directory


def test_identical_sequences_score_perfectly(tmp_path: Path) -> None:
    frames = {n: _square(offset=n % 2) for n in range(5)}
    reference = _write(tmp_path / "ref", frames)
    candidate = _write(tmp_path / "cand", frames, rgba=True)
    evaluation = evaluate_sequences(reference, candidate, reference_authorship=HUMAN)
    summary = evaluation.summary
    assert summary.frame_count == 5
    assert summary.mean_iou == 1.0 and summary.minimum_iou == 1.0
    assert summary.mean_boundary_f1 == 1.0
    assert summary.mean_sad == 0.0 and summary.mean_mse == 0.0
    assert summary.mean_temporal_error == 0.0
    assert evaluation.frames[0].temporal_error is None
    assert not summary.official_quality_claim  # no gates configured


def test_temporal_error_detects_flicker_that_per_frame_metrics_average_out(
    tmp_path: Path,
) -> None:
    reference = _write(tmp_path / "ref", {n: _square() for n in range(6)})
    flicker = {n: _square(offset=1 if n % 2 else -1) for n in range(6)}
    steady = {n: _square(offset=1) for n in range(6)}
    flickering = evaluate_sequences(
        reference, _write(tmp_path / "flicker", flicker), reference_authorship=HUMAN
    ).summary
    stable = evaluate_sequences(
        reference, _write(tmp_path / "steady", steady), reference_authorship=HUMAN
    ).summary
    assert flickering.mean_iou == pytest.approx(stable.mean_iou)
    assert stable.mean_temporal_error == 0.0
    assert flickering.mean_temporal_error > 0.05


def test_soft_alpha_metrics_respond_to_partial_opacity() -> None:
    reference = _square().astype(np.float32) / 255.0
    half = reference * 0.5
    result = frame_metrics(half, reference, frame=0)
    assert result.iou == 1.0  # 0.5 still binarizes as foreground
    assert result.sad == pytest.approx(16 * 16 * 0.5 / 1000.0)
    assert result.mse > 0.0
    assert result.gradient_error > 0.0


def test_official_claim_requires_official_authorship_and_passing_gates(
    tmp_path: Path,
) -> None:
    frames = {n: _square() for n in range(3)}
    reference = _write(tmp_path / "ref", frames)
    candidate = _write(tmp_path / "cand", frames)
    gates = SequenceGates(minimum_mean_iou=0.9, maximum_mean_temporal_error=0.01)
    official = evaluate_sequences(
        reference, candidate, reference_authorship=HUMAN, gates=gates
    ).summary
    assert official.passed and official.official_quality_claim
    seeded = evaluate_sequences(
        reference, candidate, reference_authorship=SEEDED, gates=gates
    ).summary
    assert seeded.passed and not seeded.official_quality_claim
    assert "diagnostic" in seeded.claim_reason


def test_failed_gate_blocks_claim(tmp_path: Path) -> None:
    reference = _write(tmp_path / "ref", {n: _square() for n in range(3)})
    candidate = _write(tmp_path / "cand", {n: _square(offset=6) for n in range(3)})
    summary = evaluate_sequences(
        reference, candidate, reference_authorship=HUMAN,
        gates=SequenceGates(minimum_frame_iou=0.9),
    ).summary
    assert not summary.passed and not summary.official_quality_claim
    assert summary.gate_results[0]["gate"] == "minimum_frame_iou"


def test_missing_candidate_frames_fail_closed(tmp_path: Path) -> None:
    reference = _write(tmp_path / "ref", {n: _square() for n in range(4)})
    candidate = _write(tmp_path / "cand", {0: _square(), 1: _square(), 3: _square()})
    with pytest.raises(SequenceQualityError, match="missing 1 of 4"):
        evaluate_sequences(reference, candidate, reference_authorship=HUMAN)


def test_frame_offset_and_range(tmp_path: Path) -> None:
    reference = _write(tmp_path / "ref", {n: _square() for n in range(10)})
    candidate = _write(tmp_path / "cand", {n + 1000: _square() for n in range(3, 6)})
    summary = evaluate_sequences(
        reference, candidate, reference_authorship=HUMAN,
        first_frame=3, last_frame=5, candidate_frame_offset=1000,
    ).summary
    assert (summary.first_frame, summary.last_frame, summary.frame_count) == (3, 5, 3)


def test_size_mismatch_and_color_rgb_are_rejected(tmp_path: Path) -> None:
    reference = _write(tmp_path / "ref", {0: _square(32)})
    candidate = _write(tmp_path / "cand", {0: _square(16)})
    with pytest.raises(SequenceQualityError, match="does not match"):
        evaluate_sequences(reference, candidate, reference_authorship=HUMAN)
    color = np.zeros((4, 4, 3), dtype=np.uint8)
    color[..., 0] = 200
    path = tmp_path / "color_0001.png"
    Image.fromarray(color, "RGB").save(path)
    with pytest.raises(SequenceQualityError, match="color RGB"):
        load_alpha(path)


def test_sixteen_bit_matte_is_normalized(tmp_path: Path) -> None:
    data = np.full((4, 4), 65535, dtype=np.uint16)
    data[0, 0] = 0
    path = tmp_path / "matte_0001.png"
    Image.fromarray(data).save(path)
    alpha = load_alpha(path)
    assert alpha.max() == pytest.approx(1.0) and alpha[0, 0] == 0.0


def test_cli_writes_reports_and_uses_gate_exit_code(tmp_path: Path) -> None:
    reference = _write(tmp_path / "ref", {n: _square() for n in range(4)})
    candidate = _write(tmp_path / "cand", {n: _square(offset=6) for n in range(4)})
    output = tmp_path / "reports"
    common = [
        "--reference", str(reference), "--candidate", str(candidate),
        "--reference-authorship", HUMAN, "--suite", "shot 01", "--output", str(output),
    ]
    assert main(common) == 0  # diagnostic run without gates
    assert main([*common, "--min-mean-iou", "0.95"]) == 1
    payload = json.loads((output / "sequence_quality_shot_01_latest.json").read_text())
    assert payload["schema"] == "nova.sequence_quality.v1"
    assert len(payload["frames"]) == 4
    assert payload["summary"]["official_quality_claim"] is False
    assert (output / "sequence_quality_shot_01_latest_frames.csv").read_text().count("\n") == 5
    markdown = (output / "sequence_quality_shot_01_latest.md").read_text()
    assert "FAILED" in markdown and "Worst Frames" in markdown
    missing = [*common]
    missing[3] = str(tmp_path / "nope")
    assert main(missing) == 2
