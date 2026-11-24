"""Frame-by-frame and temporal quality evaluation of alpha/mask sequences.

Compares a candidate sequence (NOVA renders, exported mattes or another tool's
output) with a reference sequence. Region metrics (IoU, precision, recall,
boundary F1) use a binarized alpha; soft-alpha metrics (SAD, MSE, gradient
error) and the temporal metric (dtSSD) use continuous alpha in 0..1.

A report is an official quality claim only when the reference authorship is an
official quality authorship and every configured gate passes. Model-seeded
references produce diagnostic reports, never quality approval.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.benchmark_reference import (
    REFERENCE_AUTHORSHIP_VALUES,
    ReferenceAuthorship,
    is_official_quality_authorship,
    validate_reference_authorship,
)
from nova_layer.quality_metrics import (
    BOUNDARY_METRIC_VERSION,
    boundary_f1,
    segmentation_metrics,
)

SEQUENCE_QUALITY_VERSION = "nova.sequence_quality.v1"
GRADIENT_SIGMA = 1.4
WORST_FRAME_COUNT = 5
_FRAME_NUMBER = re.compile(r"(\d+)(?=\.png$)", re.IGNORECASE)


class SequenceQualityError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class FrameQuality:
    frame: int
    iou: float
    precision: float
    recall: float
    boundary_f1: float
    sad: float
    mse: float
    gradient_error: float
    temporal_error: float | None


@dataclass(frozen=True, slots=True)
class SequenceGates:
    minimum_mean_iou: float | None = None
    minimum_frame_iou: float | None = None
    minimum_mean_boundary_f1: float | None = None
    maximum_mean_sad: float | None = None
    maximum_mean_temporal_error: float | None = None

    def __post_init__(self) -> None:
        for name in ("minimum_mean_iou", "minimum_frame_iou", "minimum_mean_boundary_f1"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise SequenceQualityError(f"{name} must be between 0 and 1.")
        for name in ("maximum_mean_sad", "maximum_mean_temporal_error"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and value >= 0.0):
                raise SequenceQualityError(f"{name} must be a nonnegative number.")


@dataclass(frozen=True, slots=True)
class SequenceSummary:
    frame_count: int
    first_frame: int
    last_frame: int
    mean_iou: float
    minimum_iou: float
    mean_boundary_f1: float
    mean_sad: float
    mean_mse: float
    mean_gradient_error: float
    mean_temporal_error: float | None
    worst_frames: tuple[int, ...]
    gate_results: tuple[dict[str, Any], ...]
    passed: bool
    official_quality_claim: bool
    claim_reason: str


@dataclass(frozen=True, slots=True)
class SequenceEvaluation:
    frames: tuple[FrameQuality, ...]
    summary: SequenceSummary
    reference_sha256: str
    candidate_sha256: str
    settings: dict[str, Any] = field(default_factory=dict)


def index_sequence(directory: Path) -> dict[int, Path]:
    """Map trailing frame numbers to PNG files; reject ambiguous numbering."""
    if not directory.is_dir():
        raise SequenceQualityError(f"Sequence directory not found: {directory}")
    frames: dict[int, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        match = _FRAME_NUMBER.search(path.name)
        if match is None:
            continue
        number = int(match.group(1))
        if number in frames:
            raise SequenceQualityError(
                f"Frame {number} appears twice in {directory}: "
                f"{frames[number].name}, {path.name}"
            )
        frames[number] = path
    if not frames:
        raise SequenceQualityError(f"No numbered PNG frames found in {directory}")
    return frames


def load_alpha(path: Path) -> NDArray[np.float32]:
    """Load straight alpha in 0..1 from RGBA, grayscale (8/16-bit) or gray RGB PNGs."""
    with Image.open(path) as image:
        if image.format != "PNG":
            raise SequenceQualityError(f"{path.name} is not a PNG file.")
        mode = image.mode
        if mode in {"RGBA", "LA"}:
            data = np.asarray(image.getchannel("A"), dtype=np.float32) / 255.0
        elif mode == "L":
            data = np.asarray(image, dtype=np.float32) / 255.0
        elif mode in {"I;16", "I;16B", "I;16L", "I"}:
            raw = np.asarray(image)
            scale = 65535.0 if mode.startswith("I;16") or raw.max(initial=0) > 255 else 255.0
            data = raw.astype(np.float32) / scale
        elif mode == "RGB":
            rgb = np.asarray(image)
            if not (np.array_equal(rgb[..., 0], rgb[..., 1])
                    and np.array_equal(rgb[..., 1], rgb[..., 2])):
                raise SequenceQualityError(
                    f"{path.name} is color RGB without alpha; use RGBA or a grayscale matte."
                )
            data = rgb[..., 0].astype(np.float32) / 255.0
        else:
            raise SequenceQualityError(f"{path.name}: unsupported PNG mode {mode}.")
    return np.asarray(np.clip(data, 0.0, 1.0), dtype=np.float32)


def _gaussian_kernel(sigma: float) -> NDArray[np.float32]:
    radius = max(1, int(np.ceil(3 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(offsets**2) / (2 * sigma * sigma))
    return np.asarray(kernel / kernel.sum(), dtype=np.float32)


def _blur(image: NDArray[np.float32], kernel: NDArray[np.float32]) -> NDArray[np.float32]:
    radius = kernel.size // 2
    padded = np.pad(image, radius, mode="edge")
    rows = np.zeros((padded.shape[0], image.shape[1]), dtype=np.float32)
    for i in range(kernel.size):
        rows += kernel[i] * padded[:, i:i + image.shape[1]]
    result = np.zeros(image.shape, dtype=np.float32)
    for i in range(kernel.size):
        result += kernel[i] * rows[i:i + image.shape[0], :]
    return result


def gradient_error(prediction: NDArray[np.float32], reference: NDArray[np.float32]) -> float:
    """Sum of squared gradient-magnitude differences after Gaussian smoothing, /1000."""
    kernel = _gaussian_kernel(GRADIENT_SIGMA)
    magnitudes = []
    for alpha in (prediction, reference):
        dy, dx = np.gradient(_blur(alpha, kernel))
        magnitudes.append(np.hypot(dx, dy))
    return float(np.sum((magnitudes[0] - magnitudes[1]) ** 2) / 1000.0)


def frame_metrics(
    prediction: NDArray[np.float32],
    reference: NDArray[np.float32],
    *,
    frame: int,
    threshold: float = 0.5,
    boundary_tolerance_pixels: int = 2,
    previous: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
) -> FrameQuality:
    if prediction.shape != reference.shape:
        raise SequenceQualityError(
            f"Frame {frame}: candidate {prediction.shape[::-1]} does not match "
            f"reference {reference.shape[::-1]} (width, height)."
        )
    predicted_mask = (prediction >= threshold).astype(np.uint8)
    reference_mask = (reference >= threshold).astype(np.uint8)
    iou, precision, recall = segmentation_metrics(predicted_mask, reference_mask)
    difference = prediction - reference
    temporal = None
    if previous is not None:
        previous_prediction, previous_reference = previous
        delta = (prediction - previous_prediction) - (reference - previous_reference)
        temporal = float(np.sqrt(np.mean(delta**2)))
    return FrameQuality(
        frame=frame,
        iou=float(iou),
        precision=float(precision),
        recall=float(recall),
        boundary_f1=boundary_f1(
            predicted_mask, reference_mask, tolerance_pixels=boundary_tolerance_pixels
        ),
        sad=float(np.sum(np.abs(difference)) / 1000.0),
        mse=float(np.mean(difference**2)),
        gradient_error=gradient_error(prediction, reference),
        temporal_error=temporal,
    )


def _set_digest(paths: Sequence[Path]) -> str:
    combined = sha256()
    for path in paths:
        with path.open("rb") as stream:
            combined.update(path.name.encode("utf-8"))
            combined.update(file_digest(stream, "sha256").digest())
    return combined.hexdigest()


def _evaluate_gates(
    frames: Sequence[FrameQuality], gates: SequenceGates
) -> tuple[dict[str, Any], ...]:
    temporal = [item.temporal_error for item in frames if item.temporal_error is not None]
    actuals = {
        "minimum_mean_iou": (float(np.mean([f.iou for f in frames])), "min"),
        "minimum_frame_iou": (min(f.iou for f in frames), "min"),
        "minimum_mean_boundary_f1": (float(np.mean([f.boundary_f1 for f in frames])), "min"),
        "maximum_mean_sad": (float(np.mean([f.sad for f in frames])), "max"),
        "maximum_mean_temporal_error": (
            float(np.mean(temporal)) if temporal else None, "max"
        ),
    }
    results = []
    for name, (actual, direction) in actuals.items():
        required = getattr(gates, name)
        if required is None:
            continue
        if actual is None:
            passed = False
        else:
            passed = actual >= required if direction == "min" else actual <= required
        results.append({"gate": name, "actual": actual, "required": required, "passed": passed})
    return tuple(results)


def evaluate_sequences(
    reference_dir: Path,
    candidate_dir: Path,
    *,
    reference_authorship: ReferenceAuthorship,
    gates: SequenceGates | None = None,
    first_frame: int | None = None,
    last_frame: int | None = None,
    candidate_frame_offset: int = 0,
    threshold: float = 0.5,
    boundary_tolerance_pixels: int = 2,
) -> SequenceEvaluation:
    """Evaluate every reference frame in range; any missing candidate frame fails closed."""
    authorship = validate_reference_authorship(reference_authorship)
    gates = gates or SequenceGates()
    if not 0.0 < threshold < 1.0:
        raise SequenceQualityError("Binarization threshold must be between 0 and 1.")
    references = index_sequence(reference_dir)
    candidates = index_sequence(candidate_dir)
    numbers = [
        n for n in sorted(references)
        if (first_frame is None or n >= first_frame) and (last_frame is None or n <= last_frame)
    ]
    if not numbers:
        raise SequenceQualityError("No reference frames fall inside the requested range.")
    missing = [n for n in numbers if n + candidate_frame_offset not in candidates]
    if missing:
        preview = ", ".join(str(n) for n in missing[:10])
        suffix = " …" if len(missing) > 10 else ""
        raise SequenceQualityError(
            f"Candidate is missing {len(missing)} of {len(numbers)} reference frames "
            f"(offset {candidate_frame_offset}): {preview}{suffix}"
        )
    gaps = [b for a, b in zip(numbers, numbers[1:], strict=False) if b != a + 1]
    frames: list[FrameQuality] = []
    previous: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
    previous_number: int | None = None
    for number in numbers:
        reference = load_alpha(references[number])
        prediction = load_alpha(candidates[number + candidate_frame_offset])
        contiguous = previous_number is not None and number == previous_number + 1
        frames.append(
            frame_metrics(
                prediction,
                reference,
                frame=number,
                threshold=threshold,
                boundary_tolerance_pixels=boundary_tolerance_pixels,
                previous=previous if contiguous else None,
            )
        )
        previous, previous_number = (prediction, reference), number
    gate_results = _evaluate_gates(frames, gates)
    passed = all(item["passed"] for item in gate_results)
    official_authorship = is_official_quality_authorship(authorship)
    if not gate_results:
        claim, reason = False, "No gates configured; report is diagnostic only."
    elif not official_authorship:
        claim, reason = False, (
            f"Reference authorship '{authorship}' is not an official quality reference; "
            "report is diagnostic only."
        )
    elif not passed:
        claim, reason = False, "One or more gates failed."
    else:
        claim, reason = True, "Official reference and all configured gates passed."
    temporal = [f.temporal_error for f in frames if f.temporal_error is not None]
    worst = sorted(frames, key=lambda item: (item.iou, item.frame))[:WORST_FRAME_COUNT]
    summary = SequenceSummary(
        frame_count=len(frames),
        first_frame=numbers[0],
        last_frame=numbers[-1],
        mean_iou=float(np.mean([f.iou for f in frames])),
        minimum_iou=min(f.iou for f in frames),
        mean_boundary_f1=float(np.mean([f.boundary_f1 for f in frames])),
        mean_sad=float(np.mean([f.sad for f in frames])),
        mean_mse=float(np.mean([f.mse for f in frames])),
        mean_gradient_error=float(np.mean([f.gradient_error for f in frames])),
        mean_temporal_error=float(np.mean(temporal)) if temporal else None,
        worst_frames=tuple(item.frame for item in worst),
        gate_results=gate_results,
        passed=passed,
        official_quality_claim=claim,
        claim_reason=reason,
    )
    settings = {
        "reference_authorship": authorship,
        "binarization_threshold": threshold,
        "boundary_tolerance_pixels": boundary_tolerance_pixels,
        "boundary_metric_version": BOUNDARY_METRIC_VERSION,
        "gradient_sigma": GRADIENT_SIGMA,
        "candidate_frame_offset": candidate_frame_offset,
        "reference_gaps_after_frames": gaps,
        "gates": asdict(gates),
    }
    return SequenceEvaluation(
        frames=tuple(frames),
        summary=summary,
        reference_sha256=_set_digest([references[n] for n in numbers]),
        candidate_sha256=_set_digest([candidates[n + candidate_frame_offset] for n in numbers]),
        settings=settings,
    )


def _safe_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "sequence"


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def write_sequence_report(
    output_dir: Path,
    suite: str,
    evaluation: SequenceEvaluation,
    *,
    reference_dir: Path,
    candidate_dir: Path,
) -> tuple[Path, Path, Path]:
    generated_at = datetime.now(UTC).isoformat()
    summary = evaluation.summary
    stem = f"sequence_quality_{_safe_name(suite)}_latest"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    csv_path = output_dir / f"{stem}_frames.csv"
    payload = {
        "schema": SEQUENCE_QUALITY_VERSION,
        "suite": suite,
        "generated_at": generated_at,
        "reference": {"directory": str(reference_dir), "sha256": evaluation.reference_sha256},
        "candidate": {"directory": str(candidate_dir), "sha256": evaluation.candidate_sha256},
        "settings": evaluation.settings,
        "summary": asdict(summary),
        "frames": [asdict(item) for item in evaluation.frames],
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(FrameQuality.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(item) for item in evaluation.frames)
    if not summary.gate_results:
        verdict = "DIAGNOSTIC (no gates)"
    else:
        verdict = "PASSED" if summary.passed else "FAILED"
    lines = [
        f"# NOVA Layer Sequence Quality — {suite}",
        "",
        f"Generated: {generated_at}",
        f"Reference authorship: `{evaluation.settings['reference_authorship']}`",
        f"Result: **{verdict}** · Official quality claim: "
        f"**{'YES' if summary.official_quality_claim else 'NO'}** — {summary.claim_reason}",
        f"Frames: {summary.frame_count} ({summary.first_frame}–{summary.last_frame})",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Mean IoU | {_fmt(summary.mean_iou)} |",
        f"| Minimum IoU | {_fmt(summary.minimum_iou)} |",
        f"| Mean boundary F1 | {_fmt(summary.mean_boundary_f1)} |",
        f"| Mean SAD (/1000) | {_fmt(summary.mean_sad, 3)} |",
        f"| Mean MSE | {_fmt(summary.mean_mse, 6)} |",
        f"| Mean gradient error (/1000) | {_fmt(summary.mean_gradient_error, 3)} |",
        f"| Mean temporal error (dtSSD) | {_fmt(summary.mean_temporal_error, 5)} |",
    ]
    if summary.gate_results:
        lines.extend(
            ["", "## Gates", "", "| Gate | Status | Actual | Required |", "|---|---:|---:|---:|"]
        )
        lines.extend(
            f"| {gate['gate']} | {'PASS' if gate['passed'] else 'FAIL'} | "
            f"{_fmt(gate['actual'])} | {gate['required']:.4f} |"
            for gate in summary.gate_results
        )
    by_frame = {item.frame: item for item in evaluation.frames}
    lines.extend(
        ["", "## Worst Frames (by IoU)", "",
         "| Frame | IoU | Boundary F1 | SAD | Temporal |", "|---:|---:|---:|---:|---:|"]
    )
    for number in summary.worst_frames:
        item = by_frame[number]
        lines.append(
            f"| {item.frame} | {_fmt(item.iou)} | {_fmt(item.boundary_f1)} | "
            f"{_fmt(item.sad, 3)} | {_fmt(item.temporal_error, 5)} |"
        )
    gaps = evaluation.settings.get("reference_gaps_after_frames") or []
    if gaps:
        lines.extend(["", f"Note: reference numbering resumes at frames {gaps}; "
                      "temporal error restarts after each gap."])
    lines.extend(["", f"Per-frame metrics: `{csv_path.name}`"])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path, csv_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare a candidate alpha/mask PNG sequence with a reference sequence."
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--reference-authorship", required=True, choices=REFERENCE_AUTHORSHIP_VALUES
    )
    parser.add_argument("--suite", default=None, help="Report name (default: reference folder)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "06_Test" / "reports",
    )
    parser.add_argument("--first-frame", type=int)
    parser.add_argument("--last-frame", type=int)
    parser.add_argument("--candidate-frame-offset", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--boundary-tolerance", type=int, default=2)
    parser.add_argument("--min-mean-iou", type=float)
    parser.add_argument("--min-frame-iou", type=float)
    parser.add_argument("--min-mean-boundary-f1", type=float)
    parser.add_argument("--max-mean-sad", type=float)
    parser.add_argument("--max-mean-temporal-error", type=float)
    args = parser.parse_args(argv)
    try:
        gates = SequenceGates(
            minimum_mean_iou=args.min_mean_iou,
            minimum_frame_iou=args.min_frame_iou,
            minimum_mean_boundary_f1=args.min_mean_boundary_f1,
            maximum_mean_sad=args.max_mean_sad,
            maximum_mean_temporal_error=args.max_mean_temporal_error,
        )
        evaluation = evaluate_sequences(
            args.reference,
            args.candidate,
            reference_authorship=args.reference_authorship,
            gates=gates,
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            candidate_frame_offset=args.candidate_frame_offset,
            threshold=args.threshold,
            boundary_tolerance_pixels=args.boundary_tolerance,
        )
    except (SequenceQualityError, ValueError) as error:
        print(f"Sequence quality: ERROR — {error}")
        return 2
    suite = args.suite or args.reference.resolve().name
    json_path, markdown_path, csv_path = write_sequence_report(
        args.output, suite, evaluation,
        reference_dir=args.reference, candidate_dir=args.candidate,
    )
    summary = evaluation.summary
    verdict = ("DIAGNOSTIC" if not summary.gate_results
               else "PASSED" if summary.passed else "FAILED")
    print(
        f"Sequence quality: {verdict} — {summary.frame_count} frames, "
        f"mean IoU {summary.mean_iou:.4f}, min IoU {summary.minimum_iou:.4f}, "
        f"official claim {'YES' if summary.official_quality_claim else 'NO'}"
    )
    for path in (json_path, markdown_path, csv_path):
        print(path)
    if not summary.gate_results:
        return 0
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
