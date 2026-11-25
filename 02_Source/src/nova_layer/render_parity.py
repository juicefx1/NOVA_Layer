"""Compare two renders of the same shot made on different machines (Mac vs PC).

NOVA Layer is one codebase with platform-specific devices (MPS/CoreML on Mac, CUDA on
Windows). The same recipe should give the same matte within numeric tolerance. This
tool compares two alpha/RGBA sequences frame by frame and the render provenance in
``color_policy.json`` (algorithm, provider version, model fingerprint, settings):

* configuration differences (a different model or setting) are reported first; they
  explain large differences and mean the renders are not a like-for-like comparison;
* device differences (CPU, CoreML, CUDA) are informational;
* the matte passes when the mean alpha difference over edge pixels and the share of
  edge pixels differing by more than 0.1 stay within tolerance.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.sequence_quality import SequenceQualityError, index_sequence, load_alpha

PARITY_VERSION = "nova.render_parity.v1"
STRONG_DIFFERENCE = 0.1
# Strict by default: devices that pass benchmark_onnx_providers differ by <= 0.002, so a
# like-for-like render should have almost no strong differences. A localised real change
# (e.g. a different falloff on ~900 px of a 1080p frame) must fail.
DEFAULT_MAX_EDGE_MEAN = 0.005
DEFAULT_MAX_STRONG_SHARE = 0.0005
DEFAULT_MAX_RGB_MEAN = 0.01
# Provenance that must match for a like-for-like comparison.
CONFIG_KEYS = (
    "algorithm", "provider_id", "provider_version", "backend_id", "matting_backend",
    "model_fingerprint", "trimap_algorithm", "unknown_region_radius",
    "matting_unknown_radius", "matting_refinement_strength",
    "matting_preserve_known_regions", "rgb_policy", "edge_blur_radius",
    "expand_contract_pixels", "cleanup_radius", "outer_falloff_pixels",
    "inner_falloff_pixels",
)
TOP_LEVEL_KEYS = ("alpha_extraction_mode", "color_policy", "pixel_encoding", "alpha_mode")
DEVICE_KEYS = ("device", "execution_provider", "runtime_backend")


@dataclass(frozen=True, slots=True)
class FrameParity:
    frame: int
    edge_pixels: int
    edge_mean: float  # mean |alpha_a - alpha_b| over edge pixels
    strong_share: float  # share of edge pixels differing by more than STRONG_DIFFERENCE
    strong_pixels: int
    max_difference: float
    rgb_mean: float | None  # mean |rgb_a - rgb_b| / 255 where either alpha > 0.05


@dataclass(frozen=True, slots=True)
class ParitySummary:
    frames: int
    missing_in_a: list[int]
    missing_in_b: list[int]
    mean_edge_difference: float
    worst_edge_difference: float
    worst_frame: int | None
    max_strong_share: float
    max_strong_pixels: int
    mean_rgb_difference: float | None
    config_differences: dict[str, list[Any]]
    device_a: dict[str, Any]
    device_b: dict[str, Any]
    passed: bool


def read_provenance(directory: Path) -> dict[str, Any] | None:
    path = directory / "color_policy.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SequenceQualityError(f"Unreadable {path}: {exc}") from exc
    return data if isinstance(data, dict) else None


def _config(provenance: dict[str, Any] | None) -> dict[str, Any]:
    if provenance is None:
        return {}
    extraction = provenance.get("alpha_extraction") or {}
    values = {key: provenance.get(key) for key in TOP_LEVEL_KEYS if key in provenance}
    values.update({key: extraction.get(key) for key in CONFIG_KEYS if key in extraction})
    temporal = extraction.get("temporal_smoothing")
    values["temporal_smoothing"] = temporal.get("preset") if isinstance(temporal, dict) else "off"
    return values


def _device(provenance: dict[str, Any] | None) -> dict[str, Any]:
    extraction = (provenance or {}).get("alpha_extraction") or {}
    return {key: extraction.get(key) for key in DEVICE_KEYS if key in extraction}


def config_differences(
    a: dict[str, Any] | None, b: dict[str, Any] | None
) -> dict[str, list[Any]]:
    if a is None or b is None:
        return {}
    left, right = _config(a), _config(b)
    return {
        key: [left.get(key), right.get(key)]
        for key in sorted(set(left) | set(right))
        if left.get(key) != right.get(key)
    }


def _load_rgb(path: Path) -> NDArray[np.float32] | None:
    with Image.open(path) as image:
        if image.mode not in {"RGBA", "RGB"}:
            return None
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def compare_frame(
    frame: int, alpha_a: NDArray[np.float32], alpha_b: NDArray[np.float32],
    rgb_a: NDArray[np.float32] | None = None, rgb_b: NDArray[np.float32] | None = None,
) -> FrameParity:
    if alpha_a.shape != alpha_b.shape:
        raise SequenceQualityError(
            f"Frame {frame}: sizes differ {alpha_a.shape} vs {alpha_b.shape}."
        )
    difference = np.abs(alpha_a - alpha_b)
    soft = ((alpha_a > 0.01) & (alpha_a < 0.99)) | ((alpha_b > 0.01) & (alpha_b < 0.99))
    edge = soft | (difference > 0.01)
    edge_pixels = int(edge.sum())
    rgb_mean = None
    if rgb_a is not None and rgb_b is not None and rgb_a.shape == rgb_b.shape:
        visible = (alpha_a > 0.05) | (alpha_b > 0.05)
        if visible.any():
            rgb_mean = float(np.abs(rgb_a - rgb_b).mean(axis=2)[visible].mean())
    return FrameParity(
        frame=frame,
        edge_pixels=edge_pixels,
        edge_mean=float(difference[edge].mean()) if edge_pixels else 0.0,
        strong_share=float((difference[edge] > STRONG_DIFFERENCE).mean()) if edge_pixels else 0.0,
        strong_pixels=int((difference > STRONG_DIFFERENCE).sum()),
        max_difference=float(difference.max()),
        rgb_mean=rgb_mean,
    )


def compare_directories(
    dir_a: Path,
    dir_b: Path,
    *,
    max_edge_mean: float = DEFAULT_MAX_EDGE_MEAN,
    max_strong_share: float = DEFAULT_MAX_STRONG_SHARE,
    max_rgb_mean: float = DEFAULT_MAX_RGB_MEAN,
) -> tuple[list[FrameParity], ParitySummary]:
    frames_a, frames_b = index_sequence(dir_a), index_sequence(dir_b)
    common = sorted(set(frames_a) & set(frames_b))
    if not common:
        raise SequenceQualityError("The two renders share no frame numbers.")
    results = []
    for number in common:
        results.append(compare_frame(
            number, load_alpha(frames_a[number]), load_alpha(frames_b[number]),
            _load_rgb(frames_a[number]), _load_rgb(frames_b[number]),
        ))
    provenance_a, provenance_b = read_provenance(dir_a), read_provenance(dir_b)
    worst = max(results, key=lambda item: item.edge_mean)
    rgb_values = [item.rgb_mean for item in results if item.rgb_mean is not None]
    mean_rgb = float(np.mean(rgb_values)) if rgb_values else None
    mean_edge = float(np.mean([item.edge_mean for item in results]))
    max_share = max(item.strong_share for item in results)
    passed = (
        mean_edge <= max_edge_mean
        and max_share <= max_strong_share
        and (mean_rgb is None or mean_rgb <= max_rgb_mean)
        and set(frames_a) == set(frames_b)
    )
    summary = ParitySummary(
        frames=len(results),
        missing_in_a=sorted(set(frames_b) - set(frames_a)),
        missing_in_b=sorted(set(frames_a) - set(frames_b)),
        mean_edge_difference=mean_edge,
        worst_edge_difference=worst.edge_mean,
        worst_frame=worst.frame,
        max_strong_share=max_share,
        max_strong_pixels=max(item.strong_pixels for item in results),
        mean_rgb_difference=mean_rgb,
        config_differences=config_differences(provenance_a, provenance_b),
        device_a=_device(provenance_a),
        device_b=_device(provenance_b),
        passed=passed,
    )
    return results, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two renders of the same shot (e.g. Mac vs PC) for parity."
    )
    parser.add_argument("--a", type=Path, required=True, help="Render folder A (renders/vNNNN)")
    parser.add_argument("--b", type=Path, required=True, help="Render folder B")
    parser.add_argument("--max-edge-mean", type=float, default=DEFAULT_MAX_EDGE_MEAN)
    parser.add_argument("--max-strong-share", type=float, default=DEFAULT_MAX_STRONG_SHARE)
    parser.add_argument("--max-rgb-mean", type=float, default=DEFAULT_MAX_RGB_MEAN)
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        frames, summary = compare_directories(
            args.a, args.b, max_edge_mean=args.max_edge_mean,
            max_strong_share=args.max_strong_share, max_rgb_mean=args.max_rgb_mean,
        )
    except SequenceQualityError as error:
        print(f"Render parity: ERROR — {error}")
        return 2
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "schema": PARITY_VERSION, "generated_at": datetime.now(UTC).isoformat(),
            "a": str(args.a), "b": str(args.b),
            "thresholds": {"max_edge_mean": args.max_edge_mean,
                           "max_strong_share": args.max_strong_share,
                           "max_rgb_mean": args.max_rgb_mean},
            "summary": asdict(summary), "frames": [asdict(item) for item in frames],
        }, indent=2) + "\n", encoding="utf-8")
    for key, (left, right) in summary.config_differences.items():
        print(f"  config differs: {key}: {left!r} vs {right!r}")
    if summary.device_a != summary.device_b:
        print(f"  devices: {summary.device_a} vs {summary.device_b}")
    rgb = "n/a" if summary.mean_rgb_difference is None else f"{summary.mean_rgb_difference:.4f}"
    print(
        f"Render parity: {'PASS' if summary.passed else 'FAIL'} — {summary.frames} frames, "
        f"edge alpha difference {summary.mean_edge_difference:.4f} "
        f"(worst {summary.worst_edge_difference:.4f} at frame {summary.worst_frame}), "
        f"strong differences {100 * summary.max_strong_share:.3f}% max "
        f"({summary.max_strong_pixels} px), RGB {rgb}"
    )
    if summary.missing_in_a or summary.missing_in_b:
        print(f"  missing frames: A {summary.missing_in_a[:10]} B {summary.missing_in_b[:10]}")
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
