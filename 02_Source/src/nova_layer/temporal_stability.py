"""Reference-free, motion-compensated temporal stability of alpha sequences.

Raw frame-to-frame alpha differences mix real motion (a hair strand moving) with
flicker (the matte changing where the image did not). This tool removes motion first:

1. Optical flow is estimated between consecutive *source* frames.
2. The previous alpha is warped into the current frame along that flow.
3. The warp error |alpha_t - warp(alpha_t-1)| is measured only where the flow is
   trustworthy: forward/backward flow agree and the warped source matches the current
   source (occlusions and flow failures are excluded).
4. Only the matte's edge region is scored (pixels soft or changing in either frame,
   dilated), so large static interiors do not dilute the result.

Flow uses OpenCV's DIS optical flow when OpenCV is installed (``[pose]`` or ``[depth]``
extras). The scoring functions accept any flow and are usable without OpenCV.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.sequence_quality import SequenceQualityError, index_sequence, load_alpha

METRIC_VERSION = "nova.temporal_stability.v1"
FB_TOLERANCE = 1.0  # px, forward/backward flow consistency
PHOTO_TOLERANCE = 0.04  # 0..1 luminance difference after warping
EDGE_DILATION = 4  # px around soft or changing alpha
STRONG_CHANGE = 0.1

Flow = NDArray[np.float32]  # HxWx2, (dx, dy) mapping current-frame pixels to the other frame
FlowEstimator = Callable[[NDArray[np.float32], NDArray[np.float32]], Flow]


class TemporalStabilityError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PairStability:
    frame: int
    warp_error: float | None
    strong_change_share: float | None
    scored_pixels: int
    edge_pixels: int
    reliable_share: float
    raw_change: float | None


@dataclass(frozen=True, slots=True)
class StabilitySummary:
    pairs: int
    mean_warp_error: float | None
    worst_warp_error: float | None
    worst_frame: int | None
    mean_strong_change_share: float | None
    mean_raw_change: float | None
    mean_reliable_share: float


def luminance(rgb: NDArray[Any]) -> NDArray[np.float32]:
    data = np.asarray(rgb, dtype=np.float32)
    if data.max(initial=0.0) > 1.0:
        data = data / 255.0
    return (0.2126 * data[..., 0] + 0.7152 * data[..., 1] + 0.0722 * data[..., 2]).astype(
        np.float32
    )


def warp(image: NDArray[np.float32], flow: Flow) -> NDArray[np.float32]:
    """Sample ``image`` at x + flow (bilinear, edge clamped). Works without OpenCV."""
    height, width = image.shape[:2]
    ys, xs = np.indices((height, width), dtype=np.float32)
    sx = np.clip(xs + flow[..., 0], 0, width - 1)
    sy = np.clip(ys + flow[..., 1], 0, height - 1)
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (sx - x0).astype(np.float32)
    fy = (sy - y0).astype(np.float32)
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return np.asarray(top * (1 - fy) + bottom * fy, dtype=np.float32)


def _dilate(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    result = mask.copy()
    for _ in range(radius):
        grown = result.copy()
        grown[1:, :] |= result[:-1, :]
        grown[:-1, :] |= result[1:, :]
        grown[:, 1:] |= result[:, :-1]
        grown[:, :-1] |= result[:, 1:]
        result = grown
    return result


def score_pair(
    frame: int,
    alpha_prev: NDArray[np.float32],
    alpha_curr: NDArray[np.float32],
    luma_prev: NDArray[np.float32],
    luma_curr: NDArray[np.float32],
    flow_curr_to_prev: Flow,
    flow_prev_to_curr: Flow,
) -> PairStability:
    """Motion-compensated alpha change for one consecutive frame pair."""
    if alpha_prev.shape != alpha_curr.shape or luma_curr.shape != alpha_curr.shape:
        raise TemporalStabilityError(f"Frame {frame}: alpha and source sizes differ.")
    warped_alpha = warp(alpha_prev, flow_curr_to_prev)
    warped_luma = warp(luma_prev, flow_curr_to_prev)
    round_trip = flow_curr_to_prev + warp(flow_prev_to_curr, flow_curr_to_prev)
    consistent = np.hypot(round_trip[..., 0], round_trip[..., 1]) <= FB_TOLERANCE
    photometric = np.abs(warped_luma - luma_curr) <= PHOTO_TOLERANCE
    reliable = consistent & photometric
    soft = ((alpha_curr > 0.01) & (alpha_curr < 0.99)) | ((alpha_prev > 0.01) & (alpha_prev < 0.99))
    changed = np.abs(alpha_curr - alpha_prev) > 0.01
    edge = _dilate(soft | changed, EDGE_DILATION)
    scored = edge & reliable
    raw = np.abs(alpha_curr - alpha_prev)[edge]
    if not scored.any():
        return PairStability(frame, None, None, 0, int(edge.sum()), 0.0,
                             float(raw.mean()) if raw.size else None)
    error = np.abs(alpha_curr - warped_alpha)[scored]
    return PairStability(
        frame=frame,
        warp_error=float(error.mean()),
        strong_change_share=float((error > STRONG_CHANGE).mean()),
        scored_pixels=int(scored.sum()),
        edge_pixels=int(edge.sum()),
        reliable_share=float(scored.sum() / max(1, edge.sum())),
        raw_change=float(raw.mean()) if raw.size else None,
    )


def opencv_dis_flow() -> FlowEstimator:
    try:
        import cv2  # type: ignore[import-untyped,unused-ignore]
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise TemporalStabilityError(
            "Optical flow needs OpenCV; install the [depth] or [pose] extra."
        ) from exc
    dis = cv2.DISOpticalFlow_create(  # type: ignore[attr-defined,unused-ignore]
        cv2.DISOPTICAL_FLOW_PRESET_MEDIUM  # type: ignore[attr-defined,unused-ignore]
    )

    def estimate(curr: NDArray[np.float32], other: NDArray[np.float32]) -> Flow:
        a = np.clip(curr * 255.0, 0, 255).astype(np.uint8)
        b = np.clip(other * 255.0, 0, 255).astype(np.uint8)
        return np.asarray(dis.calc(a, b, None), dtype=np.float32)

    return estimate


def opencv_farneback_flow() -> FlowEstimator:
    """Dense Farneback flow: an estimator independent of DIS, used for cross-checking."""
    try:
        import cv2  # type: ignore[import-untyped,unused-ignore]
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise TemporalStabilityError(
            "Optical flow needs OpenCV; install the [depth] or [pose] extra."
        ) from exc

    def estimate(curr: NDArray[np.float32], other: NDArray[np.float32]) -> Flow:
        a = np.clip(curr * 255.0, 0, 255).astype(np.uint8)
        b = np.clip(other * 255.0, 0, 255).astype(np.uint8)
        # OpenCV's stubs (Mac) reject flow=None although the runtime accepts it; call
        # through Any so the check passes with and without the stubs installed.
        farneback: Any = cv2.calcOpticalFlowFarneback
        flow = farneback(a, b, None, 0.5, 4, 21, 5, 7, 1.5, 0)
        return np.asarray(flow, dtype=np.float32)

    return estimate


FLOW_METHODS: dict[str, Callable[[], FlowEstimator]] = {
    "dis": opencv_dis_flow,
    "farneback": opencv_farneback_flow,
}


def summarize(pairs: Sequence[PairStability]) -> StabilitySummary:
    scored = [p for p in pairs if p.warp_error is not None]
    raw = [p.raw_change for p in pairs if p.raw_change is not None]
    worst = max(scored, key=lambda p: p.warp_error or 0.0) if scored else None
    return StabilitySummary(
        pairs=len(pairs),
        mean_warp_error=float(np.mean([p.warp_error for p in scored])) if scored else None,
        worst_warp_error=None if worst is None else worst.warp_error,
        worst_frame=None if worst is None else worst.frame,
        mean_strong_change_share=(
            float(np.mean([p.strong_change_share for p in scored])) if scored else None
        ),
        mean_raw_change=float(np.mean(raw)) if raw else None,
        mean_reliable_share=float(np.mean([p.reliable_share for p in pairs])) if pairs else 0.0,
    )


def _load_luma(path: Path) -> NDArray[np.float32]:
    with Image.open(path) as image:
        return luminance(np.asarray(image.convert("RGB")))


def evaluate_directories(
    source_dir: Path,
    alpha_dir: Path,
    *,
    flow: FlowEstimator | None = None,
    first_frame: int | None = None,
    last_frame: int | None = None,
) -> tuple[list[PairStability], StabilitySummary]:
    sources = index_sequence(source_dir)
    alphas = index_sequence(alpha_dir)
    numbers = [
        n for n in sorted(alphas)
        if (first_frame is None or n >= first_frame) and (last_frame is None or n <= last_frame)
    ]
    missing = [n for n in numbers if n not in sources]
    if missing:
        raise TemporalStabilityError(f"Source frames missing for alpha frames: {missing[:10]}")
    if len(numbers) < 2:
        raise TemporalStabilityError("At least two consecutive alpha frames are required.")
    estimate = flow or opencv_dis_flow()
    pairs: list[PairStability] = []
    prev_n = numbers[0]
    prev_alpha, prev_luma = load_alpha(alphas[prev_n]), _load_luma(sources[prev_n])
    for n in numbers[1:]:
        alpha, luma = load_alpha(alphas[n]), _load_luma(sources[n])
        if n == prev_n + 1:
            pairs.append(score_pair(
                n, prev_alpha, alpha, prev_luma, luma,
                estimate(luma, prev_luma), estimate(prev_luma, luma),
            ))
        prev_n, prev_alpha, prev_luma = n, alpha, luma
    return pairs, summarize(pairs)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Motion-compensated (optical-flow) flicker of an alpha sequence."
    )
    parser.add_argument("--source", type=Path, required=True, help="Numbered source PNGs")
    parser.add_argument("--alpha", type=Path, required=True,
                        help="Numbered alpha PNGs (RGBA, grayscale or 16-bit)")
    parser.add_argument("--suite", default=None)
    parser.add_argument("--flow", choices=sorted(FLOW_METHODS), default="dis",
                        help="Optical flow estimator (use a different one than any "
                             "flow-based processing being evaluated)")
    parser.add_argument("--first-frame", type=int)
    parser.add_argument("--last-frame", type=int)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[3] / "06_Test" / "reports",
    )
    args = parser.parse_args(argv)
    try:
        pairs, summary = evaluate_directories(
            args.source, args.alpha, flow=FLOW_METHODS[args.flow](),
            first_frame=args.first_frame, last_frame=args.last_frame,
        )
    except (TemporalStabilityError, SequenceQualityError) as error:
        print(f"Temporal stability: ERROR — {error}")
        return 2
    suite = args.suite or args.alpha.resolve().name
    stem = "temporal_stability_" + "".join(c if c.isalnum() or c in "-_" else "_" for c in suite)
    args.output.mkdir(parents=True, exist_ok=True)
    json_path = args.output / f"{stem}_latest.json"
    csv_path = args.output / f"{stem}_latest_pairs.csv"
    json_path.write_text(json.dumps({
        "schema": METRIC_VERSION, "suite": suite, "generated_at": datetime.now(UTC).isoformat(),
        "source": str(args.source), "alpha": str(args.alpha),
        "settings": {"flow": f"opencv_{args.flow}", "fb_tolerance_px": FB_TOLERANCE,
                     "photometric_tolerance": PHOTO_TOLERANCE, "edge_dilation_px": EDGE_DILATION,
                     "strong_change": STRONG_CHANGE},
        "summary": asdict(summary), "pairs": [asdict(p) for p in pairs],
    }, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(PairStability.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(p) for p in pairs)
    strong = summary.mean_strong_change_share
    strong_pct = None if strong is None else 100 * strong
    print(
        f"Temporal stability ({suite}): {summary.pairs} pairs, "
        f"motion-compensated flicker {_fmt(summary.mean_warp_error)} "
        f"(worst {_fmt(summary.worst_warp_error)} at frame {summary.worst_frame}), "
        f"strong changes {_fmt(strong_pct, 2)}%, "
        f"raw change {_fmt(summary.mean_raw_change)}, "
        f"reliable flow {100 * summary.mean_reliable_share:.0f}% of edge pixels"
    )
    print(json_path)
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
