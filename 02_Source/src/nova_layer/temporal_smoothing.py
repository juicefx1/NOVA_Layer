"""Motion-compensated temporal smoothing of alpha sequences (flicker reduction).

Each frame's alpha is blended with its neighbours' alphas *warped along optical flow*
into the current frame, so real motion (a hair strand moving) is followed rather than
smeared. The blend is gated per pixel, so genuine changes are preserved:

* reliability - forward/backward flow agree and the warped source matches the current
  source (occlusions, disocclusions and flow failures get no blending);
* similarity - a neighbour only contributes where its warped alpha is close to the
  current alpha (``exp(-(d / tau)^2)``); large differences are treated as real change.

The filter is symmetric (previous and next frame) and non-recursive, so it does not
lag or accumulate trails, and each output stays within ``strength`` of the per-frame
alpha range spanned by its neighbours.

Evaluate the result with ``nova-temporal-stability --flow farneback`` (a flow estimator
independent of the DIS flow used here), and inspect moving edges for ghosting.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.sequence_quality import SequenceQualityError, index_sequence, load_alpha
from nova_layer.temporal_stability import (
    FB_TOLERANCE,
    FLOW_METHODS,
    PHOTO_TOLERANCE,
    Flow,
    FlowEstimator,
    TemporalStabilityError,
    luminance,
    warp,
)

ALGORITHM_ID = "motion_compensated_alpha_smoothing_v1"
DEFAULT_STRENGTH = 0.5
DEFAULT_TAU = 0.12
# Render presets (recipe ``temporal_smoothing``): name -> (strength, tau).
SMOOTHING_PRESETS: dict[str, tuple[float, float]] = {
    "standard": (DEFAULT_STRENGTH, DEFAULT_TAU),
    "strong": (0.8, 0.3),
}
WEIGHT_BLUR_RADIUS = 4  # px; smooths the reliability gate so blending has no patch edges


@dataclass(frozen=True)
class FrameSmoothing:
    frame: int
    neighbours: int
    blended_share: float  # share of pixels receiving any neighbour weight > 0.05
    mean_abs_change: float  # mean |smoothed - original| over soft/changed pixels
    max_abs_change: float


def neighbour_weight(
    alpha_curr: NDArray[np.float32],
    luma_curr: NDArray[np.float32],
    alpha_other: NDArray[np.float32],
    luma_other: NDArray[np.float32],
    flow_curr_to_other: Flow,
    flow_other_to_curr: Flow,
    *,
    strength: float = DEFAULT_STRENGTH,
    tau: float = DEFAULT_TAU,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Warped neighbour alpha and its per-pixel blend weight (0..strength)."""
    warped_alpha = warp(alpha_other, flow_curr_to_other)
    warped_luma = warp(luma_other, flow_curr_to_other)
    round_trip = flow_curr_to_other + warp(flow_other_to_curr, flow_curr_to_other)
    fb_error = np.hypot(round_trip[..., 0], round_trip[..., 1]) / FB_TOLERANCE
    photo_error = np.abs(warped_luma - luma_curr) / PHOTO_TOLERANCE
    # Soft, spatially smoothed reliability: hard thresholds leave visible patch
    # boundaries in the blended matte. Similarity stays per pixel: blurring it would let
    # weight leak across hard edges and move them.
    reliability = box_blur(np.exp(-np.square(fb_error) - np.square(photo_error)),
                           WEIGHT_BLUR_RADIUS)
    similarity = np.exp(-np.square((warped_alpha - alpha_curr) / tau))
    weight = reliability * similarity
    return warped_alpha, (strength * weight).astype(np.float32)


def box_blur(image: NDArray[np.floating], radius: int, passes: int = 2) -> NDArray[np.float32]:
    """Separable box blur (``passes`` = 2 approximates a Gaussian), edge-clamped."""
    out = np.asarray(image, dtype=np.float32)
    if radius <= 0:
        return out
    size = 2 * radius + 1
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (radius + 1, radius)
            padded = np.pad(out, pad, mode="edge")
            csum = np.cumsum(padded, axis=axis, dtype=np.float64)
            hi = np.take(csum, np.arange(size, csum.shape[axis]), axis=axis)
            lo = np.take(csum, np.arange(0, csum.shape[axis] - size), axis=axis)
            out = ((hi - lo) / size).astype(np.float32)
    return out


def smooth_frame(
    alpha: NDArray[np.float32],
    contributions: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
) -> NDArray[np.float32]:
    """Normalised blend of the current alpha (weight 1) with weighted warped neighbours."""
    total = np.ones_like(alpha)
    acc = alpha.astype(np.float32).copy()
    for warped, weight in contributions:
        acc += weight * warped
        total += weight
    blended: NDArray[np.float32] = np.clip(acc / total, 0.0, 1.0).astype(np.float32)
    return blended


def _write_alpha(template: Path, alpha: NDArray[np.float32], destination: Path) -> None:
    with Image.open(template) as image:
        if image.mode in {"RGBA", "LA"}:
            rgba = np.asarray(image.convert("RGBA")).copy()
            rgba[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
            Image.fromarray(rgba, "RGBA").save(destination)
            return
    Image.fromarray(np.round(alpha * 65535.0).astype(np.uint16)).save(destination)


@dataclass
class _Pending:
    key: int
    luma: NDArray[np.float32]
    alpha: NDArray[np.float32]


class StreamingAlphaSmoother:
    """Frame-by-frame smoothing with a one-frame delay, for render pipelines.

    ``push`` a consecutive frame (source RGB + its per-frame alpha) and receive the
    smoothed alpha of the *previous* frame, once its next neighbour is known; ``finish``
    releases the last frame. Neighbours always contribute their unsmoothed alpha, so the
    result equals the directory tool's. At most three frames are held in memory.
    """

    def __init__(
        self,
        *,
        strength: float = DEFAULT_STRENGTH,
        tau: float = DEFAULT_TAU,
        flow: FlowEstimator | None = None,
    ) -> None:
        if not 0.0 <= strength <= 1.0:
            raise TemporalStabilityError("strength must be within 0..1.")
        if tau <= 0.0:
            raise TemporalStabilityError("tau must be positive.")
        self.strength = strength
        self.tau = tau
        self._estimate = flow or FLOW_METHODS["dis"]()
        self._window: list[_Pending] = []
        self._flows: dict[tuple[int, int], Flow] = {}
        self.stats: list[FrameSmoothing] = []

    def push(
        self, key: int, source_rgb: NDArray[np.uint8], alpha: NDArray[np.float32]
    ) -> list[tuple[int, NDArray[np.float32]]]:
        luma = luminance(source_rgb)
        alpha = np.asarray(alpha, dtype=np.float32)
        if luma.shape != alpha.shape:
            raise TemporalStabilityError(f"Frame {key}: alpha and source sizes differ.")
        if self._window:
            last = self._window[-1]
            if last.alpha.shape != alpha.shape:
                raise TemporalStabilityError(f"Frame {key}: size differs from frame {last.key}.")
            if key != last.key + 1:
                raise TemporalStabilityError(
                    f"Frame {key} does not follow frame {last.key}; call finish() at gaps."
                )
            self._flows[(last.key, key)] = self._estimate(last.luma, luma)
            self._flows[(key, last.key)] = self._estimate(luma, last.luma)
        self._window.append(_Pending(key, luma, alpha))
        if len(self._window) < 2:
            return []
        released = self._release(len(self._window) - 2)
        if len(self._window) == 3:
            dropped = self._window.pop(0)
            for pair in [k for k in self._flows if dropped.key in k]:
                del self._flows[pair]
        return [released]

    def finish(self) -> list[tuple[int, NDArray[np.float32]]]:
        released = [self._release(len(self._window) - 1)] if self._window else []
        self._window.clear()
        self._flows.clear()
        return released

    def _release(self, index: int) -> tuple[int, NDArray[np.float32]]:
        frame = self._window[index]
        contributions = []
        for other_index in (index - 1, index + 1):
            if not 0 <= other_index < len(self._window):
                continue
            other = self._window[other_index]
            contributions.append(neighbour_weight(
                frame.alpha, frame.luma, other.alpha, other.luma,
                self._flows[(frame.key, other.key)], self._flows[(other.key, frame.key)],
                strength=self.strength, tau=self.tau,
            ))
        smoothed = smooth_frame(frame.alpha, contributions)
        self.stats.append(_frame_stats(frame.key, frame.alpha, smoothed, contributions))
        return frame.key, smoothed


def _frame_stats(
    key: int,
    alpha: NDArray[np.float32],
    smoothed: NDArray[np.float32],
    contributions: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
) -> FrameSmoothing:
    change = np.abs(smoothed - alpha)
    soft = ((alpha > 0.01) & (alpha < 0.99)) | (change > 0.004)
    weight_sum = np.zeros_like(alpha)
    for _, weight in contributions:
        weight_sum += weight
    return FrameSmoothing(
        frame=key,
        neighbours=len(contributions),
        blended_share=float((weight_sum > 0.05).mean()),
        mean_abs_change=float(change[soft].mean()) if soft.any() else 0.0,
        max_abs_change=float(change.max()),
    )


def summarize_stats(stats: Sequence[FrameSmoothing]) -> dict[str, float | int]:
    return {
        "frames": len(stats),
        "mean_edge_change": float(np.mean([f.mean_abs_change for f in stats])) if stats else 0.0,
        "max_change": max((f.max_abs_change for f in stats), default=0.0),
    }


def smooth_directories(
    source_dir: Path,
    alpha_dir: Path,
    output_dir: Path,
    *,
    flow: FlowEstimator | None = None,
    strength: float = DEFAULT_STRENGTH,
    tau: float = DEFAULT_TAU,
    first_frame: int | None = None,
    last_frame: int | None = None,
) -> list[FrameSmoothing]:
    """Smooth frames in [first_frame, last_frame]; neighbours outside the range are read
    (but not written), so a long sequence can be processed in independent chunks."""
    smoother = StreamingAlphaSmoother(strength=strength, tau=tau, flow=flow)
    sources = index_sequence(source_dir)
    alphas = index_sequence(alpha_dir)
    numbers = sorted(
        n for n in alphas
        if (first_frame is None or n >= first_frame) and (last_frame is None or n <= last_frame)
    )
    if not numbers:
        raise TemporalStabilityError("No alpha frames in the requested range.")
    missing = [n for n in numbers if n not in sources]
    if missing:
        raise TemporalStabilityError(f"Source frames missing for alpha frames: {missing[:10]}")
    wanted = set(numbers)
    feed = [n for n in (numbers[0] - 1, numbers[-1] + 1) if n in alphas and n in sources]
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[FrameSmoothing] = []

    def write(released: list[tuple[int, NDArray[np.float32]]]) -> None:
        for key, smoothed in released:
            if key in wanted:
                _write_alpha(alphas[key], smoothed, output_dir / alphas[key].name)
                results.append(next(f for f in reversed(smoother.stats) if f.frame == key))

    previous: int | None = None
    for n in sorted(wanted | set(feed)):
        if previous is not None and n != previous + 1:
            write(smoother.finish())
        with Image.open(sources[n]) as image:
            rgb = np.asarray(image.convert("RGB"))
        write(smoother.push(n, rgb, load_alpha(alphas[n])))
        previous = n
    write(smoother.finish())
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reduce alpha flicker by blending flow-warped neighbouring mattes."
    )
    parser.add_argument("--source", type=Path, required=True, help="Numbered source PNGs")
    parser.add_argument("--alpha", type=Path, required=True,
                        help="Numbered alpha PNGs (RGBA, grayscale or 16-bit)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory for smoothed frames (same file names)")
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH,
                        help="Maximum weight of each neighbour (0 = off, default 0.5)")
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU,
                        help="Alpha difference treated as real change (default 0.12)")
    parser.add_argument("--flow", choices=sorted(FLOW_METHODS), default="dis")
    parser.add_argument("--first-frame", type=int)
    parser.add_argument("--last-frame", type=int)
    args = parser.parse_args(argv)
    try:
        frames = smooth_directories(
            args.source, args.alpha, args.output, flow=FLOW_METHODS[args.flow](),
            strength=args.strength, tau=args.tau,
            first_frame=args.first_frame, last_frame=args.last_frame,
        )
    except (TemporalStabilityError, SequenceQualityError) as error:
        print(f"Temporal smoothing: ERROR — {error}")
        return 2
    span = f"{frames[0].frame}-{frames[-1].frame}"
    report = args.output / f"temporal_smoothing_{span}.json"
    report.write_text(json.dumps({
        "algorithm": ALGORITHM_ID, "generated_at": datetime.now(UTC).isoformat(),
        "source": str(args.source), "alpha": str(args.alpha),
        "settings": {"strength": args.strength, "tau": args.tau, "flow": f"opencv_{args.flow}",
                     "fb_tolerance_px": FB_TOLERANCE, "photometric_tolerance": PHOTO_TOLERANCE},
        "frames": [asdict(f) for f in frames],
    }, indent=2) + "\n", encoding="utf-8")
    summary = summarize_stats(frames)
    print(f"Temporal smoothing: {len(frames)} frames ({span}), "
          f"mean edge change {summary['mean_edge_change']:.4f}, "
          f"max change {summary['max_change']:.3f}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
