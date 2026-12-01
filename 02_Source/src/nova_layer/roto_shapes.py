"""Mask sequence -> animated Bezier roto shape for Nuke (``nova-roto-shapes``).

Few points, placed like a roto artist would: one at every corner (the outline turns by more than
``corner_degrees``), then one more only where a segment cannot follow the outline within
``tolerance`` px. Between points the curve is shaped by least-squares fitted tangent handles, not by
extra points, so the shape stays easy to edit. The point count is fixed on the first frame and kept:
- outline: the mask's largest outer contour; pieces touching the same frame edge are joined outside
  the frame (off-screen points), so a person cut by the edge stays one shape;
- each later frame: the outline is aligned to the previous one, corner points snap to the sharpest
  turn nearby, every point slides along the outline to where its segments fit best (order kept),
  and the handles are refitted;
- optional temporal smoothing (Gaussian, ``sigma`` frames) and key reduction (``key_tolerance``).
Output JSON (``nova_roto_shapes_v1``) is in Nuke coordinates (pixels, origin bottom-left, tangents
as offsets); ``host/nuke_plugin/nova_roto.py`` builds the Roto node. Holes are not shapes yet.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FORMAT_ID = "nova_roto_shapes_v1"
ALGORITHM = "nova_mask_to_bezier_v2"  # v2: fewest points (corners + fit), fitted handles
EDGE_PAD = 24
DENSE_SAMPLES = 4096

FloatArray = NDArray[np.float64]


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "nova-roto-shapes needs OpenCV (pip install opencv-contrib-python)"
        ) from exc
    return cv2


def mask_outline(mask: NDArray[Any], smooth: float = 2.0) -> FloatArray | None:
    """Largest outer outline (N x 2, image x/y, counter-clockwise on screen), or None if empty."""
    cv2 = _cv2()
    m = np.asarray(mask) > 0
    if smooth > 0:
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), smooth) > 0.5
    h, w = m.shape
    pad = EDGE_PAD
    padded = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    padded[pad:pad + h, pad:pad + w] = m
    bands = (
        (m[0], padded[:pad + 1, pad:pad + w]),
        (m[-1], padded[pad + h - 1:, pad:pad + w]),
        (m[:, 0], padded[pad:pad + h, :pad + 1].T),
        (m[:, -1], padded[pad:pad + h, pad + w - 1:].T),
    )
    for edge, band in bands:
        hit = np.nonzero(edge)[0]
        if len(hit):
            band[:, hit[0]:hit[-1] + 1] = 1
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if len(best) < 8:
        return None
    outline = best[:, 0, :].astype(np.float64) - pad
    if _signed_area(outline) < 0:
        outline = outline[::-1]
    return np.ascontiguousarray(outline)


def _signed_area(points: FloatArray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def resample(outline: FloatArray, count: int) -> FloatArray:
    closed = np.vstack([outline, outline[:1]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(lengths)])
    t = np.linspace(0.0, s[-1], count, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def _align(dense: FloatArray, previous: FloatArray) -> FloatArray:
    """Cyclic shift of ``dense`` that best matches ``previous`` (same sample count)."""
    n = len(dense)
    step = max(1, n // 256)

    def cost(k: int) -> float:
        return float(np.mean(np.sum((np.roll(dense, -k, 0)[::8] - previous[::8]) ** 2, axis=1)))

    best = min(range(0, n, step), key=cost)
    best = min(range(best - step, best + step + 1), key=cost)
    return np.roll(dense, -best, axis=0)


def turning_angles(dense: FloatArray, window: int) -> FloatArray:
    """Turning angle (degrees, 0 = straight) at every sample, over +/- window samples."""
    back = dense - np.roll(dense, window, axis=0)
    ahead = np.roll(dense, -window, axis=0) - dense
    cross = back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0]
    dot = np.sum(back * ahead, axis=1)
    return np.abs(np.degrees(np.arctan2(cross, dot)))


def find_corners(dense: FloatArray, corner_degrees: float, window: int) -> list[int]:
    """Samples where the outline turns by more than corner_degrees (local maxima)."""
    angle = turning_angles(dense, window)
    n = len(dense)
    corners: list[int] = []
    for i in np.argsort(-angle):
        if angle[i] < corner_degrees:
            break
        if all(min(abs(int(i) - c), n - abs(int(i) - c)) > window for c in corners):
            corners.append(int(i))
    return sorted(corners)


def _segment(dense: FloatArray, a: int, b: int) -> FloatArray:
    return dense[a:b + 1] if b > a else np.vstack([dense[a:], dense[:b + 1]])


def fit_segment(samples: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Least-squares cubic Bezier through the end samples: (c1, c2, max error px)."""
    p0, p3 = samples[0], samples[-1]
    d = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    total = d.sum()
    if len(samples) < 4 or total <= 1e-9:
        return p0 + (p3 - p0) / 3, p0 + 2 * (p3 - p0) / 3, 0.0
    t = np.concatenate([[0.0], np.cumsum(d)]) / total
    b0, b1, b2, b3 = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
    rhs = samples - np.outer(b0, p0) - np.outer(b3, p3)
    system = np.stack([b1, b2], axis=1)
    solution, *_ = np.linalg.lstsq(system, rhs, rcond=None)
    c1, c2 = solution[0], solution[1]
    curve = np.outer(b0, p0) + np.outer(b1, c1) + np.outer(b2, c2) + np.outer(b3, p3)
    return c1, c2, float(np.max(np.linalg.norm(curve - samples, axis=1)))


def fit_outline(dense: FloatArray, anchors: Sequence[int]) -> tuple[FloatArray, float]:
    """Per anchor [x, y, left_dx, left_dy, right_dx, right_dy] (tangents as offsets) + max error."""
    count = len(anchors)
    out = np.zeros((count, 6))
    worst = 0.0
    for i, a in enumerate(anchors):
        out[i, :2] = dense[a]
    for i, a in enumerate(anchors):
        b = anchors[(i + 1) % count]
        c1, c2, err = fit_segment(_segment(dense, a, b))
        worst = max(worst, err)
        out[i, 4:6] = c1 - dense[a]
        out[(i + 1) % count, 2:4] = c2 - dense[b]
    return out, worst


def choose_anchors(
    dense: FloatArray,
    *,
    corner_degrees: float,
    tolerance: float,
    min_points: int,
    max_points: int,
) -> list[int]:
    """Fewest anchors: corners first, then a point where a segment misses the outline the most,
    until every segment fits within tolerance px (or max_points is reached)."""
    n = len(dense)
    window = max(6, n // 100)
    anchors = find_corners(dense, corner_degrees, window)[:max_points]
    if len(anchors) < min_points:
        extra = [int(i) for i in np.linspace(0, n, min_points, endpoint=False)]
        anchors = sorted(set(anchors) | {e for e in extra if all(
            min(abs(e - a), n - abs(e - a)) > window for a in anchors)})[:max(min_points, 3)]
    while len(anchors) < max_points:
        worst_err, worst_at = 0.0, None
        for i, a in enumerate(anchors):
            b = anchors[(i + 1) % len(anchors)]
            seg = _segment(dense, a, b)
            if len(seg) < 2 * window:
                continue
            c1, c2, err = fit_segment(seg)
            if err > worst_err:
                t = np.linspace(0, 1, len(seg))[:, None]
                curve = ((1 - t) ** 3 * seg[0] + 3 * (1 - t) ** 2 * t * c1
                         + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * seg[-1])
                k = int(np.argmax(np.linalg.norm(curve - seg, axis=1)))
                worst_err, worst_at = err, (a + k) % n
        if worst_at is None or worst_err <= tolerance:
            break
        anchors = sorted(set(anchors) | {worst_at})
    return anchors


def _snap(dense: FloatArray, anchors: Sequence[int], corners: Sequence[bool],
          window: int) -> list[int]:
    """Move corner anchors to the sharpest turn nearby so corners stay on corners."""
    angle = turning_angles(dense, window)
    n = len(dense)
    out = []
    for a, is_corner in zip(anchors, corners, strict=True):
        if not is_corner:
            out.append(a)
            continue
        near = [(a + k) % n for k in range(-window, window + 1)]
        out.append(max(near, key=lambda i: angle[i]))
    order = np.argsort([(o - out[0]) % n for o in out])
    return out if list(order) == list(range(len(out))) else list(anchors)


def slide_anchors(
    dense: FloatArray,
    anchors: Sequence[int],
    fixed: Sequence[bool],
    *,
    reach: int = 48,
    step: int = 8,
    rounds: int = 3,
    stick: float = 0.0,
) -> list[int]:
    """Slide each free point along the outline (keeping order) to where its two segments fit best.

    The subject changes shape over the shot, so the place on the outline where a point is needed
    moves; sliding keeps the point count and lets the handles follow the outline again."""
    n = len(dense)
    out = list(anchors)
    count = len(out)

    def error(a: int, b: int) -> float:
        return fit_segment(_segment(dense, a, b))[2]

    for _ in range(rounds):
        moved = False
        for i in range(count):
            if fixed[i]:
                continue
            lo, hi = out[i - 1], out[(i + 1) % count]

            start = out[i]

            def cost(x: int, lo: int = lo, hi: int = hi, start: int = start) -> float:
                moved_by = min((x - start) % n, (start - x) % n)
                return max(error(lo, x), error(x, hi)) + stick * moved_by

            best, best_cost = out[i], cost(out[i])
            for shift in range(-reach, reach + 1, step):
                x = (out[i] + shift) % n
                if not 0 < (x - lo) % n < (hi - lo) % n:
                    continue
                c = cost(x)
                if c < best_cost - 0.05:
                    best, best_cost = x, c
            if best != out[i]:
                out[i] = best
                moved = True
        if not moved:
            break
    return out


@dataclass
class RotoShapeTrack:
    """Per frame: anchors x [x, y, left_dx, left_dy, right_dx, right_dy] in image coordinates."""

    keys: dict[int, FloatArray]
    points: int
    first_frame: int
    settings: dict[str, float | int] = field(default_factory=dict)
    max_error: float = 0.0


def track_outline(
    masks: Mapping[int, NDArray[Any]],
    *,
    corner_degrees: float = 40.0,
    tolerance: float = 3.0,
    min_points: int = 4,
    max_points: int = 40,
    sigma: float = 1.0,
    stick: float = 0.05,
) -> RotoShapeTrack:
    """Fewest Bezier points per the first frame (corners + where the curve needs one), kept for
    every frame of ``masks`` and refitted there."""
    anchors: list[int] | None = None
    corners: list[bool] = []
    previous: FloatArray | None = None
    keys: dict[int, FloatArray] = {}
    first, worst = -1, 0.0
    window = max(6, DENSE_SAMPLES // 100)
    use: list[int] = []
    for frame in sorted(masks):
        outline = mask_outline(masks[frame])
        if outline is None:
            continue
        dense = resample(outline, DENSE_SAMPLES)
        if previous is None or anchors is None:
            anchors = choose_anchors(dense, corner_degrees=corner_degrees, tolerance=tolerance,
                                     min_points=min_points, max_points=max_points)
            found = set(find_corners(dense, corner_degrees, window))
            corners = [a in found for a in anchors]
            first = frame
            use = list(anchors)
        else:
            dense = _align(dense, previous)
            use = _snap(dense, use, corners, window // 2)
            use = slide_anchors(dense, use, [False] * len(use), stick=stick)
        previous = dense
        keys[frame], err = fit_outline(dense, use)
        worst = max(worst, err)
    if not keys or anchors is None:
        raise ValueError("no frame has a mask outline")
    frames = sorted(keys)
    stack = np.stack([keys[f] for f in frames])
    if sigma > 0 and len(frames) > 2:
        stack = _smooth_time(stack, sigma)
    return RotoShapeTrack(
        keys={f: stack[i] for i, f in enumerate(frames)},
        points=len(anchors),
        first_frame=first,
        settings={"corner_degrees": corner_degrees, "tolerance": tolerance,
                  "min_points": min_points, "max_points": max_points, "sigma": sigma,
                  "stick": stick},
        max_error=worst,
    )


def _smooth_time(stack: FloatArray, sigma: float) -> FloatArray:
    radius = max(1, int(round(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    head, tail = np.repeat(stack[:1], radius, 0), np.repeat(stack[-1:], radius, 0)
    padded = np.concatenate([head, stack, tail])
    out = np.zeros_like(stack)
    for offset, weight in enumerate(kernel):
        out += weight * padded[offset:offset + len(stack)]
    return out


def reduce_keys(keys: Mapping[int, FloatArray], tolerance: float) -> dict[int, FloatArray]:
    """Drop keys that linear interpolation between kept neighbours reproduces within tolerance px.
    The first and last frame are always kept."""
    frames = sorted(keys)
    if tolerance <= 0 or len(frames) < 3:
        return {f: keys[f] for f in frames}
    kept = [frames[0]]
    anchor = 0
    for end in range(2, len(frames)):
        a, b = frames[anchor], frames[end]
        for mid in range(anchor + 1, end):
            t = (frames[mid] - a) / (b - a)
            guess = (1 - t) * keys[a] + t * keys[b]
            diff = (guess - keys[frames[mid]]).reshape(len(guess), -1, 2)
            if np.max(np.linalg.norm(diff, axis=2)) > tolerance:
                kept.append(frames[end - 1])
                anchor = end - 1
                break
    kept.append(frames[-1])
    return {f: keys[f] for f in sorted(set(kept))}


def rasterize(key: FloatArray, shape: tuple[int, int], samples: int = 16) -> NDArray[np.bool_]:
    """Filled Bezier shape (image coordinates) from one key (anchors x 6) as a boolean mask."""
    cv2 = _cv2()
    key = np.asarray(key, np.float64)
    points, left, right = key[:, :2], key[:, 2:4], key[:, 4:6]
    u = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    n = len(points)
    curve = []
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        c1, c2 = a + right[i], b + left[(i + 1) % n]
        curve.append((1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * c1
                     + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * b)
    filled = np.zeros(shape, np.uint8)
    cv2.fillPoly(filled, [np.round(np.vstack(curve)).astype(np.int32)], 1)
    return filled.astype(bool)


def to_document(
    track: RotoShapeTrack,
    *,
    width: int,
    height: int,
    name: str = "nova_outline",
    keys: Mapping[int, FloatArray] | None = None,
    frame_offset: int = 0,
    source: str = "",
) -> dict[str, Any]:
    """JSON in Nuke coordinates: per key and point [x, y, lt_x, lt_y, rt_x, rt_y]."""
    use = track.keys if keys is None else keys
    out: dict[str, list[list[float]]] = {}
    for frame in sorted(use):
        out[str(frame + frame_offset)] = [
            [round(float(x), 3), round(float(height - y), 3), round(float(lx), 3),
             round(float(-ly), 3), round(float(rx), 3), round(float(-ry), 3)]
            for x, y, lx, ly, rx, ry in np.asarray(use[frame], np.float64)
        ]
    return {
        "format": FORMAT_ID,
        "algorithm": ALGORITHM,
        "width": width,
        "height": height,
        "coordinates": "nuke: pixels, origin bottom-left; tangents are offsets from the point",
        "source": source,
        "settings": dict(track.settings),
        "max_fit_error_px": round(track.max_error, 2),
        "shapes": [{"name": name, "points": track.points, "keys": out}],
    }


def _index(folder: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for path in sorted(folder.glob("*.png")):
        numbers = re.findall(r"\d+", path.stem)
        if numbers:
            found[int(numbers[-1])] = path
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nova-roto-shapes",
        description="Turn a mask PNG sequence into an animated Bezier roto shape for Nuke (JSON).",
    )
    parser.add_argument("masks", type=Path, help="folder of mask PNGs (white = subject), numbered")
    parser.add_argument("output", type=Path, help="JSON file for the Nuke plug-in")
    parser.add_argument("--corner-degrees", type=float, default=40.0,
                        help="a turn sharper than this gets a point (default 40)")
    parser.add_argument("--tolerance", type=float, default=3.0,
                        help="max distance in px between curve and outline before adding a point")
    parser.add_argument("--min-points", type=int, default=4)
    parser.add_argument("--max-points", type=int, default=40)
    parser.add_argument("--sigma", type=float, default=1.0, help="temporal smoothing in frames")
    parser.add_argument("--key-tolerance", type=float, default=0.0,
                        help="drop keys reproduced within this many px (0 = key every frame)")
    parser.add_argument("--frame-offset", type=int, default=0,
                        help="added to the file numbers to give Nuke frame numbers")
    parser.add_argument("--name", default="nova_outline")
    parser.add_argument("--frames", type=Path,
                        help="the plate frames (numbered like the masks): burned-in shot info "
                             "boxes found there are removed from the masks before fitting")
    args = parser.parse_args(argv)
    from PIL import Image

    files = _index(args.masks)
    if not files:
        parser.error(f"no numbered PNG files in {args.masks}")
    masks = {n: np.asarray(Image.open(p).convert("L")) > 127 for n, p in files.items()}
    burnin_note: dict[str, Any] = {}
    if args.frames is not None:
        from nova_layer.burnin import active_boxes, clean_mask, detect_burnin_boxes, sample_frames

        plates = _index(args.frames)
        missing = sorted(set(masks) - set(plates))
        if missing:
            parser.error(f"no plate frame for mask frames {missing[:5]} in {args.frames}")

        def plate(n: int) -> NDArray[np.uint8]:
            return np.asarray(Image.open(plates[n]).convert("RGB"))

        boxes = detect_burnin_boxes([plate(n) for n in sample_frames(list(masks))])
        cleaned = 0
        if boxes:
            for n in masks:
                active = active_boxes(plate(n), boxes)
                if active:
                    masks[n] = clean_mask(masks[n], active)
                    cleaned += 1
        burnin_note = {"boxes": [b.as_dict() for b in boxes], "frames_cleaned": cleaned}
    height, width = next(iter(masks.values())).shape
    track = track_outline(masks, corner_degrees=args.corner_degrees, tolerance=args.tolerance,
                          min_points=args.min_points, max_points=args.max_points, sigma=args.sigma)
    keys = reduce_keys(track.keys, args.key_tolerance)
    document = to_document(track, width=width, height=height, name=args.name, keys=keys,
                           frame_offset=args.frame_offset, source=str(args.masks))
    document["settings"]["key_tolerance"] = args.key_tolerance
    if burnin_note:
        document["burnin"] = burnin_note
    args.output.write_text(json.dumps(document), encoding="utf-8")
    print(f"{args.output}: {track.points} points, {len(keys)} keys over {len(track.keys)} frames, "
          f"max fit error {track.max_error:.1f} px")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
