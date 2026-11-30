"""Build a keyed ground-truth matting benchmark from a blue/green-screen plate.

The plate is keyed (colour difference against a local clean plate) and recomposited over a
busy non-screen plate with ``comp = I + (1 - a) * (BG - C)``: the foreground pixels are the
plate's own, and the key alpha ``a`` is exact ground truth for the composite by construction.
NOVA then mattes the composite and is scored against ``a``.

Only edges that are backed by screen are valid: pixels whose background is a set piece (door,
other actor) or burned-in slate text cannot be swapped, so ``valid/`` marks where scoring is
meaningful. Other keyed objects near the subject are excluded from ``valid/`` too, because
the subject mask (``masks/``, like a SAM mask) does not contain them.

Output folder: frames/ (composite), keyer/ (ground-truth alpha), masks/ (subject mask),
valid/ (scoring validity), benchmark.json (source, parameters, scene tags).
Plates are internal production material: outputs stay in 06_Test (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatImage = NDArray[np.float32]
POCKET_MIN_AREA = 1500
# local opaque fraction above which the solid core is forced to alpha 1
DENSE_CORE = 0.85


def extract_frames(movie: Path, first: int, count: int, folder: Path) -> list[Path]:
    """Decode ``count`` frames starting at 0-based index ``first`` to 8-bit RGB PNGs."""
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(movie),
            "-vf", f"select=between(n\\,{first}\\,{first + count - 1})",
            "-vsync", "0", "-pix_fmt", "rgb24", "-start_number", str(first),
            str(folder / "f_%05d.png"),
        ],
        check=True,
    )
    paths = [folder / f"f_{n:05d}.png" for n in range(first, first + count)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"ffmpeg did not produce {missing[:3]}…")
    return paths


def load_rgb(path: Path) -> FloatImage:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_exr_rgb(path: Path) -> FloatImage:
    """RGB of an OpenEXR frame as float32 (values as stored, e.g. log-encoded plates)."""
    try:
        import Imath  # type: ignore[import-not-found]
        import OpenEXR  # type: ignore[import-not-found]
    except ImportError as exc:  # optional dependency, only for --key-exr
        raise SystemExit("--key-exr needs the OpenEXR Python package") from exc
    exr = OpenEXR.InputFile(str(path))
    window = exr.header()["dataWindow"]
    width, height = window.max.x - window.min.x + 1, window.max.y - window.min.y + 1
    pixel = Imath.PixelType(Imath.PixelType.FLOAT)
    return np.dstack([
        np.frombuffer(exr.channel(c, pixel), np.float32).reshape(height, width) for c in "RGB"
    ])


LOGC3 = (0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809)  # ARRI LogC3 EI800


def logc3_to_linear(t: FloatImage) -> FloatImage:
    cut, a, b, c, d, e, f = LOGC3
    linear = np.where(t > e * cut + f, (10.0 ** ((t - d) / c) - b) / a, (t - f) / e)
    return linear.astype(np.float32)


def linear_to_logc3(x: FloatImage) -> FloatImage:
    cut, a, b, c, d, e, f = LOGC3
    return np.where(x > cut, c * np.log10(np.maximum(a * x + b, 1e-6)) + d, e * x + f).astype(
        np.float32
    )


def _poly_terms(x: FloatImage) -> FloatImage:
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    cols = [np.ones_like(r)]
    for degree in (1, 2, 3):
        for p in range(degree + 1):
            for q in range(degree + 1 - p):
                cols.append(r**p * g**q * b ** (degree - p - q))
    return np.stack(cols, -1)


def despill(image: FloatImage, screen: str) -> FloatImage:
    """Standard spill limit: the screen channel may not exceed the larger other channel."""
    out = image.copy()
    if screen == "blue":
        out[..., 2] = np.minimum(out[..., 2], np.maximum(out[..., 0], out[..., 1]))
    else:
        out[..., 1] = np.minimum(out[..., 1], np.maximum(out[..., 0], out[..., 2]))
    return out


def despill_along_screen(fg: FloatImage, clean: FloatImage, alpha: FloatImage) -> FloatImage:
    """Remove spill along the screen's own colour, for any screen hue (teal screens raise G
    and B together, so a one-channel limit leaves a cast).

    The channel the screen lacks most is the reference; every channel the screen lifts
    clearly above it is a screen channel. The largest multiple k of the screen colour is
    subtracted that leaves no screen channel below the reference, so foreground colour is
    only reduced along the screen direction. Opaque pixels are despilled too (screen light
    falls on opaque hair as well); colours not lifted towards the screen get k = 0.
    """
    mean = clean.reshape(-1, 3).mean(axis=0)
    ref = int(np.argmin(mean))
    lift = mean - mean[ref]
    screen_channels = [c for c in range(3) if c != ref and lift[c] > 0.3 * lift.max()]
    excess = np.stack([
        (fg[..., c] - fg[..., ref]) / np.maximum(clean[..., c] - clean[..., ref], 1e-4)
        for c in screen_channels
    ]).min(axis=0)
    k = np.clip(excess, 0.0, None)[..., None]
    del alpha  # kept in the signature for callers that weight by coverage
    return np.maximum(fg - k * clean, 0.0).astype(np.float32)


class ColourMap:
    """Cubic RGB polynomial between the original EXR encoding and the movie's encoding,
    fitted on frames of the same shot (both directions)."""

    def __init__(self, exr: list[FloatImage], movie: list[FloatImage]) -> None:
        x = np.concatenate([e[::4, ::4].reshape(-1, 3) for e in exr])
        y = np.concatenate([m[::4, ::4].reshape(-1, 3) for m in movie])
        self.to_movie = np.linalg.lstsq(_poly_terms(x), y, rcond=None)[0]
        self.to_exr = np.linalg.lstsq(_poly_terms(y), x, rcond=None)[0]
        self.residual = float((y - _poly_terms(x) @ self.to_movie).std())

    def exr_to_movie(self, image: FloatImage) -> FloatImage:
        return (_poly_terms(image) @ self.to_movie).astype(np.float32)

    def movie_to_exr(self, image: FloatImage) -> FloatImage:
        return (_poly_terms(image) @ self.to_exr).astype(np.float32)


def screen_signal(image: FloatImage, screen: str) -> FloatImage:
    """How screen-like each pixel is (0 or less for foreground colours)."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    if screen == "blue":
        return b - r  # robust for teal-ish blue screens (G is high there too)
    return g - np.maximum(r, b)


def blur_mean(image: FloatImage, weight: FloatImage, sigma: float) -> tuple[FloatImage, FloatImage]:
    w = cv2.GaussianBlur(weight, (0, 0), sigma)
    channels = [
        cv2.GaussianBlur(image[..., c] * weight, (0, 0), sigma) for c in range(image.shape[2])
    ]
    return np.stack(channels, -1) / np.maximum(w, 1e-4)[..., None], w


def key_frame(
    image: FloatImage,
    screen: str,
    box: tuple[int, int, int, int],
    rows: tuple[int, int],
    previous_mask: NDArray[np.bool_] | None,
    foreground_signal: bool = False,
) -> dict[str, NDArray]:
    """``foreground_signal``: solve alpha against the local opaque foreground's own screen
    signal, a = (s(C) - s(I)) / (s(C) - s(F)), instead of assuming s(F) = 0. Hair is not
    neutral (e.g. less blue than red), so the plain colour difference over-states alpha; in
    linear light the corrected solve is the physical unmixing along the screen axis."""
    height, width = image.shape[:2]
    # Film grain on flat (log) plates is large next to the screen/foreground contrast, so the
    # key is pulled from a lightly denoised signal and clipped at measured noise levels.
    signal = cv2.GaussianBlur(screen_signal(image, screen), (0, 0), 1.0)
    usable = np.zeros((height, width), bool)
    usable[rows[0]:rows[1]] = True

    # Pass 1: global screen level from clearly screen-coloured pixels.
    strong = usable & (signal > np.percentile(signal[usable], 75))
    level = float(np.median(signal[strong])) if strong.any() else 0.1
    background = usable & (signal > 0.6 * level)
    clean, weight = blur_mean(image, background.astype(np.float32), 30.0)

    def raw(clean_plate: FloatImage) -> FloatImage:
        clean_signal = np.maximum(screen_signal(clean_plate, screen), 0.02)
        return (1.0 - np.clip(signal / clean_signal, 0.0, 1.0)).astype(np.float32)

    def clip(values: FloatImage, low: float, high: float) -> FloatImage:
        return np.clip((values - low) / max(high - low, 1e-3), 0.0, 1.0).astype(np.float32)

    alpha = clip(raw(clean), 0.15, 0.85)
    # Pass 2: local clean plate from pure background, including gaps between strands.
    pure = usable & (alpha < 0.02)
    local, local_weight = blur_mean(image, pure.astype(np.float32), 12.0)
    clean = np.where((local_weight > 0.05)[..., None], local, clean)
    alpha_raw = raw(clean)
    if foreground_signal:
        # local foreground screen signal from clearly opaque pixels (eroded), spread outwards
        opaque = usable & (alpha_raw > 0.95)
        opaque = cv2.erode(opaque.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        fg_signal_sum = cv2.GaussianBlur(signal * opaque, (0, 0), 20.0)
        fg_weight = cv2.GaussianBlur(opaque.astype(np.float32), (0, 0), 20.0)
        fg_signal = np.where(fg_weight > 1e-3, fg_signal_sum / np.maximum(fg_weight, 1e-6), 0.0)
        fg_signal = np.minimum(fg_signal, 0.0)  # only correct for foregrounds below neutral
        clean_signal = np.maximum(screen_signal(clean, screen), 0.02)
        alpha_raw = np.clip(
            (clean_signal - signal) / np.maximum(clean_signal - fg_signal, 1e-3), 0.0, 1.0
        ).astype(np.float32)
    # Clip points from the measured noise: 3 sigma of the raw key on pure background
    # (should be 0) and on solid foreground (should be 1).
    background_noise = float(np.std(alpha_raw[pure])) if pure.any() else 0.02
    solid_fg = usable & (alpha_raw > 0.9)
    solid_fg = cv2.erode(solid_fg.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    foreground_noise = float(np.std(alpha_raw[solid_fg])) if solid_fg.any() else 0.02
    low = min(0.25, 3.0 * background_noise)
    high = max(0.75, 1.0 - 3.0 * foreground_noise)
    alpha = clip(alpha_raw, low, high)

    # Screen-backed: screen pixels nearby and the local clean plate is screen-coloured.
    clean_signal = screen_signal(clean, screen)
    screen_backed = usable & (weight > 0.05) & (clean_signal > 0.35 * level)

    # Subject: the opaque component inside the box (overlapping last frame's mask if any).
    x0, y0, x1, y1 = box
    inside = np.zeros((height, width), bool)
    inside[y0:y1, x0:x1] = True
    solid = ((alpha > 0.5) | ~screen_backed) & inside & usable
    solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if count <= 1:
        raise SystemExit("no opaque subject inside the box")
    if previous_mask is not None:
        overlap = np.bincount(labels[previous_mask], minlength=count)
        overlap[0] = 0
        subject_label = int(np.argmax(overlap)) if overlap.max() > 0 else 0
    else:
        subject_label = 0
    if subject_label == 0:
        subject_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    subject = labels == subject_label
    # Fill holes (screen pockets inside the subject stay part of its mask, like SAM masks).
    # A hole is a background region that touches no image border. (A flood fill from the top-left
    # corner also filled everything beside a subject that spans the full height, e.g. BIB_101_051.)
    count_bg, labels_bg = cv2.connectedComponents((~subject).astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate(
        [labels_bg[0], labels_bg[-1], labels_bg[:, 0], labels_bg[:, -1]]))
    subject = subject | ~np.isin(labels_bg, border)
    subject = cv2.morphologyEx(
        subject.astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    ).astype(bool)

    # Solid core: deep inside the subject everything is opaque (grain or bluish cloth would
    # otherwise leave small holes) except real screen pockets: transparent regions larger
    # than ``POCKET_MIN_AREA`` px (e.g. the gap between an arm and the body).
    core = cv2.erode(subject.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=10) > 0
    holes = (core & (alpha < 0.3)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    pockets = np.isin(labels, [i for i in range(1, count)
                               if stats[i, cv2.CC_STAT_AREA] >= POCKET_MIN_AREA])
    pockets = cv2.dilate(pockets.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
    # Only where the neighbourhood is mostly opaque: hole filling and the closing above can
    # enclose a mesh of flying strands, whose gaps are real transparency, not grain holes
    # (seen on 101_012 frame 130: a solid blob over separate strands).
    # Only wide transparent gaps count (an opening removes the grain speckle that a bluish
    # sheen leaves in dark hair, which the core must still fill).
    gaps = cv2.morphologyEx(
        (alpha < 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)
    ).astype(np.float32)
    dense = cv2.GaussianBlur(1.0 - gaps, (0, 0), 5.0) > DENSE_CORE
    alpha = np.where(core & ~pockets & dense, 1.0, alpha).astype(np.float32)

    # Other keyed objects: opaque blobs (not grain) outside the subject's neighbourhood.
    near = cv2.dilate(subject.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=60) > 0
    blobs = cv2.morphologyEx(
        ((alpha > 0.5) & usable).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)
    ) > 0
    others = blobs & ~near
    others = cv2.dilate(others.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=12) > 0
    valid = screen_backed & ~others
    truth = np.where(near, alpha, 0.0).astype(np.float32)
    return {
        "alpha": truth, "key": alpha, "clean": clean, "mask": subject, "valid": valid,
        "screen_backed": screen_backed, "level": np.float32(level),
        "noise": np.array([background_noise, foreground_noise, low, high], np.float32),
    }


def opening_rim(
    image: FloatImage, screen: str, rows: tuple[int, int], band: int
) -> NDArray[np.bool_]:
    """Band around the outline of the screen opening (e.g. a car window seen from inside).

    When the screen is only visible through an opening in the set, the opening's frame keys as
    foreground too, but its edge belongs to the set, not to the subject. Edges inside the convex
    hull of the visible screen stay scored; the hull outline (+- ``band`` px) does not.
    """
    signal = cv2.GaussianBlur(screen_signal(image, screen), (0, 0), 1.0)
    usable = np.zeros(signal.shape, bool)
    usable[rows[0]:rows[1]] = True
    level = float(np.median(signal[usable & (signal > np.percentile(signal[usable], 75))]))
    patches = cv2.morphologyEx(
        (usable & (signal > 0.6 * level)).astype(np.uint8), cv2.MORPH_OPEN,
        np.ones((9, 9), np.uint8),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(patches)
    big = np.isin(labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 5000])
    points = cv2.findNonZero(big.astype(np.uint8))
    if points is None:
        return np.zeros(signal.shape, bool)
    hull = np.zeros(signal.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(points)], 1)
    outline = cv2.morphologyEx(hull, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    return cv2.dilate(outline, disk) > 0


def load_background(source: Path, index: int, size: tuple[int, int]) -> FloatImage:
    image = load_rgb(source)
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)


def fit_colour_map(args: argparse.Namespace, plate: list[Path]) -> ColourMap:
    """Pair up to three movie frames of this shot with their EXRs and fit the colour map."""
    exr, movie = [], []
    for offset in sorted({0, len(plate) // 2, len(plate) - 1}):
        path = Path(args.key_exr % (args.first + offset + args.key_exr_offset))
        if path.exists():
            exr.append(load_exr_rgb(path))
            movie.append(load_rgb(plate[offset]))
    if not exr:
        raise SystemExit("--linear: no EXR frame found to fit the colour map")
    cmap = ColourMap(exr, movie)
    print(f"colour map EXR->movie fitted on {len(exr)} frames, residual {cmap.residual:.4f}")
    return cmap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plate", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True, help="0-based first frame")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--screen", choices=("blue", "green"), required=True)
    parser.add_argument("--box", required=True, help="subject region x0,y0,x1,y1 (pixels)")
    parser.add_argument("--background", type=Path, required=True, help="non-screen plate")
    parser.add_argument("--background-first", type=int, default=0)
    parser.add_argument("--rows", default="40:1035", help="usable rows (slate text excluded)")
    parser.add_argument("--tags", default="", help="comma-separated scene tags")
    parser.add_argument(
        "--opening-rim", type=int, default=0, metavar="PX",
        help="screen seen through an opening (car window): exclude its outline +- PX from valid",
    )
    parser.add_argument(
        "--key-exr", default="",
        help="pull the truth key from this original EXR sequence instead of the movie "
             "(printf pattern, e.g. /path/shot.%%04d.exr); the composite still uses the movie",
    )
    parser.add_argument("--key-exr-offset", type=int, default=1001,
                        help="EXR frame number = movie frame index + offset")
    parser.add_argument(
        "--linear", action="store_true",
        help="with --key-exr (LogC3 EXR): key and composite in linear light, then encode back "
             "to the movie's look; untouched pixels equal the movie exactly (grain kept)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    box = tuple(int(v) for v in args.box.split(","))
    rows = tuple(int(v) for v in args.rows.split(":"))
    for sub in ("frames", "keyer", "masks", "valid", "plate"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        plate = extract_frames(args.plate, args.first, args.count, Path(tmp) / "plate")
        backs = extract_frames(
            args.background, args.background_first, args.count, Path(tmp) / "bg"
        )
        previous: NDArray[np.bool_] | None = None
        stats = []
        skipped: list[int] = []
        colour_map: ColourMap | None = None
        linear_frame: FloatImage | None = None
        for offset, (plate_path, back_path) in enumerate(zip(plate, backs, strict=True)):
            number = args.first + offset
            image = load_rgb(plate_path)
            height, width = image.shape[:2]
            if args.key_exr:
                # Truth from the original (uncompressed / cleaner) plate; screen colour and
                # composite from the movie the matting sees, so the grain stays real.
                exr_path = Path(args.key_exr % (number + args.key_exr_offset))
                if not exr_path.exists():
                    skipped.append(number)
                    continue
                exr_image = load_exr_rgb(exr_path)
                movie = key_frame(image, args.screen, box, rows, previous)  # type: ignore[arg-type]
                if args.linear:
                    if colour_map is None:
                        colour_map = fit_colour_map(args, plate)
                    linear = np.maximum(logc3_to_linear(exr_image), 0.0)
                    result = key_frame(  # type: ignore[arg-type]
                        linear, args.screen, box, rows, previous
                    )
                    linear_frame = linear
                else:
                    result = key_frame(exr_image, args.screen, box, rows, previous)  # type: ignore[arg-type]
                    result["clean"] = movie["clean"]
                if args.linear:
                    # the linear key calls fewer pixels "pure screen" (it is more opaque on
                    # thin hair), which would leave screen patches unswapped: where to swap and
                    # where to score comes from the movie key, the alpha from the linear key
                    result["screen_backed"] = movie["screen_backed"]
                    result["valid"] = movie["valid"]
                else:
                    result["screen_backed"] = result["screen_backed"] & movie["screen_backed"]
                    result["valid"] = result["valid"] & movie["screen_backed"]
            else:
                result = key_frame(image, args.screen, box, rows, previous)  # type: ignore[arg-type]
            previous = result["mask"]
            alpha, clean, valid = result["alpha"], result["clean"], result["valid"]
            if args.opening_rim:
                valid = valid & ~opening_rim(image, args.screen, rows, args.opening_rim)
            key = result["key"]  # every keyed object, so other actors stay in the composite
            back = load_background(back_path, offset, (width, height))
            swap = result["screen_backed"][..., None]
            if args.key_exr and args.linear:
                # composite in linear light, back to the movie look; add the movie's own
                # residual (grain, encoding differences) so untouched pixels equal the movie
                assert colour_map is not None
                back_linear = np.maximum(
                    logc3_to_linear(colour_map.movie_to_exr(back)), 0.0
                )
                # unmix the foreground and despill it (thin hair carries screen light, which a
                # compositor removes); then a*F + (1-a)*BG over the new background
                a3 = key[..., None]
                fg = (linear_frame - (1.0 - a3) * clean) / np.maximum(a3, 0.02)
                fg = despill_along_screen(np.maximum(fg, 0.0), clean, key)
                comp_linear = np.where(swap, a3 * fg + (1.0 - a3) * back_linear, linear_frame)
                plate_look = colour_map.exr_to_movie(exr_image)
                comp = colour_map.exr_to_movie(linear_to_logc3(comp_linear)) + (image - plate_look)
                comp = np.where(swap, comp, image)
            else:
                comp = np.where(swap, image + (1.0 - key[..., None]) * (back - clean), image)
            comp[: rows[0]] = back[: rows[0]]
            comp[rows[1]:] = back[rows[1]:]

            def save(array: NDArray, folder: str, name: str) -> None:
                Image.fromarray(array).save(args.out / folder / name, compress_level=1)

            save(np.round(np.clip(comp, 0, 1) * 255).astype(np.uint8), "frames",
                 f"frame_{number:04d}.png")
            save(np.round(image * 255).astype(np.uint8), "plate", f"frame_{number:04d}.png")
            save(np.round(alpha * 255).astype(np.uint8), "keyer", f"frame_{number:06d}.png")
            save((result["mask"] * 255).astype(np.uint8), "masks", f"mask_{number:04d}.png")
            save((valid * 255).astype(np.uint8), "valid", f"valid_{number:04d}.png")
            edge = cv2.dilate(result["mask"].astype(np.uint8), np.ones((3, 3), np.uint8),
                              iterations=24).astype(bool) & ~cv2.erode(
                result["mask"].astype(np.uint8), np.ones((3, 3), np.uint8),
                iterations=24).astype(bool)
            soft = (alpha > 0.05) & (alpha < 0.95)
            stats.append({
                "frame": number,
                "screen_level": round(float(result["level"]), 4),
                "key_noise_bg_fg_low_high": [round(float(v), 4) for v in result["noise"]],
                "edge_valid_fraction": round(float(valid[edge].mean()), 3),
                "edge_soft_fraction": round(float(soft[edge].mean()), 3),
            })
    meta = {
        "plate": args.plate.name, "first": args.first, "count": args.count,
        "screen": args.screen, "box": box, "rows": rows,
        "background": args.background.name, "background_first": args.background_first,
        "tags": [t for t in args.tags.split(",") if t],
        "opening_rim": args.opening_rim,
        "key_exr": Path(args.key_exr).name if args.key_exr else "",
        "key_exr_offset": args.key_exr_offset if args.key_exr else None,
        "linear_light": bool(args.key_exr and args.linear),
        "skipped_frames_without_exr": skipped,
        "method": "colour-difference key (local clean plate) + comp = I + (1-a)(BG - C)"
                  + (" ; key and composite in linear light from the original LogC3 EXR, "
                     "foreground unmixed and despilled, encoded back to the movie look "
                     "(cubic colour map) plus the movie's residual"
                     if args.key_exr and args.linear else
                     " ; key from the original EXR, composite and screen colour from the movie"
                     if args.key_exr else ""),
        "frames": stats,
    }
    (args.out / "benchmark.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    valid_mean = np.mean([s["edge_valid_fraction"] for s in stats])
    soft_mean = np.mean([s["edge_soft_fraction"] for s in stats])
    print(f"{args.out.name}: {len(stats)} frames, edge valid {valid_mean:.0%}, "
          f"soft {soft_mean:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
