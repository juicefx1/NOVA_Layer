"""Build a fast-motion matting benchmark with exact ground truth from a keyed screen plate.

The subject is keyed from each plate frame (``build_keyed_benchmark.key_frame``), giving its
alpha ``a`` and premultiplied foreground ``P = I - (1 - a) * C``. Both are moved across a
non-screen background at a constant speed and motion-blurred by averaging ``--samples``
sub-frame positions over the shutter interval, the way a camera integrates light:

    alpha_t = mean_s shift(a, x_s)      comp_t = mean_s shift(P, x_s) + (1 - alpha_t) * BG_t

so ``alpha_t`` (blur included) is exact ground truth for ``comp_t``. The subject mask given to
NOVA is ``alpha_t > 0.5`` (a tracker sees the blurred silhouette). Motion is horizontal so the
subject's bottom edge stays outside the scored rows (plate slate rows are cut off).

Output: frames/, keyer/, masks/, valid/ (scored rows), benchmark.json. Plates are internal:
outputs stay in 06_Test (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_keyed_benchmark import extract_frames, key_frame, load_rgb  # noqa: E402


def shift(image: np.ndarray, dx: float) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, 0]])
    height, width = image.shape[:2]
    return cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plate", type=Path, required=True)
    parser.add_argument("--first", type=int, required=True, help="0-based first plate frame")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--screen", choices=("blue", "green"), required=True)
    parser.add_argument("--box", required=True, help="subject region x0,y0,x1,y1")
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--background-first", type=int, default=0)
    parser.add_argument("--speed", type=float, required=True, help="pixels per frame (x)")
    parser.add_argument("--start-offset", type=float, default=0.0,
                        help="x offset of the first frame (pixels)")
    parser.add_argument("--shutter", type=float, default=0.5, help="fraction of a frame")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--rows", default="40:1035")
    parser.add_argument("--score-rows", default="45:1030")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    box = tuple(int(v) for v in args.box.split(","))
    rows = tuple(int(v) for v in args.rows.split(":"))
    top, bottom = (int(v) for v in args.score_rows.split(":"))
    for sub in ("frames", "keyer", "masks", "valid"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    stats = []
    with tempfile.TemporaryDirectory() as tmp:
        plate = extract_frames(args.plate, args.first, args.count, Path(tmp) / "plate")
        backs = extract_frames(
            args.background, args.background_first, args.count, Path(tmp) / "bg"
        )
        previous = None
        for offset, (plate_path, back_path) in enumerate(zip(plate, backs, strict=True)):
            number = args.first + offset
            image = load_rgb(plate_path)
            height, width = image.shape[:2]
            keyed = key_frame(image, args.screen, box, rows, previous)  # type: ignore[arg-type]
            previous = keyed["mask"]
            alpha = keyed["alpha"].astype(np.float32)
            premult = np.clip(image - (1.0 - alpha[..., None]) * keyed["clean"], 0.0, 1.0)
            premult = np.minimum(premult, alpha[..., None])  # keep P <= a (valid colour)
            back = cv2.resize(load_rgb(back_path), (width, height),
                              interpolation=cv2.INTER_CUBIC)
            centre = args.start_offset + offset * args.speed
            positions = [
                centre + args.speed * args.shutter * ((s + 0.5) / args.samples - 0.5)
                for s in range(args.samples)
            ]
            alpha_t = np.mean([shift(alpha, x) for x in positions], axis=0)
            premult_t = np.mean([shift(premult, x) for x in positions], axis=0)
            comp = np.clip(premult_t + (1.0 - alpha_t[..., None]) * back, 0.0, 1.0)
            mask = alpha_t > 0.5
            valid = np.zeros((height, width), bool)
            valid[top:bottom] = True

            def save(array: np.ndarray, folder: str, name: str) -> None:
                Image.fromarray(array).save(args.out / folder / name, compress_level=1)

            save(np.round(comp * 255).astype(np.uint8), "frames", f"frame_{number:04d}.png")
            save(np.round(alpha_t * 65535).astype(np.uint16), "keyer", f"frame_{number:06d}.png")
            save((mask * 255).astype(np.uint8), "masks", f"mask_{number:04d}.png")
            save((valid * 255).astype(np.uint8), "valid", f"valid_{number:04d}.png")
            soft = (alpha_t > 0.02) & (alpha_t < 0.98)
            stats.append({"frame": number, "x_offset": round(centre, 2),
                          "soft_pixels": int(soft[top:bottom].sum())})
    meta = {
        "source_plate": args.plate.name, "first": args.first, "count": args.count,
        "screen": args.screen, "box": box, "background": args.background.name,
        "speed_px_per_frame": args.speed, "shutter": args.shutter, "samples": args.samples,
        "method": "keyed subject moved horizontally, blur = mean over shutter sub-samples",
        "frames": stats,
    }
    (args.out / "benchmark.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{args.out.name}: {len(stats)} frames at {args.speed} px/frame")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
