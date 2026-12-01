"""Harvest a truth benchmark from a past job: plate + the artist's matte or RGBA cutout.

Turns what comp/roto departments already delivered (cutout PNGs, precomp alpha, vendor roto, matte
movies) into a NOVA benchmark folder, with the checks done by hand for GIFT_101_045_0211:
1. timeline: the matte may sit on a retimed timeline (e.g. matte frame k = plate frame 2.5 k).
   For sampled matte frames the best plate frame is found by measurement (RGBA cutouts: grade-fitted
   luma residual over the opaque pixels; alpha-only mattes: alpha-edge vs picture-gradient overlap),
   a line plate = a * k + b is fitted, and only matte frames that land exactly on a plate frame and
   whose best match is clearly better than its neighbours are kept (alpha-only mattes: kept when
   3/4 of the sampled anchors lie within a frame of the line; a slow subject makes neighbouring
   frames look alike);
2. burn-ins: timecode / clip-name boxes (nova_layer.burnin) are excluded from scoring (valid);
3. broken truth: a frame whose matte is cut by a long straight line inside the picture is dropped;
4. loose mattes: a matte with >= 25 % soft pixels (a blurred garbage matte) is flagged
   "identity_only" (good to check tracking, not accuracy).
Writes OUT/frames, keyer, masks, valid and benchmark.json (with every check's numbers).
Usage: harvest_truth.py --plate PLATE(.mov|dir) --matte MATTE(.mov|dir) --out OUT
       [--plate-frames 0:400] [--name NAME]
Plates and mattes as PNG folders or movies (movies need ffmpeg on PATH)."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nova_layer.burnin import active_boxes, detect_burnin_boxes, sample_frames  # noqa: E402


def numbered(folder: Path) -> dict[int, Path]:
    out = {}
    for p in sorted(folder.glob("*.png")):
        nums = re.findall(r"\d+", p.stem)
        if nums:
            out[int(nums[-1])] = p
    return out


def as_frames(source: Path, work: Path, tag: str, limit: str | None = None) -> dict[int, Path]:
    if source.is_dir():
        return numbered(source)
    target = work / tag
    target.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(source)]
    if limit:
        a, b = (int(x) for x in limit.split(":"))
        cmd += ["-vf", f"select='between(n\\,{a}\\,{b})'", "-vsync", "0", "-start_number", str(a)]
    else:
        cmd += ["-start_number", "0"]
    subprocess.run(cmd + [str(target / "f_%05d.png")], check=True)
    return numbered(target)


def read_matte(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """(alpha 0..1, rgb or None) from an RGBA cutout or a grey/luminance matte."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA"):
        a = np.asarray(im.convert("RGBA"))
        return a[..., 3].astype(np.float32) / 255, a[..., :3]
    return np.asarray(im.convert("L")).astype(np.float32) / 255, None


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def small(a: np.ndarray, f: int = 4) -> np.ndarray:
    h, w = a.shape[:2]
    return a[: h - h % f, : w - w % f].reshape(h // f, f, w // f, f, *a.shape[2:]).mean((1, 3))


def match_cost(alpha: np.ndarray, rgb: np.ndarray | None, plate_small: np.ndarray) -> float:
    """plate_small: small(luma(plate)), computed once per plate frame."""
    if rgb is not None:  # grade-fitted luma residual over the opaque pixels
        sel = small(alpha) > 0.98
        if sel.sum() < 50:
            return np.inf
        g, x = small(luma(rgb))[sel], plate_small[sel]
        A = np.stack([x, np.ones_like(x)], 1)
        coef, *_ = np.linalg.lstsq(A, g, rcond=None)
        return float(np.abs(A @ coef - g).mean())
    # alpha-only: alpha edges should sit on picture gradients
    a, lp = small(alpha), plate_small
    ea = np.hypot(*np.gradient(a))
    ep = np.hypot(*np.gradient(lp))
    if ea.sum() == 0:
        return np.inf
    return float(-np.sum(ea * ep) / (np.linalg.norm(ea) * np.linalg.norm(ep) + 1e-6))


def fit_timeline(anchors: list[tuple[int, int]]) -> tuple[float, float, int]:
    """plate = scale * k + offset from (matte k, best plate) matches, robust to wrong matches
    (e.g. matte frames beyond the plate range): every pair proposes a line (scale rounded to a
    simple retime ratio, whole-frame offset); the line with the most matches within a frame wins."""
    best = (1.0, 0.0, 0)
    for i in range(len(anchors)):
        for j in range(i + 1, len(anchors)):
            (k1, p1), (k2, p2) = anchors[i], anchors[j]
            if k1 == k2:
                continue
            scale = round((p2 - p1) / (k2 - k1) * 4) / 4
            if scale <= 0:
                continue
            offset = float(round(p1 - scale * k1))
            count = sum(abs(scale * k + offset - p) <= 1 for k, p in anchors)
            if count > best[2]:
                best = (scale, offset, count)
    return best


def straight_cut(alpha: np.ndarray, run: int = 200, ignore=()) -> bool:
    """A long straight vertical or horizontal edge of the matte inside the picture (edges along a
    burn-in box in ``ignore`` do not count)."""
    m = alpha > 0.5
    h, w = m.shape
    rows = [r for r in m if r.any()]
    lefts = np.array([int(np.argmax(r)) for r in rows])
    rights = np.array([w - 1 - int(np.argmax(r[::-1])) for r in rows])
    cols = [c for c in m.T if c.any()]
    tops = np.array([int(np.argmax(c)) for c in cols])
    bottoms = np.array([h - 1 - int(np.argmax(c[::-1])) for c in cols])
    for values, low, high in ((lefts, 0, w - 1), (rights, 0, w - 1), (tops, 0, h - 1),
                              (bottoms, 0, h - 1)):
        if len(values) == 0:
            continue
        vals, counts = np.unique(values, return_counts=True)
        i = int(np.argmax(counts))
        if counts[i] >= run and low < vals[i] < high and not any(
            v in (b.y0, b.y1 - 1, b.y0 - 1, b.x0, b.x1 - 1, b.x0 - 1) for b in ignore
            for v in (int(vals[i]),)
        ):
            return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plate", type=Path, required=True)
    ap.add_argument("--matte", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plate-frames", help="a:b plate frame range to read from a movie")
    ap.add_argument("--name", default="")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the truth files of an existing benchmark folder")
    a = ap.parse_args(argv)
    old = [p for sub in ("keyer", "masks", "valid") for p in (a.out / sub).glob("*.png")]
    if old and not a.overwrite:
        ap.error(f"{a.out} already holds a truth ({len(old)} files); "
                 "use --overwrite or a new folder")
    for path in old:  # stale frames from an earlier run must not mix with this one
        path.unlink()
    with tempfile.TemporaryDirectory(prefix="nova_harvest_") as tmp:
        work = Path(tmp)
        plates = as_frames(a.plate, work, "plate", a.plate_frames)
        mattes = as_frames(a.matte, work, "matte")
        if not plates or not mattes:
            ap.error("no frames found")
        pnums, mnums = sorted(plates), sorted(mattes)
        plate_small_cache = {}

        def plate(n):
            return np.asarray(Image.open(plates[n]).convert("RGB"))

        def plate_small(n):
            if n not in plate_small_cache:
                plate_small_cache[n] = small(luma(plate(n)))
            return plate_small_cache[n]

        boxes = detect_burnin_boxes([plate(p) for p in sample_frames(pnums)])
        usable = [k for k in mnums if (read_matte(mattes[k])[0] > 0.98).sum() > 2000]
        picks = sample_frames(usable, a.samples)
        anchors = []
        for k in picks:
            alpha, rgb = read_matte(mattes[k])
            costs = [(match_cost(alpha, rgb, plate_small(p)), p) for p in pnums]
            costs.sort()
            if np.isfinite(costs[0][0]):
                anchors.append((k, costs[0][1]))
        if len(anchors) < 2:
            ap.error("could not match the matte to the plate")
        scale, offset, inliers = fit_timeline(anchors)
        if inliers < 2:
            ap.error(f"no consistent timeline in the matches {anchors}")
        on_line = inliers >= 0.75 * len(anchors)
        kept, report = [], []
        for k in mnums:
            p = scale * k + offset
            if abs(p - round(p)) > 0.05 or int(round(p)) not in plates:
                continue
            p = int(round(p))
            alpha, rgb = read_matte(mattes[k])
            if (alpha > 0.5).sum() < 2000:
                continue
            here = match_cost(alpha, rgb, plate_small(p))
            near = [match_cost(alpha, rgb, plate_small(q)) for q in (p - 1, p + 1) if q in plates]
            clear = bool(near) and here < min(near) - 1e-6
            if rgb is None and on_line:
                # an alpha-only matte cannot tell neighbouring frames apart when the subject
                # barely moves; trust the timeline when the sampled anchors agree with it
                clear = True
            check = alpha.copy()  # burn-in boxes are not the subject (the cutout may contain them)
            for box in active_boxes(plate(p), boxes):
                check[box.y0:box.y1, box.x0:box.x1] = 0
            broken = straight_cut(check, ignore=boxes)
            report.append({"matte": k, "plate": p, "cost": round(here, 4), "clear": clear,
                           "straight_cut": broken})
            if clear and not broken:
                kept.append((k, p, alpha))
        if not kept:
            print(json.dumps(report[:12], indent=0))
            ap.error("no matte frame passed the checks")
        soft = float(np.mean([((al > 0.02) & (al < 0.98)).sum() / max((al > 0.02).sum(), 1)
                              for _, _, al in kept]))
        for sub in ("frames", "keyer", "masks", "valid"):
            (a.out / sub).mkdir(parents=True, exist_ok=True)
        for p in pnums:
            shutil.copyfile(plates[p], a.out / "frames" / f"frame_{p:04d}.png")
        for _, p, alpha in kept:
            Image.fromarray(np.round(alpha * 255).astype(np.uint8)).save(
                a.out / "keyer" / f"frame_{p:06d}.png")
            Image.fromarray(((alpha > 0.5) * 255).astype(np.uint8)).save(
                a.out / "masks" / f"mask_{p:04d}.png")
            valid = np.full(alpha.shape, 255, np.uint8)
            for box in active_boxes(plate(p), boxes):
                valid[box.y0:box.y1, box.x0:box.x1] = 0
            Image.fromarray(valid).save(a.out / "valid" / f"valid_{p:04d}.png")
        info = {
            "name": a.name or a.out.name, "plate": str(a.plate), "truth": str(a.matte),
            "timeline": {"plate_from_matte": f"{scale:g} * k + {offset:g}",
                         "inlier_anchors": inliers,
                         "anchors": [[int(k), int(p)] for k, p in anchors]},
            "frames_kept": len(kept), "frames_checked": len(report),
            "dropped_unclear": sum(not r["clear"] for r in report),
            "dropped_straight_cut": [r["matte"] for r in report if r["straight_cut"]],
            "burnin_boxes": [b.as_dict() for b in boxes],
            "soft_share": round(soft, 3), "identity_only": soft >= 0.25,
            "first": pnums[0], "count": len(pnums), "checks": report,
        }
        (a.out / "benchmark.json").write_text(json.dumps(info, indent=1))
        print(json.dumps({k: v for k, v in info.items() if k != "checks"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
