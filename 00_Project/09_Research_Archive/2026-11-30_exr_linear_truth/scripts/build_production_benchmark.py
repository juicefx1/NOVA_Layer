"""Benchmark from a production artist matte: the shot's precomp (premultiplied linear foreground + A,
Nuke, LogC3 plate) composited over a new background in linear light.
  comp_lin = FG_premult + (1 - A) * BG_lin  ->  LogC3  ->  movie look (cubic colour map of this shot)
  + grain: A * (movie plate - map(plate EXR)) + (1 - A) * (BG movie - map(map^-1(BG movie)))
Truth = A everywhere (only the matted people are kept; set, wall and slate are replaced by the background),
valid = all pixels, masks = A > 0.5. The artist's foreground still carries blue spill (despill happens later in
their comp), so it is unpremultiplied, despilled along the screen colour (median linear plate where A = 0 and
blue dominates) and premultiplied again.
Background "cg" (default): the CG environment render LIE_101_004_0020 bgA (station, no people, scene-linear
Ci, frame BG_FIRST+i), resized to 1920x1080 and scaled to a median luminance of 0.12; no grain is added to it.
Usage: build_production_benchmark.py OUT FIRST COUNT [cg|BG_MOVIE] [BG_FIRST]"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import Imath
import numpy as np
import OpenEXR
from PIL import Image

T = Path.home() / "mnt/NOVA_Layer/02_Source/tools/build_keyed_benchmark.py"
spec = importlib.util.spec_from_file_location("kb", T); kb = importlib.util.module_from_spec(spec); spec.loader.exec_module(kb)
S = Path.home() / "mnt/Matte_data/LIE_107_012_0030"
PLATE_EXR = S / "plates/main1/v002/LIE_107_012_0030_main1_v002.%04d.exr"
PRECOMP = S / "comp/precomp/src/alpha/alpha_v001/alpha_v001.%04d.exr"
MOVIE = Path.home() / "mnt/NOVA_Layer/04_Assets/LIE_107_012_0030_main1_v002_veloz_publish_plate_v001.mov"
out, first, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
bg_arg = sys.argv[4] if len(sys.argv) > 4 else "cg"
bg_first = int(sys.argv[5]) if len(sys.argv) > 5 else (1001 if bg_arg == "cg" else 100)
CG = Path.home() / "mnt/Matte_data/LIE_101_004_0020/lighting/images/bgA/v001/LIE_101_004_0020_bgA_filtered.%04d.exr"


def cg_background(n):
    import cv2
    e = OpenEXR.InputFile(str(CG) % n); w = e.header()["dataWindow"]
    W, H = w.max.x - w.min.x + 1, w.max.y - w.min.y + 1
    rgb = np.dstack([np.frombuffer(e.channel(c, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W)
                     for c in ("Ci.r", "Ci.g", "Ci.b")])
    rgb = cv2.resize(rgb, (1920, 1080), interpolation=cv2.INTER_AREA)
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return np.maximum(rgb * (0.12 / max(float(np.median(luma)), 1e-4)), 0)


def precomp(n):
    e = OpenEXR.InputFile(str(PRECOMP) % n); w = e.header()["dataWindow"]
    W, H = w.max.x - w.min.x + 1, w.max.y - w.min.y + 1
    ch = lambda c: np.frombuffer(e.channel(c, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W)  # noqa: E731
    full = np.zeros((1080, 1920, 4), np.float32)
    full[w.min.y:w.max.y + 1, w.min.x:w.max.x + 1] = np.dstack([ch(c) for c in "RGBA"])
    return full[..., :3], np.clip(full[..., 3], 0, 1)


for sub in ("frames", "keyer", "masks", "valid", "plate"):
    (out / sub).mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    plates = kb.extract_frames(MOVIE, first, count, Path(tmp) / "p")
    backs = kb.extract_frames(Path(bg_arg), bg_first, count, Path(tmp) / "b") if bg_arg != "cg" else [None] * count
    idx = sorted({0, count // 2, count - 1})
    cmap = kb.ColourMap([kb.load_exr_rgb(Path(str(PLATE_EXR) % (first + i + 1001))) for i in idx],
                        [kb.load_rgb(plates[i]) for i in idx])
    stats = []
    for i, (pp, bp) in enumerate(zip(plates, backs, strict=True)):
        n = first + i
        image = kb.load_rgb(pp)
        exr = kb.load_exr_rgb(Path(str(PLATE_EXR) % (n + 1001)))
        fg, a = precomp(n + 1001)
        lin = np.maximum(kb.logc3_to_linear(exr), 0)
        screenish = (a < 0.001) & (lin[..., 2] > 1.3 * lin[..., 0])
        screen = np.median(lin[screenish], axis=0) if screenish.sum() > 1000 else np.array([0.02, 0.06, 0.09], np.float32)
        a3 = a[..., None]
        unpremult = np.where(a3 > 0.01, fg / np.maximum(a3, 0.01), 0)
        clean = np.broadcast_to(screen.astype(np.float32), unpremult.shape).copy()
        fg = kb.despill_along_screen(unpremult.astype(np.float32), clean, a) * a3
        if bg_arg == "cg":
            back_lin = cg_background(bg_first + i)
            back_grain = 0.0
        else:
            back = kb.load_rgb(backs[i])
            back_exr = cmap.movie_to_exr(back)
            back_lin = np.maximum(kb.logc3_to_linear(back_exr), 0)
            back_grain = back - cmap.exr_to_movie(back_exr)
        comp_lin = fg + (1 - a3) * back_lin
        comp = cmap.exr_to_movie(kb.linear_to_logc3(comp_lin))
        comp += a3 * (image - cmap.exr_to_movie(exr)) + (1 - a3) * back_grain
        sv = lambda arr, d, name: Image.fromarray(arr).save(out / d / name, compress_level=1)  # noqa: E731
        sv(np.round(np.clip(comp, 0, 1) * 255).astype(np.uint8), "frames", f"frame_{n:04d}.png")
        sv(np.round(image * 255).astype(np.uint8), "plate", f"frame_{n:04d}.png")
        sv(np.round(a * 255).astype(np.uint8), "keyer", f"frame_{n:06d}.png")
        sv(((a > 0.5) * 255).astype(np.uint8), "masks", f"mask_{n:04d}.png")
        sv(np.full(a.shape, 255, np.uint8), "valid", f"valid_{n:04d}.png")
        stats.append({"frame": n, "soft_px": int(((a > 0.02) & (a < 0.98)).sum())})
json.dump({"plate": MOVIE.name, "first": first, "count": count, "background": bg_arg if bg_arg == "cg" else Path(bg_arg).name, "background_first": bg_first, "despill": "along screen colour",
           "truth": "production artist alpha (LIE_107_012_0030 comp/precomp/src/alpha/alpha_v001, EXR n+1001)",
           "colour_map_residual": cmap.residual, "tags": ["two_people", "back_view", "bob_hair", "short_hair_man", "production_matte", "camera_pan"],
           "frames": stats}, open(out / "benchmark.json", "w"), indent=1)
print(out.name, count, "frames, colour map residual", round(cmap.residual, 4))
