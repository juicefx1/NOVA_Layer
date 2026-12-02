"""Benchmark from a DEX roto PNG element on the TAM_102_231_2100 plate (see build_tam_benchmark.py for
the plate conversion: ACES AP0 -> AP1, top 16:9 crop, 1920x1080, LogC3 flat log).
Truth = one roto element's A (8-bit RGBA PNG at plate resolution; `Shinichi_Hair` = the defocused
foreground man's head/hair, soft 28-31 %). The element stops at the collar, so valid = the element
dilated 24 px, minus dark non-truth pixels (his jacket/neck: linear luma < 0.02, truth < 0.02) dilated
6 px: only the hair/head edge against the bright corridor is scored. masks = truth > 0.5.
Usage: build_tam_roto_benchmark.py OUT ELEMENT FIRST COUNT   (env SHOT=TAM_102_231_2100, VALID=hair|full;
full = whole frame, for a full-silhouette roto such as TAM_102_231_1900 roto_02; ELEMENT may be a
folder/file-stem pair "folder:stem" when they differ)"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from PIL import Image

SHOT = os.environ.get("SHOT", "TAM_102_231_2100")
VALID = os.environ.get("VALID", "hair")
S = Path.home() / "mnt/Extreme SSD/Matte_data" / SHOT
PLATE = str(S / "v001" / (SHOT + "_main1_v001.%04d.exr"))
ROTO = str(S / "comp/roto/images/png/%s/%s.%04d.png")
out, element, first, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
folder, stem = (element.split(":") + [None])[:2] if ":" in element else (element, element + "_v001")
CROP_H = 4608 * 9 // 16
DARK = 0.02
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
AP0_TO_AP1 = np.array([[1.4514393161, -0.2365107469, -0.2149285693],
                       [-0.0765537734, 1.1762296998, -0.0996759264],
                       [0.0083161484, -0.0060324498, 0.9977163014]], np.float32)


def logc3(x):
    cut, a, b, c, d, e, f = 0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
    return np.where(x > cut, c * np.log10(np.maximum(a * x + b, 1e-9)) + d, e * x + f)


def plate(n):
    rgb = OpenEXR.File(PLATE % n).channels()["RGB"].pixels.astype(np.float32)[:CROP_H]
    return cv2.resize(np.maximum(rgb @ AP0_TO_AP1.T, 0), (1920, 1080), interpolation=cv2.INTER_AREA)


def roto(n):
    a = cv2.imread(ROTO % (folder, stem, n), cv2.IMREAD_UNCHANGED)
    if a is None or a.shape[:2] != (3164, 4608):
        raise SystemExit(f"{element} frame {n}: missing or not at plate resolution")
    return cv2.resize(a[:CROP_H, :, 3].astype(np.float32) / 255.0, (1920, 1080), interpolation=cv2.INTER_AREA)


for sub in ("frames", "keyer", "masks", "valid"):
    (out / sub).mkdir(parents=True, exist_ok=True)
scale, stats = None, []
k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)  # noqa: E731
for n in range(first, first + count):
    lin = plate(n)
    if scale is None:
        scale = 0.10 / max(float(np.median(lin @ LUMA)), 1e-5)
    lin = lin * scale
    a = roto(n)
    near = cv2.dilate((a > 0.02).astype(np.uint8), k(24)) > 0
    dark = cv2.dilate(((a < 0.02) & ((lin @ LUMA) < DARK)).astype(np.uint8), k(6)) > 0
    valid = (near & ~dark) if VALID == "hair" else np.ones(a.shape, bool)
    sv = lambda arr, d, name: Image.fromarray(arr).save(out / d / name, compress_level=1)  # noqa: E731
    sv(np.round(np.clip(logc3(lin), 0, 1) * 255).astype(np.uint8), "frames", f"frame_{n:04d}.png")
    sv(np.round(a * 255).astype(np.uint8), "keyer", f"frame_{n:06d}.png")
    sv(((a > 0.5) * 255).astype(np.uint8), "masks", f"mask_{n:04d}.png")
    sv(np.where(valid, 255, 0).astype(np.uint8), "valid", f"valid_{n:04d}.png")
    stats.append({"frame": n, "soft_px": int(((a > 0.02) & (a < 0.98)).sum()), "opaque_px": int((a > 0.5).sum()),
                  "valid_px": int(valid.sum()), "dark_excluded_px": int((near & dark).sum())})
    print(n, stats[-1], flush=True)
json.dump({"plate": f"{SHOT} main1 v001 EXR (ARRI ALEXA 35, ACES AP0 linear; AP1, top 16:9 crop, LogC3 flat log)",
           "truth": f"DEX roto PNG element {element} v001 (A)", "valid": "element dilated 24 px minus dark non-truth (jacket) dilated 6 px" if VALID == "hair" else "whole frame",
           "crop": [0, 0, 4608, CROP_H], "exposure_scale": scale, "first": first, "count": count, "frames": stats},
          open(out / "benchmark.json", "w"), indent=1)
print(out.name, count, "frames, scale", round(scale, 3))
