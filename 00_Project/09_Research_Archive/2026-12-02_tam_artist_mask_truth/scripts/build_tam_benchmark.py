"""Benchmark from an artist roto mask on a real production plate: TAM_102_231_2100 main1 v001
(ARRI ALEXA 35 ACES2065-1 linear EXR 4608x3164, interior, one hero + one small secondary subject).
Plate: AP0 -> AP1, 16:9 crop (4608x2592, top-anchored: the hero sits in the upper half), resized to
1920x1080 (area), exposure-normalised (median luma 0.10 on the first frame), LogC3-encoded as a flat
log plate (same look as the kr_/kbb_ benchmarks). Truth = artist mask elements (8-bit RGBA TIFF, A =
matte): hero = max(tamiya, tamiya_hair) (70 % of the hair alpha lies outside the body element).
valid = everything except the other elements (miggi, etc_01) dilated 6 px, whose depth order against
the hero is unknown; masks = truth > 0.5; keyer = truth.
Usage: build_tam_benchmark.py OUT FIRST COUNT   (frame numbers as in the files, 1001..1139)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
import tifffile
from PIL import Image

SHOT = "TAM_102_231_2100"
S = Path.home() / "mnt/Extreme SSD/Matte_data" / SHOT
PLATE = str(S / "v001" / (SHOT + "_main1_v001.%04d.exr"))
MASK = str(S / "mask" / (SHOT + "_mask_v008") / (SHOT + "_%s_v008") / (SHOT + "_%s_v008.%04d.tiff"))
out, first, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
CROP_H = 4608 * 9 // 16  # 2592
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
AP0_TO_AP1 = np.array([[1.4514393161, -0.2365107469, -0.2149285693],
                       [-0.0765537734, 1.1762296998, -0.0996759264],
                       [0.0083161484, -0.0060324498, 0.9977163014]], np.float32)


def logc3(x):  # ARRI LogC3 EI800 encode, linear scene -> [0,1]
    cut, a, b, c, d, e, f = 0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
    return np.where(x > cut, c * np.log10(np.maximum(a * x + b, 1e-9)) + d, e * x + f)


def plate(n):
    rgb = OpenEXR.File(PLATE % n).channels()["RGB"].pixels.astype(np.float32)[:CROP_H]
    lin = np.maximum(rgb @ AP0_TO_AP1.T, 0)
    return cv2.resize(lin, (1920, 1080), interpolation=cv2.INTER_AREA)


def element(name, n):
    a = tifffile.imread(MASK % (name, name, n))[:CROP_H, :, 3].astype(np.float32) / 255.0
    return cv2.resize(a, (1920, 1080), interpolation=cv2.INTER_AREA)


for sub in ("frames", "keyer", "masks", "valid"):
    (out / sub).mkdir(parents=True, exist_ok=True)
scale, stats = None, []
for n in range(first, first + count):
    lin = plate(n)
    if scale is None:
        scale = 0.10 / max(float(np.median(lin @ LUMA)), 1e-5)
    body, hair = element("tamiya", n), element("tamiya_hair", n)
    a = np.maximum(body, hair)
    others = np.maximum(element("miggi", n), element("etc_01", n)) > 0.02
    others = cv2.dilate(others.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    sv = lambda arr, d, name: Image.fromarray(arr).save(out / d / name, compress_level=1)  # noqa: E731
    sv(np.round(np.clip(logc3(lin * scale), 0, 1) * 255).astype(np.uint8), "frames", f"frame_{n:04d}.png")
    sv(np.round(a * 255).astype(np.uint8), "keyer", f"frame_{n:06d}.png")
    sv(((a > 0.5) * 255).astype(np.uint8), "masks", f"mask_{n:04d}.png")
    sv(np.where(others, 0, 255).astype(np.uint8), "valid", f"valid_{n:04d}.png")
    stats.append({"frame": n, "soft_px": int(((a > 0.02) & (a < 0.98)).sum()), "opaque_px": int((a > 0.5).sum()),
                  "hair_outside_body_px": int(((hair > 0.02) & (body < 0.02)).sum()), "others_px": int(others.sum())})
    print(n, stats[-1], flush=True)
json.dump({"plate": f"{SHOT} main1 v001 EXR (ARRI ALEXA 35, ACES AP0 linear; AP1, top 16:9 crop, LogC3 flat log)",
           "truth": "artist roto mask v008: max(tamiya, tamiya_hair) A", "valid_excludes": "miggi, etc_01 dilated 6 px",
           "crop": [0, 0, 4608, CROP_H], "exposure_scale": scale, "first": first, "count": count, "frames": stats},
          open(out / "benchmark.json", "w"), indent=1)
print(out.name, count, "frames, scale", round(scale, 3))
