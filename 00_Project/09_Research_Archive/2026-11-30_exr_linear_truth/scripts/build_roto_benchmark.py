"""Benchmark from vendor roto on a real (non-screen) plate: LIE_101_004_0020 main1 (station, crowd, smoke).
Frames = the LogC3 plate EXR as an 8-bit flat log image (like the publish movies); truth = one roto
layer's A (vendor roto v002, near-hard edges with feather/motion blur); masks = A > 0.5; valid = all
except where a roto layer in front (fg_char) covers it, dilated 6 px (layers are full silhouettes, so the
subject layer also covers what the front layer hides).
Usage: build_roto_benchmark.py OUT LAYER FIRST COUNT   (FIRST = EXR frame number)"""
import json
import sys
from pathlib import Path

import Imath
import numpy as np
import OpenEXR
from PIL import Image

S = Path.home() / "mnt/Matte_data/LIE_101_004_0020"
out, layer, first, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])


def rd(path, chans):
    e = OpenEXR.InputFile(str(path)); h = e.header(); w, d = h["dataWindow"], h["displayWindow"]
    W, H = w.max.x - w.min.x + 1, w.max.y - w.min.y + 1
    full = np.zeros((d.max.y + 1, d.max.x + 1, len(chans)), np.float32)
    full[w.min.y:w.max.y + 1, w.min.x:w.max.x + 1] = np.dstack(
        [np.frombuffer(e.channel(c, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W) for c in chans])
    return full


for sub in ("frames", "keyer", "masks", "valid"):
    (out / sub).mkdir(parents=True, exist_ok=True)
stats = []
for n in range(first, first + count):
    plate = rd(S / f"plates/main1/v001/LIE_101_004_0020_main1_v001.{n}.exr", "RGB")
    a = np.clip(rd(S / f"vendor/roto/exr/LIE_101_004_0020_main1_roto_v002/{layer}/LIE_101_004_0020_main1.{n}.exr", "A")[..., 0], 0, 1)
    sv = lambda arr, d, name: Image.fromarray(arr).save(out / d / name, compress_level=1)  # noqa: E731
    sv(np.round(np.clip(plate, 0, 1) * 255).astype(np.uint8), "frames", f"frame_{n:04d}.png")
    sv(np.round(a * 255).astype(np.uint8), "keyer", f"frame_{n:06d}.png")
    sv(((a > 0.5) * 255).astype(np.uint8), "masks", f"mask_{n:04d}.png")
    front = rd(S / f"vendor/roto/exr/LIE_101_004_0020_main1_roto_v002/fg_char/LIE_101_004_0020_main1.{n}.exr", "A")[..., 0] > 0.02
    import cv2
    front = cv2.dilate(front.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0 if layer != "fg_char" else np.zeros_like(front)
    sv(np.where(front, 0, 255).astype(np.uint8), "valid", f"valid_{n:04d}.png")
    stats.append({"frame": n, "soft_px": int(((a > 0.02) & (a < 0.98)).sum()), "opaque_px": int((a > 0.5).sum())})
json.dump({"plate": "LIE_101_004_0020 main1 v001 EXR (LogC3, shown as flat log)", "truth": f"vendor roto v002 layer {layer}",
           "first": first, "count": count, "frames": stats}, open(out / "benchmark.json", "w"), indent=1)
print(out.name, count, "frames")
