"""Held-out one-person-in-a-crowd benchmark from the LIE_101_004_0020 vendor roto (not a GIFT shot).
The roto layers hold several people each and draw only the visible part of everyone (occluded parts are
cut out), so one person = the connected component of the layer that holds a seed point on the seed frame,
followed frame to frame (both directions) by the largest overlap with the previous frame's component.
Frames where that component grows > 1.5x its running median (two people touching in the roto) are marked
'merged' in benchmark.json and left out of scoring (a leak onto that neighbour would be invisible there).
Writes frames/frame_<n>.png (LogC3 plate as flat 8-bit, like build_roto_benchmark.py) and hero/hero_<n>.png.
Usage: build_heldout_person.py OUT LAYER FIRST LAST SEED_FRAME SEED_X SEED_Y"""
import json
import sys
from pathlib import Path

import cv2
import Imath
import numpy as np
import OpenEXR
from PIL import Image

S = Path.home() / "mnt/Matte_data/LIE_101_004_0020"
out, layer = Path(sys.argv[1]), sys.argv[2]
first, last, seed_n, sx, sy = (int(v) for v in sys.argv[3:8])
R = S / "vendor/roto/exr/LIE_101_004_0020_main1_roto_v002"


def rd(path, chans):
    e = OpenEXR.InputFile(str(path)); h = e.header(); w, d = h["dataWindow"], h["displayWindow"]
    W, H = w.max.x - w.min.x + 1, w.max.y - w.min.y + 1
    full = np.zeros((d.max.y + 1, d.max.x + 1, len(chans)), np.float32)
    if W > 0 and H > 0:
        full[w.min.y:w.max.y + 1, w.min.x:w.max.x + 1] = np.dstack(
            [np.frombuffer(e.channel(c, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W) for c in chans])
    return full


def comps(n):
    a = rd(R / layer / f"LIE_101_004_0020_main1.{n}.exr", "A")[..., 0] > 0.5
    c, lab = cv2.connectedComponents(a.astype(np.uint8), connectivity=8)
    return lab, c


for sub in ("frames", "hero"):
    (out / sub).mkdir(parents=True, exist_ok=True)
lab, _ = comps(seed_n)
if lab[sy, sx] == 0:
    raise SystemExit(f"seed ({sx},{sy}) is not on the {layer} roto at {seed_n}")
person = {seed_n: lab == lab[sy, sx]}
for order in (range(seed_n + 1, last + 1), range(seed_n - 1, first - 1, -1)):
    prev = person[seed_n]
    for n in order:
        lab, c = comps(n)
        overlap = np.bincount(lab[prev], minlength=c); overlap[0] = 0
        if overlap.max() == 0:
            break
        prev = lab == int(np.argmax(overlap)); person[n] = prev
numbers = sorted(person)
areas = [int(person[n].sum()) for n in numbers]
merged = [n for i, n in enumerate(numbers) if areas[i] > 1.5 * float(np.median(areas[max(0, i - 10):i + 1]))]
for n in numbers:  # resumable: a VM call is limited to ~3 min
    Image.fromarray(np.where(person[n], 255, 0).astype(np.uint8)).save(out / "hero" / f"hero_{n:04d}.png")
    if (out / "frames" / f"frame_{n:04d}.png").exists():
        continue
    plate = rd(S / f"plates/main1/v001/LIE_101_004_0020_main1_v001.{n}.exr", "RGB")
    Image.fromarray(np.round(np.clip(plate, 0, 1) * 255).astype(np.uint8)).save(out / "frames" / f"frame_{n:04d}.png", compress_level=1)
json.dump({"plate": "LIE_101_004_0020 main1 v001 EXR (LogC3, flat 8-bit)", "truth": f"vendor roto v002 {layer}, one component",
           "seed": [seed_n, sx, sy], "first": numbers[0], "last": numbers[-1], "areas": dict(zip(map(str, numbers), areas)),
           "merged": merged}, open(out / "benchmark.json", "w"), indent=1)
print(out.name, numbers[0], numbers[-1], "areas", min(areas), int(np.median(areas)), max(areas), "merged", len(merged))
