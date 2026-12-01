"""Benchmark: one person on a busy stadium plate, artist cutout as truth (GIFT_101_045_0211).

Plate: GIFT_101_045_0211_main1_org_v002.mov (ProRes 4:2:2 10-bit, log, 23.976, 1116 frames), frames
0..360 written as 8-bit PNG (the tracker needs every frame). Truth: the artist's RGBA cutout of the man
(0211_minyong, 145 frames, near-hard edges). The cutout was rendered on a 2.5x timeline: cutout k ==
plate 2.5 k, so only even k are exact plate frames (checked: grade-fitted luma residual at plate 2.5 k
is 0.8-3.0 vs 2.0-4.5 for its neighbours, every 4th k from 0 to 140). Truth frames = even k with at
least 2000 opaque px (k 0..142 -> plate 0, 5, ..., 355). valid = rows 0:1030 (burn-in TC bar below).
Usage: build_gift_0211_benchmark.py OUT"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SSD = Path.home() / "mnt/Extreme SSD"
PLATE = SSD / "기프트/work/plate/GIFT_101_045_0211_main1_org_v002.mov"
CUT = SSD / ("project_2026/Gift/work/EP01_card_junjo/101_045_0211/0211_minyong/"
             "GIFT_101_045_0211_minyong_{:03d}.png")
out = Path(sys.argv[1])
for sub in ("frames", "keyer", "masks", "valid"):
    (out / sub).mkdir(parents=True, exist_ok=True)
if not (out / "frames/frame_0360.png").exists():
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(PLATE), "-frames:v", "361",
                    "-start_number", "0", str(out / "frames/frame_%04d.png")], check=True)
valid = np.zeros((1080, 1920), np.uint8)
valid[:1030] = 255
stats = []
for k in range(0, 145, 2):
    rgba = np.asarray(Image.open(str(CUT).format(k)).convert("RGBA"))
    a = rgba[..., 3]
    if (a >= 250).sum() < 2000:
        continue
    p = 5 * k // 2
    Image.fromarray(a).save(out / "keyer" / f"frame_{p:06d}.png")
    Image.fromarray(((a > 127) * 255).astype(np.uint8)).save(out / "masks" / f"mask_{p:04d}.png")
    Image.fromarray(valid).save(out / "valid" / f"valid_{p:04d}.png")
    stats.append({"frame": p, "cutout": k, "soft_px": int(((a > 5) & (a < 250)).sum()),
                  "opaque_px": int((a >= 250).sum())})
json.dump({"plate": "GIFT_101_045_0211 main1 org v002 (log ProRes, 8-bit PNG)",
           "truth": "artist cutout 0211_minyong (even k, plate = 2.5 k)", "first": 0, "count": 361,
           "scored": len(stats), "frames": stats}, open(out / "benchmark.json", "w"), indent=1)
print(len(stats), "truth frames;", stats[0], stats[-1])
