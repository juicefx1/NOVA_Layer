"""Identity benchmark: one man (yellow jacket) among staff and players, GIFT_101_045_0140.

Frames 130..362 of GIFT_101_045_0140_comp_v009.mov (the wide part; log look, 1920x1080). The comp's
HERO matte (mov/GIFT_101_045_0140_HERO_matte_v001.mov, same 363-frame timeline) is a loose, blurred
garbage matte (arm gaps filled, ~40 % soft pixels): NOT an accuracy truth. It is used only to check
that a track stays on this man: share of the tracked mask inside the matte (> 0.5, dilated 6 px) and
share of the matte core (eroded 6 px) the track covers. Players walk in front of him from ~f240.
Usage: build_gift_0140_hero.py OUT"""
import json
import subprocess
import sys
from pathlib import Path

SSD = Path.home() / "mnt/Extreme SSD"
COMP = SSD / "기프트/work/plate/GIFT_101_045_0140_comp_v009.mov"
HERO = SSD / "project_2026/Gift/work/EP01_card_junjo/mov/GIFT_101_045_0140_HERO_matte_v001.mov"
FIRST, LAST = 130, 362
out = Path(sys.argv[1])
for sub in ("frames", "hero"):
    (out / sub).mkdir(parents=True, exist_ok=True)
sel = f"select='between(n\\,{FIRST}\\,{LAST})'"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(COMP), "-vf", sel, "-vsync", "0",
                "-start_number", str(FIRST), str(out / "frames/frame_%04d.png")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(HERO), "-vf", sel + ",format=gray",
                "-vsync", "0", "-start_number", str(FIRST), str(out / "hero/hero_%04d.png")],
               check=True)
json.dump({"plate": "GIFT_101_045_0140 comp v009 (wide part)", "truth": "HERO garbage matte (identity only)",
           "first": FIRST, "count": LAST - FIRST + 1}, open(out / "benchmark.json", "w"), indent=1)
print("ok", len(list((out / "frames").glob("*.png"))), len(list((out / "hero").glob("*.png"))))
