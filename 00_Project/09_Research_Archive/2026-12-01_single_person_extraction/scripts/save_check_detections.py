"""Save SAM 3.1 person detections at the identity re-check frames (every 24 from the first frame) of
0140 and 0211, timing each call, plus ComfyUI's device info. Lets new re-check triggers be tested
offline on the saved tracks (app_masks etc.). Mac, ComfyUI running.
Writes <bench>/check_people/frame_<n>_<k>.png and Claude outputs/check_detections.json."""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "02_Source/src"))
from nova_layer.adapters.capabilities.comfyui_sam3_detect import ComfyUISam3PersonDetector  # noqa: E402

B = ROOT / "06_Test/benchmarks"
out = {"system_stats": json.load(urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=10))}
print("ComfyUI devices:", json.dumps(out["system_stats"].get("devices"), indent=1), flush=True)
det = ComfyUISam3PersonDetector()
det.ensure_ready()
for name, first, last in [("kg_101_045_0140_hero", 130, 362), ("kg_101_045_0211", 0, 360)]:
    d = B / name / "check_people"
    d.mkdir(exist_ok=True)
    rec = out.setdefault(name, {})
    for n in range(first + 24, last + 1, 24):
        rgb = np.asarray(Image.open(B / name / "frames" / f"frame_{n:04d}.png").convert("RGB"))
        t = time.time()
        try:
            people = det.detect_people(rgb)
        except Exception as exc:  # no person -> ComfyUI error
            people = []
            print(name, n, "detect error", exc, flush=True)
        s = round(time.time() - t, 1)
        for k, m in enumerate(people):
            Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).save(d / f"frame_{n:04d}_{k:02d}.png")
        rec[str(n)] = {"people": len(people), "seconds": s}
        print(name, n, len(people), "people in", s, "s", flush=True)
json.dump(out, open(ROOT / "Claude outputs/check_detections.json", "w"), indent=1)
print("DONE", flush=True)
