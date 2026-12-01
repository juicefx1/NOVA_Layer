"""Why is one SAM 3.1 person detection ~105 s in ComfyUI on the M1 Pro? Times variants on two frames
(0140 f274: crowd, 0211 f240): full frame vs a crop around the tracked person (track box + 50 %), SAM3_Detect
refine_iterations 2 (current) vs 0, max detections 40 vs 5; the current setting runs twice (warm).
The matched person's mask is compared with the current setting's (IoU), so a faster variant is only
useful if it finds the same person. Writes Claude outputs/detect_speed_probe.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "02_Source/src"))
from nova_layer.adapters.capabilities.comfyui_sam3_detect import ComfyUISam3PersonDetector  # noqa: E402
from nova_layer.adapters.comfyui import workflows  # noqa: E402

B = ROOT / "06_Test/benchmarks"
det = ComfyUISam3PersonDetector()
det.ensure_ready()
orig_graph = workflows.sam3_detect_graph


def detect(rgb, refine, maxd):
    def graph(*a, **k):
        g = orig_graph(*a, **{**k, "max_detections": maxd})
        g["detect"]["inputs"]["refine_iterations"] = refine
        return g
    import nova_layer.adapters.capabilities.comfyui_sam3_detect as m
    m.sam3_detect_graph = graph
    t = time.time()
    try:
        people = det.detect_people(rgb)
    except Exception as exc:
        print("error", exc, flush=True); people = []
    m.sam3_detect_graph = orig_graph
    return people, round(time.time() - t, 1)


def best(people, track):
    if not people:
        return None
    return max(people, key=lambda p: (p & track).sum() / max((p | track).sum(), 1))


report = {}
for name, n in [("kg_101_045_0140_hero", 274), ("kg_101_045_0211", 240)]:
    rgb = np.asarray(Image.open(B / name / "frames" / f"frame_{n:04d}.png").convert("RGB"))
    track = np.asarray(Image.open(B / name / "app_masks" / f"frame_{n:04d}.png").convert("L")) > 127
    ys, xs = np.nonzero(track)
    h, w = ys.max() - ys.min(), xs.max() - xs.min()
    y0, y1 = max(0, ys.min() - h // 4), min(rgb.shape[0], ys.max() + h // 4)
    x0, x1 = max(0, xs.min() - w // 4), min(rgb.shape[1], xs.max() + w // 4)
    ref = None
    # current setting twice (warm-up effect), then one run per variant
    for crop, refine, maxd, rep in [(False, 2, 40, 1), (False, 2, 40, 2), (False, 0, 40, 1),
                                    (True, 2, 40, 1), (True, 0, 5, 1)]:
        img = rgb[y0:y1, x0:x1] if crop else rgb
        if True:
            if True:
                people, s = detect(np.ascontiguousarray(img), refine, maxd)
                if crop:
                    full = []
                    for p in people:
                        z = np.zeros(track.shape, bool); z[y0:y1, x0:x1] = p; full.append(z)
                    people = full
                m = best(people, track)
                if ref is None and m is not None:
                    ref = m
                iou_ref = float((m & ref).sum() / max((m | ref).sum(), 1)) if m is not None else 0.0
                key = f"{name} n{n} {'crop' if crop else 'full'} refine{refine} max{maxd} run{rep}"
                report[key] = {"seconds": s, "people": len(people), "iou_vs_current": round(iou_ref, 3)}
                print(key, report[key], flush=True)
json.dump(report, open(ROOT / "Claude outputs/detect_speed_probe.json", "w"), indent=1)
print("DONE", flush=True)
