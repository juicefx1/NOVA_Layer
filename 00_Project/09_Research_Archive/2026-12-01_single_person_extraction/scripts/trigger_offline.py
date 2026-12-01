"""Offline check of identity re-check triggers on saved tracks + saved check detections.
For each check frame: the detection overlapping the track most; IoU (identity_recheck_v1 trigger) and
the leak blob = largest connected piece of (track minus the detection dilated by R px) after a small
opening, in px and as a share of the track. Prints these next to the truth-side error at that frame
(0140: px outside HERO +6; 0211: mask IoU vs the cutout, when that frame has truth)."""
import glob
import os
import sys

import cv2
import numpy as np
from PIL import Image

B = sys.argv[1] if len(sys.argv) > 1 else "06_Test/benchmarks"
R = int(os.environ.get("R", 5))
png = lambda p: np.asarray(Image.open(p).convert("L")) > 127  # noqa: E731
ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))  # noqa: E731


def blob(track, det):
    out = track & ~(cv2.dilate(det.astype(np.uint8), ell(R)) > 0)
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, ell(2))
    n, lab, st, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    return int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


for name, tracks in [("kg_101_045_0140_hero", ["det", "memory", "correct", "app"]),
                     ("kg_101_045_0211", ["det", "correct", "app"])]:
    root = f"{B}/{name}"
    frames = sorted({int(os.path.basename(p)[6:10]) for p in glob.glob(f"{root}/check_people/*.png")})
    print(f"== {name}  (R={R})")
    for tr in tracks:
        for n in frames:
            p = f"{root}/{tr}_masks/frame_{n:04d}.png"
            if not os.path.exists(p):
                continue
            t = png(p)
            dets = [png(q) for q in sorted(glob.glob(f"{root}/check_people/frame_{n:04d}_*.png"))]
            if not dets or not t.any():
                print(f"{tr:8s} {n:4d} no detections / empty track"); continue
            ious = [(d & t).sum() / max((d | t).sum(), 1) for d in dets]
            d = dets[int(np.argmax(ious))]
            b = blob(t, d)
            if "0140" in name:
                h = png(f"{root}/hero/hero_{n:04d}.png")
                truth = int((t & ~(cv2.dilate(h.astype(np.uint8), ell(6)) > 0)).sum())
                tl = f"leak_outside_HERO {truth}"
            else:
                k = f"{root}/keyer/frame_{n:06d}.png"
                tl = f"IoU_vs_cutout {((png(k) & t).sum() / max((png(k) | t).sum(), 1)):.3f}" if os.path.exists(k) else ""
            print(f"{tr:8s} {n:4d} iou {max(ious):.3f} blob {b:6d} ({b / t.sum():.4f})  {tl}")
