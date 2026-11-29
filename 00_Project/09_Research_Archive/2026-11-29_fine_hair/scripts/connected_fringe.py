"""Connected-fringe veto: keep matte outside the subject mask only where it connects to the subject.

Real flyaway strands grow out of the head, so their alpha forms a connected path back to the
mask; background lookalikes (other people's hair in a crowd) are separate blobs. Components of
(alpha > TAU) that do not touch the subject mask (dilated 2 px) are removed; everything within
2 px of the mask is left as it was. No model, no licence constraint.
Usage: connected_fringe.py BENCH PRED_SUB MASK_SUB TAU OUT_SUB
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

bench, pred_sub, mask_sub, tau, out_sub = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
(bench / out_sub).mkdir(exist_ok=True)
masks = {}
for p in (bench / mask_sub).glob("*.png"):
    masks[int(p.stem.split("_")[-1])] = p
removed = []
for p in sorted((bench / pred_sub).glob("frame_*.png")):
    f = int(p.stem.split("_")[-1])
    if f not in masks:
        continue
    raw = np.asarray(Image.open(p))
    if raw.ndim == 3:
        raw = raw[..., 3] if raw.shape[2] == 4 else raw[..., 0]
    a = raw.astype(np.float32) / (65535.0 if raw.dtype == np.uint16 else 255.0)
    m = np.asarray(Image.open(masks[f]))
    m = ((m[..., 0] if m.ndim == 3 else m) > 127).astype(np.uint8)
    if m.shape != a.shape:
        m = cv2.resize(m, a.shape[::-1], interpolation=cv2.INTER_NEAREST)
    near = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
    n, lab = cv2.connectedComponents(((a > tau) | near).astype(np.uint8), connectivity=8)
    keep_ids = np.unique(lab[near])
    keep = np.isin(lab, keep_ids[keep_ids > 0]) | near
    out = np.where(keep, a, 0.0)
    removed.append(float(a[~keep].sum()))
    Image.fromarray((out * 65535 + 0.5).astype(np.uint16)).save(bench / out_sub / p.name)
print(f"{bench.name} {pred_sub} tau {tau}: removed alpha mass/frame {np.mean(removed):.0f}")
