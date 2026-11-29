"""Fine-hair score: how much of the thin hair OUTSIDE the subject mask a matte recovers.

Zone: pixels outside the benchmark subject mask (key alpha > 0.5, holes filled), 2-48 px from
it, inside rows 45:1030 and the valid mask when present. There the truth is mostly flyaway
strands over background.
  recall  = sum(min(pred, truth)) / sum(truth)          alpha mass of strands recovered
  false   = sum(max(pred - truth, 0)) / sum(truth)       alpha mass added where there is none
  mae     = mean |pred - truth| in the zone
  strandF = F1 of thin-strand pixels (truth > 0.15) vs (pred > 0.15)
Usage: fine_hair_score.py BENCH_DIR PRED_SUBDIR [PRED_SUBDIR ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

bench = Path(sys.argv[1])
def frames(sub):
    out = {}
    for p in (bench / sub).glob("*.png"):
        try:
            out[int(p.stem.split("_")[-1])] = p
        except ValueError:
            pass
    return out

def load(p):
    a = np.asarray(Image.open(p))
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 else a[..., 0]
    return a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)

truth, masks, valid = frames("keyer"), frames("masks"), frames("valid")
print(f"{'source':34}{'frames':>7}{'recall':>8}{'false':>8}{'mae':>8}{'strandF':>9}")
for sub in sys.argv[2:]:
    pred = frames(sub)
    common = sorted(set(pred) & set(truth) & set(masks))
    if not common:
        print(f"{sub:34} no frames"); continue
    tot = np.zeros(5)  # min, over, truth, abs, n
    tp = fp = fn = 0
    for f in common:
        t, p = load(truth[f]), load(pred[f])
        if p.shape != t.shape:
            p = cv2.resize(p, t.shape[::-1], interpolation=cv2.INTER_LINEAR)
        m = (load(masks[f]) > 0.5).astype(np.uint8)
        d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        zone = (d > 2) & (d <= 48)
        zone[:45] = False; zone[1030:] = False
        if f in valid:
            zone &= load(valid[f]) > 0.5
        tz, pz = t[zone], p[zone]
        tot += [np.minimum(pz, tz).sum(), np.maximum(pz - tz, 0).sum(), tz.sum(), np.abs(pz - tz).sum(), zone.sum()]
        ts, ps = tz > 0.15, pz > 0.15
        tp += int((ts & ps).sum()); fp += int((~ts & ps).sum()); fn += int((ts & ~ps).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    print(f"{sub:34}{len(common):7d}{tot[0]/tot[2]:8.3f}{tot[1]/tot[2]:8.3f}{tot[3]/tot[4]:8.4f}{f1:9.3f}")
