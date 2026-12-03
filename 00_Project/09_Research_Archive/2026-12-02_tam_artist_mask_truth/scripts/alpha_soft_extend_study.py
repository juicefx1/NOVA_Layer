"""Post-process the 8 px matte alpha (not the mask) on blurred edges: a' = clip(gain * blur(a, sigma), 0, 1)
combined with the original by max, so the soft halo is pushed outward without touching opaque cores.
Truth-free parameters (sigma, gain) swept per window; scored with single_person_compare's edge metric
(valid, rows 45:1030). Pure numpy/cv2 on the saved det_m8 alphas (no model run).
Usage: alpha_soft_extend_study.py BENCH [BENCH ...]   -> prints a table; writes nothing."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4] / "06_Test/benchmarks"
png = lambda p: np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255  # noqa: E731
K = np.ones((49, 49), np.uint8)
SIGMAS = [0, 3, 6, 10, 16]
GAINS = [1.0, 1.5, 2.0, 3.0]


def extend(a, sigma, gain):
    if sigma == 0:
        return a
    b = cv2.GaussianBlur(a, (0, 0), sigma)
    return np.maximum(a, np.clip(b * gain, 0, 1))


for name in sys.argv[1:]:
    B = ROOT / name
    truth = {int(p.stem[-6:]): p for p in (B / "keyer").glob("*.png")}
    vdir = {int(p.stem[-4:]): p for p in (B / "valid").glob("*.png")}
    frames = []
    for n in sorted(truth):
        f = B / "det_m8" / f"frame_{n:06d}.png"
        if not f.exists():
            continue
        t = png(truth[n]); tm = t > 0.5
        valid = (png(vdir[n]) > 0.5) if n in vdir else np.ones(t.shape, bool)
        valid[:45] = False; valid[1030:] = False
        band = (cv2.dilate(tm.astype(np.uint8), K) > 0) & ~(cv2.erode(tm.astype(np.uint8), K) > 0) & valid
        frames.append((png(f), t, band))
    res = {}
    for s in SIGMAS:
        for g in GAINS:
            if s == 0 and g != 1.0:
                continue
            res[(s, g)] = float(np.mean([np.abs(extend(a, s, g) - t)[band].mean() for a, t, band in frames]))
    base = res[(0, 1.0)]
    best = min(res, key=res.get)
    print(f"{name}: base {base:.4f}  best sigma={best[0]} gain={best[1]} -> {res[best]:.4f} ({(res[best]/base-1)*100:+.1f}%)")
    print("   " + "  ".join(f"s{s}g{g}:{res[(s, g)]:.4f}" for (s, g) in res if s))
