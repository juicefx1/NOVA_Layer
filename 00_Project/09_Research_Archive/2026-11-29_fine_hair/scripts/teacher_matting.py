"""Automatic teacher for sample frames (no artist): classical matting from a trimap built out of the
two AI passes. Slow, so it is meant for a few sample frames only.
Trimap: foreground = both passes > 0.97 (eroded 3 px); background = both passes < 0.02 and at least
4 px outside the mask; unknown = everything else. Solved inside the bounding box of the unknown
region (+16 px) with pymatting (MIT): closed-form (cf) or large-kernel (lkm) matting.
Usage: teacher_matting.py RUN METHOD FRAME [FRAME...]   -> <clip>/fh_teach_<method>_<run>/"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pymatting import estimate_alpha_cf, estimate_alpha_lkm

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

run, method, frames = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3:]]
clip, a, b, mdir, d8, d48 = RUNS[run]
F, M, A8, A48 = (index(B / clip / x) for x in ("frames", mdir, d8, d48))
out = B / clip / f"fh_teach_{method}_{run}"
out.mkdir(exist_ok=True)
for k in frames:
    t0 = time.time()
    img = np.asarray(Image.open(F[k]).convert("RGB")).astype(np.float64) / 255
    a8, a48 = load_alpha(A8[k]), load_alpha(A48[k])
    mm = (load_alpha(M[k]) > 0.5).astype(np.uint8)
    fg = cv2.erode(((a8 > 0.97) & (a48 > 0.97)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    far = cv2.distanceTransform(1 - mm, cv2.DIST_L2, 5) > 4
    bg = (a8 < 0.02) & (a48 < 0.02) & far
    tri = np.full(a8.shape, 0.5)
    tri[fg], tri[bg] = 1.0, 0.0
    ys, xs = np.nonzero(tri == 0.5)
    y0, y1 = max(0, ys.min() - 16), min(tri.shape[0], ys.max() + 17)
    x0, x1 = max(0, xs.min() - 16), min(tri.shape[1], xs.max() + 17)
    est = estimate_alpha_cf if method == "cf" else estimate_alpha_lkm
    alpha = a8.astype(np.float64).copy()
    alpha[fg], alpha[bg] = 1.0, 0.0
    alpha[y0:y1, x0:x1] = np.clip(est(img[y0:y1, x0:x1], tri[y0:y1, x0:x1]), 0, 1)
    Image.fromarray((alpha * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
    print(run, method, k, f"unknown {int((tri == 0.5).sum())} px, box {y1-y0}x{x1-x0}, {time.time()-t0:.0f}s", flush=True)
