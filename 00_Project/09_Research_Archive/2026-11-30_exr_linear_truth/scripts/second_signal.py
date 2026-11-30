"""Truth-free candidate signals on all real-SAM-mask runs (model_s8 / model_s48 + sam2s_shape_masks),
against which pass has the lower edge MAE. Signals per frame, averaged per run:
  ext   = alpha mass of the 48 px pass more than 4 px outside the SAM mask, per mask perimeter px
  ext8  = the same for the 8 px pass
  gap   = ext - ext8  (how much extra matte the wide region finds outside the mask)
  dis   = mean |a48 - a8| in the +-24 px band of the mask
  shape = rule v5 shape change (consecutive centre-aligned 1 - IoU of the SAM masks)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha  # noqa: E402

B = Path.home() / "mnt/NOVA_Layer/06_Test/benchmarks"
runs = sorted(p.name for p in B.iterdir() if (p / "model_s8").is_dir() and (p / "model_s48").is_dir() and (p / "sam2s_shape_masks").is_dir())
k3 = np.ones((3, 3), np.uint8)
print(f"{'run':24}{'shape':>7}{'ext':>7}{'ext8':>7}{'gap':>7}{'dis':>7}{'mae8':>8}{'mae48':>8}  better")
rows = []
for r in runs:
    T, M, BM = index(B / r / "keyer"), index(B / r / "sam2s_shape_masks"), index(B / r / "masks")
    A8, A48 = index(B / r / "model_s8"), index(B / r / "model_s48")
    V = index(B / r / "valid") if (B / r / "valid").exists() else None
    acc, prev = [], None
    for k in sorted(set(A8) & set(A48) & set(M) & set(T)):
        m = (load_alpha(M[k]) > 0.5).astype(np.uint8); a8, a48, t = load_alpha(A8[k]), load_alpha(A48[k]), load_alpha(T[k])
        ok = np.zeros_like(m, bool); ok[45:1030] = True
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = max(1.0, sum(cv2.arcLength(x, True) for x in cs))
        dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5); din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        outside = (dout > 4) & (dout <= 48) & ok
        ext, ext8 = a48[outside].sum() / per, a8[outside].sum() / per
        dis = float(np.abs(a48 - a8)[(din <= 24) & (dout <= 24) & ok].mean())
        shape = np.nan
        if prev is not None:
            ys, xs = np.nonzero(m); pys, pxs = np.nonzero(prev)
            c = np.roll(np.roll(prev, int(round(ys.mean() - pys.mean())), 0), int(round(xs.mean() - pxs.mean())), 1)
            shape = 1 - (m & c).sum() / max((m | c).sum(), 1)
        prev = m.astype(bool)
        bm = (load_alpha(BM[k]) > 0.5).astype(np.uint8)
        sc = (cv2.dilate(bm, k3, iterations=24) > 0) & ~(cv2.erode(bm, k3, iterations=24) > 0) & ok
        if V:
            sc &= load_alpha(V[k]) > 0.5
        acc.append([shape, ext, ext8, ext - ext8, dis, np.abs(a8 - t)[sc].mean(), np.abs(a48 - t)[sc].mean()])
    x = np.nanmean(np.array(acc, float), 0)
    rows.append((r, x))
    print(f"{r:24}{x[0]:7.3f}{x[1]:7.2f}{x[2]:7.2f}{x[3]:7.2f}{x[4]:7.3f}{x[5]:8.4f}{x[6]:8.4f}  {'48' if x[6] < x[5] else '8'} ({100 * (x[6] - x[5]) / x[5]:+.0f}%)")
# policy means over all runs (edge MAE): always 8 / always 48 / per-run best / rule v5 (shape >= 0.035)
m8 = np.mean([x[5] for _, x in rows]); m48 = np.mean([x[6] for _, x in rows]); best = np.mean([min(x[5], x[6]) for _, x in rows])
v5 = np.mean([x[6] if x[0] >= 0.035 else x[5] for _, x in rows])
print(f"runs {len(rows)}  always 8 {m8:.4f}  always 48 {m48:.4f}  best {best:.4f}  v5 {v5:.4f}  "
      f"48 better in {sum(x[6] < x[5] for _, x in rows)}")
