"""Truth-free mask-quality signals for choosing the edge region (rule v6 candidate).
Per frame, from the subject mask and the 48 px pass (the pass that may overrule the mask):
  rej  = mask pixels deeper than 3 px inside the mask edge where a48 < 0.3, per perimeter px
         (the matte rejects what the mask claims: background people / set swallowed by the mask)
  ext  = pixels more than 4 px outside the mask where a48 > 0.5, per perimeter px
         (the matte reaches past the mask: hair or a mask that is too tight)
  also the 8 px vs 48 px disagreement mean |a48 - a8| in the +-24 px band.
Truth only for the label: edge MAE of each pass in the scored band (valid, rows 45:1030).
Prints per run means and writes per-frame rows to logs/mask_disagreement_frames.csv."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

rows = []
print(f"{'run':10}{'rej':>8}{'ext':>8}{'|48-8|':>8}{'mae8':>8}{'mae48':>8}  better")
for r, (c, a, b, md, d8, d48) in RUNS.items():
    T, M, BM, A8, A48 = (index(B / c / x) for x in ("keyer", md, "masks", d8, d48))
    V = index(B / c / "valid") if (B / c / "valid").exists() else None
    acc = []
    for k in range(a, b + 1):
        if k not in A8 or k not in A48 or k not in M:
            continue
        m = (load_alpha(M[k]) > 0.5).astype(np.uint8)
        a8, a48, t = load_alpha(A8[k]), load_alpha(A48[k]), load_alpha(T[k])
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = max(1.0, sum(cv2.arcLength(x, True) for x in cs))
        din, dout = cv2.distanceTransform(m, cv2.DIST_L2, 5), cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
        rows_ok = np.zeros_like(m, bool); rows_ok[45:1030] = True
        rej = ((din > 3) & (a48 < 0.3) & rows_ok).sum() / per
        ext = ((dout > 4) & (dout <= 48) & (a48 > 0.5) & rows_ok).sum() / per
        band = (din <= 24) & (dout <= 24) & rows_ok
        dis = float(np.abs(a48 - a8)[band].mean())
        bm = (load_alpha(BM[k]) > 0.5).astype(np.uint8)
        sc = (cv2.dilate(bm, np.ones((3, 3), np.uint8), iterations=24) > 0) & ~(cv2.erode(bm, np.ones((3, 3), np.uint8), iterations=24) > 0)
        sc &= rows_ok
        if V:
            sc &= load_alpha(V[k]) > 0.5
        e8, e48 = float(np.abs(a8 - t)[sc].mean()), float(np.abs(a48 - t)[sc].mean())
        rows.append([r, k, rej, ext, dis, e8, e48])
        acc.append([rej, ext, dis, e8, e48])
    x = np.mean(acc, 0)
    print(f"{r:10}{x[0]:8.2f}{x[1]:8.2f}{x[2]:8.3f}{x[3]:8.4f}{x[4]:8.4f}  {'48' if x[4] < x[3] else '8'} ({100*(x[4]-x[3])/x[3]:+.0f}%)")
out = Path(__file__).parents[1] / "logs" / "mask_disagreement_frames.csv"
with open(out, "w", newline="") as f:
    csv.writer(f).writerows([["run", "frame", "rej", "ext", "dis", "mae8", "mae48"]] + rows)
