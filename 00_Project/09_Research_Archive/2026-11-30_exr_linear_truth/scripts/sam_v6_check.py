"""Rule v5 vs the v6 candidate (v5 or rej >= 1.0) on real SAM 2.1 Small masks.
Renders: model_s8 / model_s48 (8 px default / 48 px flying-hair presets, HR-2K 1280 via ComfyUI)
from sam2s_shape_masks; shape change per clip from logs/sam2_shape_check.log (SAM column).
rej = mask pixels > 3 px inside the mask where a48 < 0.3, per perimeter px (truth-free).
Edge MAE in the scored band (benchmark mask +-24 px, valid, rows 45:1030)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha  # noqa: E402

B = Path.home() / "mnt/NOVA_Layer/06_Test/benchmarks"
SHAPE = {"kb_102_013_man": 0.004, "kb_101_056_flyaway": 0.006, "short_hair": 0.005,
         "long_hair": 0.050, "kb_101_012_windhair": 0.036, "kb_107_012_field": 0.037,
         "kb_102_008_messy": 0.006, "kb_116_028_longback": 0.008, "kb_102_014_green": 0.010}
res = {}
print(f"{'clip':22}{'shape':>7}{'rej':>7}{'mae8':>8}{'mae48':>8}  better  v5  v6")
for c, shape in SHAPE.items():
    T, M, BM = index(B / c / "keyer"), index(B / c / "sam2s_shape_masks"), index(B / c / "masks")
    A8, A48 = index(B / c / "model_s8"), index(B / c / "model_s48")
    V = index(B / c / "valid") if (B / c / "valid").exists() else None
    acc = []
    for k in sorted(set(A8) & set(A48) & set(M)):
        m = (load_alpha(M[k]) > 0.5).astype(np.uint8)
        a8, a48, t = load_alpha(A8[k]), load_alpha(A48[k]), load_alpha(T[k])
        ok = np.zeros_like(m, bool); ok[45:1030] = True
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = max(1.0, sum(cv2.arcLength(x, True) for x in cs))
        rej = ((cv2.distanceTransform(m, cv2.DIST_L2, 5) > 3) & (a48 < 0.3) & ok).sum() / per
        bm = (load_alpha(BM[k]) > 0.5).astype(np.uint8)
        k3 = np.ones((3, 3), np.uint8)
        sc = (cv2.dilate(bm, k3, iterations=24) > 0) & ~(cv2.erode(bm, k3, iterations=24) > 0) & ok
        if V:
            sc &= load_alpha(V[k]) > 0.5
        acc.append([rej, np.abs(a8 - t)[sc].mean(), np.abs(a48 - t)[sc].mean()])
    rej, e8, e48 = np.mean(acc, 0)
    v5 = 48 if shape >= 0.035 else 8
    v6 = 48 if (v5 == 48 or rej >= 1.0) else 8
    res[c] = (e8, e48, v5, v6)
    print(f"{c:22}{shape:7.3f}{rej:7.2f}{e8:8.4f}{e48:8.4f}  {'48' if e48 < e8 else '8':>6}{v5:4}{v6:4}")
pick = lambda i: np.mean([v[0] if v[i] == 8 else v[1] for v in res.values()])  # noqa: E731
print(f"policy mean edge MAE: always 8 {np.mean([v[0] for v in res.values()]):.4f}  "
      f"always 48 {np.mean([v[1] for v in res.values()]):.4f}  best {np.mean([min(v[:2]) for v in res.values()]):.4f}  "
      f"v5 {pick(2):.4f}  v6 {pick(3):.4f}")
