"""Score the learned fine-hair mattes against the passes, the v5 rule and the per-pixel oracle.
edge  = MAE in the +-24 px band of the benchmark mask (valid, rows 45:1030) - same as split_fuse.
outer = fine-hair zone 2-48 px outside the benchmark mask: recall / false (alpha mass vs truth), MAE.
Usage: fh_score.py SUBSET [SUBSET...]   (learned dirs fh_<subset>_<run>)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

RULE48 = {"long", "wind_m", "wind_s2t", "wind_s2s"}  # shot_rules_v5 recommends 48 px for these
subsets = sys.argv[1:]
methods = ["8px", "48px", "rule_v5", "oracle"] + [f"learn_{s}" for s in subsets]
tot = {m: np.zeros(6) for m in methods}
print(f"{'run':10}" + "".join(f"{m:>22}" for m in methods))
print(f"{'':10}" + "".join(f"{'edge  rec/false':>22}" for _ in methods))
for r, (clip, a, b, mdir, d8, d48) in RUNS.items():
    T, M, A8, A48 = (index(B / clip / x) for x in ("keyer", "masks", d8, d48))
    V = index(B / clip / "valid") if (B / clip / "valid").exists() else None
    L = {s: index(B / clip / f"fh_{s}_{r}") for s in subsets}
    acc = {m: np.zeros(6) for m in methods}  # edge abs, edge n, outer min, outer over, outer truth, outer abs
    ks = [k for k in range(a, b + 1) if all(k in L[s] for s in subsets)]
    if not ks:
        continue
    for k in ks:
        t, a8, a48 = load_alpha(T[k]), load_alpha(A8[k]), load_alpha(A48[k])
        bm = (load_alpha(M[k]) > 0.5).astype(np.uint8)
        er = cv2.erode(bm, np.ones((3, 3), np.uint8), iterations=24) > 0
        di = cv2.dilate(bm, np.ones((3, 3), np.uint8), iterations=24) > 0
        sc = di & ~er
        d = cv2.distanceTransform(1 - bm, cv2.DIST_L2, 5)
        oz = (d > 2) & (d <= 48)
        for z in (sc, oz):
            z[:45] = False; z[1030:] = False
            if V:
                z &= load_alpha(V[k]) > 0.5
        out = {"8px": a8, "48px": a48, "rule_v5": a48 if r in RULE48 else a8,
               "oracle": np.where(np.abs(a8 - t) < np.abs(a48 - t), a8, a48)}
        for s in subsets:
            out[f"learn_{s}"] = load_alpha(L[s][k])
        for m, v in out.items():
            e = np.abs(v - t)
            acc[m] += [e[sc].sum(), sc.sum(), np.minimum(v, t)[oz].sum(), np.maximum(v - t, 0)[oz].sum(),
                       t[oz].sum(), e[oz].sum()]
    row = f"{r:10}"
    for m in methods:
        x = acc[m]
        row += f"{x[0]/x[1]:9.4f} {x[2]/x[4]:5.2f}/{x[3]/x[4]:5.2f} "
        tot[m] += np.array([x[0] / x[1], x[2] / x[4], x[3] / x[4], 1, 0, 0])
    print(row)
print(f"{'mean':10}" + "".join(f"{tot[m][0]/tot[m][3]:9.4f} {tot[m][1]/tot[m][3]:5.2f}/{tot[m][2]/tot[m][3]:5.2f} " for m in methods))
