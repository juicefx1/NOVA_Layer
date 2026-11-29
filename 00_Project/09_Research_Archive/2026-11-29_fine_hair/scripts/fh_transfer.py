"""Stricter per-shot test: train on ONE frame of one segment, predict another segment of the same
shot (LIE_101_012: long_hair 181-192 and windhair 120-131 are ~50 frames apart, different hair
pose). Same features, sampling, valid-truth filter and model as fh_learn.py (regress mode).
Usage: fh_transfer.py TRAIN_RUN TRAIN_FRAME TEST_RUN"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

CACHE = Path.home() / "fhc"
tr, tf, te = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(0)
d = np.load(CACHE / f"{tr}_{tf}.npz")
X, t = d["X"].astype(np.float32), d["t"].astype(np.float32)
h, w = (int(v) for v in d["shape"])
use = ((d["idx"] // w) >= 45) & ((d["idx"] // w) < 1030)
vdir = B / RUNS[tr][0] / "valid"
if vdir.exists():
    use &= load_alpha(index(vdir)[tf]).reshape(-1)[d["idx"]] > 0.5
X, t = X[use], t[use]
inter = (np.abs(X[:, 2]) > 0.05) | ((X[:, 1] > 0.02) & (X[:, 1] < 0.98)) | ((X[:, 0] > 0.02) & (X[:, 0] < 0.98))
i1, i0 = np.flatnonzero(inter), np.flatnonzero(~inter)
n1, n0 = min(40000, len(i1)), min(40000, len(i0))
pick = np.concatenate([rng.choice(i1, n1, replace=False), rng.choice(i0, n0, replace=False)])
wt = np.concatenate([np.full(n1, len(i1) / n1), np.full(n0, len(i0) / max(n0, 1))])
model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
                                      min_samples_leaf=80, l2_regularization=1.0, random_state=0)
model.fit(X[pick], t[pick], sample_weight=wt)
clip, a, b, mdir, d8, d48 = RUNS[te]
A8 = index(B / clip / d8)
out = B / clip / f"fh_xfer_{tr}{tf}_{te}"
out.mkdir(exist_ok=True)
for k in range(a, b + 1):
    dd = np.load(CACHE / f"{te}_{k}.npz")
    a8 = load_alpha(A8[k]).astype(np.float32)
    flat = a8.reshape(-1).copy()
    flat[dd["idx"]] = np.clip(model.predict(dd["X"].astype(np.float32)), 0, 1)
    Image.fromarray((flat.reshape(a8.shape) * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
print("wrote", out.name)
