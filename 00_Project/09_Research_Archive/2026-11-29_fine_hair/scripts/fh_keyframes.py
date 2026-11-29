"""Keyframe workflow simulation: a corrected (truth) frame every K frames of a run.
  blend  : one model per key frame; a frame between two keys gets the two models' predictions
           mixed by distance (after the last key: the last key's model only)
  pooled : one model trained on all key frames together
Only non-key frames are written (dirs fh_kf<K>b_<run>, fh_kf<K>p_<run>) and so scored.
Features, valid-truth filter, input-only stratified sampling and model as in fh_transfer.py.
Usage: fh_keyframes.py RUN K"""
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
run, K = sys.argv[1], int(sys.argv[2])
clip, a, b, mdir, d8, d48 = RUNS[run]
rng = np.random.default_rng(0)
vdir = B / clip / "valid"
V = index(vdir) if vdir.exists() else None


def rows(k, cap):
    d = np.load(CACHE / f"{run}_{k}.npz")
    X, t = d["X"].astype(np.float32), d["t"].astype(np.float32)
    w = int(d["shape"][1])
    use = ((d["idx"] // w) >= 45) & ((d["idx"] // w) < 1030)
    if V:
        use &= load_alpha(V[k]).reshape(-1)[d["idx"]] > 0.5
    X, t = X[use], t[use]
    inter = (np.abs(X[:, 2]) > 0.05) | ((X[:, 1] > 0.02) & (X[:, 1] < 0.98)) | ((X[:, 0] > 0.02) & (X[:, 0] < 0.98))
    i1, i0 = np.flatnonzero(inter), np.flatnonzero(~inter)
    n1, n0 = min(cap, len(i1)), min(cap, len(i0))
    pick = np.concatenate([rng.choice(i1, n1, replace=False), rng.choice(i0, n0, replace=False)])
    wt = np.concatenate([np.full(n1, len(i1) / max(n1, 1)), np.full(n0, len(i0) / max(n0, 1))])
    return X[pick], t[pick], wt


def fit(keys, cap):
    parts = [rows(k, cap) for k in keys]
    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
                                      min_samples_leaf=80, l2_regularization=1.0, random_state=0)
    m.fit(*(np.concatenate([p[i] for p in parts]) for i in range(2)),
          sample_weight=np.concatenate([p[2] for p in parts]))
    return m


keys = list(range(a, b + 1, K))
per_key = {k: fit([k], 40000) for k in keys}
pooled = fit(keys, max(10000, 40000 // len(keys)))
A8 = index(B / clip / d8)
outb, outp = B / clip / f"fh_kf{K}b_{run}", B / clip / f"fh_kf{K}p_{run}"
outb.mkdir(exist_ok=True); outp.mkdir(exist_ok=True)
for k in range(a, b + 1):
    if k in per_key:
        continue
    d = np.load(CACHE / f"{run}_{k}.npz")
    Xt = d["X"].astype(np.float32)
    k0 = max(x for x in keys if x < k)
    nxt = [x for x in keys if x > k]
    p0 = per_key[k0].predict(Xt)
    if nxt:
        w = (k - k0) / (nxt[0] - k0)
        p = (1 - w) * p0 + w * per_key[nxt[0]].predict(Xt)
    else:
        p = p0
    a8 = load_alpha(A8[k]).astype(np.float32)
    for out, pred in ((outb, p), (outp, pooled.predict(Xt))):
        flat = a8.reshape(-1).copy()
        flat[d["idx"]] = np.clip(pred, 0, 1)
        Image.fromarray((flat.reshape(a8.shape) * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
print(run, "K", K, "keys", keys)
