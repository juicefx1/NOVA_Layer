"""How little labelling is enough? Key frames every K frames, but only N labelled pixels per key
frame inside the edge zone (simulated clicks/brush dabs), drawn half from pixels where the passes
are soft or disagree (where an artist would look) and half uniformly.
  exact : the label is the true alpha at the pixel
  binary: the label is 1 if truth > 0.5 else 0 (an artist saying "hair here" / "not hair")
  hint  : the artist marks hair / not hair (truth > 0.05); hair pixels take max(a8, a48), not-hair 0
One pooled model; non-key frames written to fh_sp<mode><N>_<run>.
Usage: fh_sparse.py RUN K N MODE"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

run, K, N, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
clip, a, b, mdir, d8, d48 = RUNS[run]
CACHE = Path.home() / "fhc"
rng = np.random.default_rng(0)
V = index(B / clip / "valid") if (B / clip / "valid").exists() else None
keys = list(range(a, b + 1, K))
Xs, ys = [], []
for k in keys:
    d = np.load(CACHE / f"{run}_{k}.npz")
    X, t = d["X"].astype(np.float32), d["t"].astype(np.float32)
    w = int(d["shape"][1])
    use = ((d["idx"] // w) >= 45) & ((d["idx"] // w) < 1030)
    if V:
        use &= load_alpha(V[k]).reshape(-1)[d["idx"]] > 0.5
    X, t = X[use], t[use]
    inter = (np.abs(X[:, 2]) > 0.05) | ((X[:, 1] > 0.02) & (X[:, 1] < 0.98)) | ((X[:, 0] > 0.02) & (X[:, 0] < 0.98))
    i1 = rng.choice(np.flatnonzero(inter), min(N // 2, inter.sum()), replace=False)
    i0 = rng.choice(len(t), N - len(i1), replace=False)
    pick = np.concatenate([i1, i0])
    if mode == "exact":
        y = t[pick]
    elif mode == "binary":
        y = (t[pick] > 0.5).astype(np.float32)
    else:  # hint: the artist only says hair / not hair (truth > 0.05); hair keeps the AI's soft value
        y = np.where(t[pick] > 0.05, np.maximum(X[pick, 0], X[pick, 1]), 0.0).astype(np.float32)
    Xs.append(X[pick]); ys.append(y)
Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
leaf = max(5, min(80, len(ytr) // 200))
model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                      min_samples_leaf=leaf, l2_regularization=1.0, random_state=0)
model.fit(Xtr, ytr)
A8 = index(B / clip / d8)
out = B / clip / f"fh_sp{mode}{N}_{run}"
out.mkdir(exist_ok=True)
for k in range(a, b + 1):
    if k in keys:
        continue
    d = np.load(CACHE / f"{run}_{k}.npz")
    a8 = load_alpha(A8[k]).astype(np.float32)
    flat = a8.reshape(-1).copy()
    flat[d["idx"]] = np.clip(model.predict(d["X"].astype(np.float32)), 0, 1)
    Image.fromarray((flat.reshape(a8.shape) * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
print(run, K, N, mode, "labels", len(ytr))
