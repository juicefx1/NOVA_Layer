"""Self-training per shot with no truth at all (automatic sample-frame labels).
Labels = pixels where the two AI passes agree (|a8 - a48| <= TOL); target = their mean. Pixels where
they disagree (the fine-hair zone, mostly) get no label. A model trained on the labelled pixels of
SAMPLE frames (every K-th frame) predicts every frame's edge zone. Feature subsets: "all" (passes +
image) or "image_only" (no pass features: a per-shot learned keyer).
Usage: fh_selftrain.py RUN SUBSET K TOL     -> <clip>/fh_self_<subset>_k<K>_<run>/"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import NAMES, RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

PASS = ("a8", "a48", "d48_8", "a8_blur", "a48_blur", "a48_max7")
run, subset, K, tol = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
cols = list(range(len(NAMES))) if subset == "all" else [i for i, n in enumerate(NAMES) if n not in PASS]
clip, a, b, mdir, d8, d48 = RUNS[run]
CACHE = Path.home() / "fhc"
rng = np.random.default_rng(0)
Xs, ys = [], []
for k in range(a, b + 1, K):
    d = np.load(CACHE / f"{run}_{k}.npz")
    X = d["X"].astype(np.float32)
    a8, a48 = X[:, 0], X[:, 1]
    lab = np.abs(a8 - a48) <= tol
    soft = lab & (((a8 + a48) / 2 > 0.02) & ((a8 + a48) / 2 < 0.98))
    hard = lab & ~soft
    pick = np.concatenate([rng.choice(np.flatnonzero(soft), min(20000, soft.sum()), replace=False),
                           rng.choice(np.flatnonzero(hard), min(20000, hard.sum()), replace=False)])
    Xs.append(X[pick][:, cols]); ys.append(((a8 + a48) / 2)[pick])
model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
                                      min_samples_leaf=80, l2_regularization=1.0, random_state=0)
model.fit(np.concatenate(Xs), np.concatenate(ys))
A8 = index(B / clip / d8)
out = B / clip / f"fh_self_{subset}_k{K}_{run}"
out.mkdir(exist_ok=True)
for k in range(a, b + 1):
    d = np.load(CACHE / f"{run}_{k}.npz")
    a8f = load_alpha(A8[k]).astype(np.float32)
    flat = a8f.reshape(-1).copy()
    flat[d["idx"]] = np.clip(model.predict(d["X"][:, cols].astype(np.float32)), 0, 1)
    Image.fromarray((flat.reshape(a8f.shape) * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
print(run, subset, "K", K, "tol", tol, "rows", sum(len(y) for y in ys))
