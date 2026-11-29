"""Step 2: leave-one-shot-out learning of the edge-zone alpha from the feature stack.

Groups by SHOT (long_hair and windhair are the same shot, LIE_101_012, so they are held out
together). Train a HistGradientBoostingRegressor on the other shots (20k sampled zone pixels per
frame, half where the passes are soft or disagree, chosen from inputs only and reweighted), predict the held-out runs'
zones, write the full matte (a8 outside the zone) as 16-bit PNG to <clip>/fh_learn_<run>/.
Usage: fh_learn.py HELD_OUT_GROUP [feature subset name]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import NAMES, RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

GROUPS = {"lie101012": ["long", "wind_m", "wind_s2t", "wind_s2s"], "short": ["short"],
          "man": ["man"], "flyaway": ["flyaway"],
          # added 2026-11-30 (tracker-like masks v2); set FH_GROUPS=old for the original four shots
          "back": ["back"], "messy": ["messy"], "longback": ["longback"], "green": ["green"]}
if os.environ.get("FH_GROUPS") == "old":
    GROUPS = {g: GROUPS[g] for g in ("lie101012", "short", "man", "flyaway")}
SUBSETS = {
    "all": NAMES,
    "passes": ["a8", "a48", "d48_8", "a8_blur", "a48_blur", "a48_max7", "sdist"],
    "no_colour_ctx": [n for n in NAMES if n not in ("dIB", "dIF", "dFB", "col_a")],
    "no_texture": [n for n in NAMES if n not in ("L_std", "L_hp", "h1_max", "h1_min", "h2_max",
                                                  "h2_min", "coher", "grad")],
    "image_only": [n for n in NAMES if n not in ("a8", "a48", "d48_8", "a8_blur", "a48_blur", "a48_max7")],
}
CACHE = Path.home() / "fhc"
held, subset = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "all")
MODE = sys.argv[3] if len(sys.argv) > 3 else "select"
# regress: predict alpha directly.  select: learn which pass is closer to the truth per pixel
# (the oracle's choice), weighted by how much the choice matters (|a48 - a8|); the output is the
# probability-weighted blend a8 + p (a48 - a8), so it can never leave the range of the two passes.
cols = [NAMES.index(n) for n in SUBSETS[subset]]
rng = np.random.default_rng(0)
WITHIN = held.startswith("within:")
if WITHIN:
    wrun = held.split(":", 1)[1]
    c0, a0, b0 = RUNS[wrun][:3]
    import os
    ntrain = int(os.environ.get("FH_NTRAIN", (b0 - a0 + 1) // 3))  # training frames from the start
    TRAIN_FRAMES = set(range(a0, a0 + ntrain))
    TEST_FROM = int(os.environ.get("FH_TEST_FROM_HALF", "0"))  # 1: predict only the last half
    GROUPS[held] = [wrun]


def train_files():
    if WITHIN:
        return [(wrun, CACHE / f"{wrun}_{k}.npz") for k in sorted(TRAIN_FRAMES)]
    return [(r, p) for g, runs in GROUPS.items() if g != held for r in runs
            for p in sorted(CACHE.glob(f"{r}_*.npz"))]


Xs, ys, ws = [], [], []
for _ in [0]:
    for r, p in train_files():
        if True:
            d = np.load(p)
            X, t = d["X"], d["t"].astype(np.float32)
            # train only where the truth is valid, as in scoring: rows 45:1030 (slate text outside)
            # and the clip's valid mask (keyed truth also holds set pieces / other actors)
            clip = RUNS[r][0]
            k = int(p.stem.split("_")[-1])
            h, w = (int(v) for v in d["shape"])
            rows = d["idx"] // w
            use = (rows >= 45) & (rows < 1030)
            vdir = B / clip / "valid"
            if vdir.exists():
                use &= load_alpha(index(vdir)[k]).reshape(-1)[d["idx"]] > 0.5
            X, t = X[use], t[use]
            # stratify on INPUTS only (truth must not choose the samples): pixels where either
            # pass is soft or they disagree, plus a uniform draw; weights undo the oversampling
            inter = ((np.abs(X[:, 2].astype(np.float32)) > 0.05)
                     | ((X[:, 1] > 0.02) & (X[:, 1] < 0.98)) | ((X[:, 0] > 0.02) & (X[:, 0] < 0.98)))
            i1, i0 = np.flatnonzero(inter), np.flatnonzero(~inter)
            n1, n0 = min(10000, len(i1)), min(10000, len(i0))
            pick = np.concatenate([rng.choice(i1, n1, replace=False), rng.choice(i0, n0, replace=False)])
            w = np.concatenate([np.full(n1, len(i1) / max(n1, 1)), np.full(n0, len(i0) / max(n0, 1))])
            Xs.append(X[pick][:, cols]); ys.append(t[pick]); ws.append(w.astype(np.float32))
X, y, wt = np.concatenate(Xs).astype(np.float32), np.concatenate(ys), np.concatenate(ws)
t0 = time.time()
kw = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=80,
          l2_regularization=1.0, random_state=0)
if MODE == "regress":
    model = HistGradientBoostingRegressor(**kw)
    model.fit(X, y, sample_weight=wt)
else:
    a8c, a48c = X[:, SUBSETS[subset].index("a8")], X[:, SUBSETS[subset].index("a48")]
    gap = np.abs(a48c - a8c)
    lab = (np.abs(a48c - y) < np.abs(a8c - y)).astype(np.int8)
    keep = gap > 0.01
    model = HistGradientBoostingClassifier(**kw)
    model.fit(X[keep], lab[keep], sample_weight=(wt * gap)[keep])
print(f"held {held} subset {subset} mode {MODE}: trained on {len(y)} rows in {time.time()-t0:.0f}s", flush=True)
for r in GROUPS[held]:
    clip, a, b, mdir, d8, d48 = RUNS[r]
    A8 = index(B / clip / d8)
    out = B / clip / f"fh_{subset}{'' if MODE == 'regress' else '_sel'}{('_within' + os.environ.get('FH_TAG', '')) if WITHIN else os.environ.get('FH_TAG', '')}_{r}"
    out.mkdir(exist_ok=True)
    for k in range(a, b + 1):
        if WITHIN and (k in TRAIN_FRAMES or (TEST_FROM and k < a + (b - a + 1) // 2)):
            continue  # only frames the model has not seen (optionally far from the training frames)
        d = np.load(CACHE / f"{r}_{k}.npz")
        a8 = load_alpha(A8[k]).astype(np.float32)
        flat = a8.reshape(-1).copy()
        Xt = d["X"][:, cols].astype(np.float32)
        if MODE == "regress":
            flat[d["idx"]] = np.clip(model.predict(Xt), 0, 1)
        else:
            pa8, pa48 = Xt[:, SUBSETS[subset].index("a8")], Xt[:, SUBSETS[subset].index("a48")]
            flat[d["idx"]] = pa8 + model.predict_proba(Xt)[:, 1] * (pa48 - pa8)
        Image.fromarray((flat.reshape(a8.shape) * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
    print("wrote", out.name, flush=True)
