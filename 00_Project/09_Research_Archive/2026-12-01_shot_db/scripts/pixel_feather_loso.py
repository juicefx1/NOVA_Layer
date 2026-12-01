"""Leave-one-shot-out per-pixel alpha correction: learn (truth - matte8) from the other shots'
edge-band pixels (gradient boosting on truth-free features), apply it to the held-out shot.
Also: in-shot reference (train on the window's first frame, test on its other frames).
MAE on the sampled edge-band pixels (uniform within 24 px of the matte edge) for:
  matte, corrected (full / half step), and per feature group.
Usage: pixel_feather_loso.py [--drop name,name] [--tag TAG]"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[4]
PX = ROOT / "06_Test/reports/feather_px"
HERE = Path(__file__).resolve().parents[1]
DB = json.loads((HERE / "shot_db_v0.json").read_text())["records"]

ap = argparse.ArgumentParser()
ap.add_argument("--drop", default="")
ap.add_argument("--tag", default="all")
ap.add_argument("--per-window", type=int, default=12000)
ap.add_argument("--only", default="", help="use only windows whose name starts with this prefix")
a = ap.parse_args()
data = {p.stem: np.load(p) for p in sorted(PX.glob("*.npz")) if p.stem.startswith(a.only)}
names = list(next(iter(data.values()))["names"])
keep = [i for i, n in enumerate(names) if n not in a.drop.split(",")]
rng = np.random.default_rng(0)


def model():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                         min_samples_leaf=200, l2_regularization=1.0)


res = {}
for w, d in data.items():
    shot = DB[w]["shot"]
    Xtr, ytr = [], []
    for w2, d2 in data.items():
        if DB[w2]["shot"] == shot:
            continue
        pick = rng.choice(len(d2["y"]), min(a.per_window, len(d2["y"])), replace=False)
        Xtr.append(d2["X"][pick][:, keep])
        ytr.append(d2["y"][pick])
    m = model().fit(np.vstack(Xtr), np.concatenate(ytr))
    X, y = d["X"][:, keep], d["y"]
    m8 = d["X"][:, names.index("m8")]
    truth = m8 + y
    pred = m.predict(X)
    out = {"matte": float(np.abs(y).mean())}
    for s in (1.0, 0.5):
        out[f"loso_{s}"] = float(np.abs(np.clip(m8 + s * pred, 0, 1) - truth).mean())
    # in-shot reference: first frame trains, the rest test
    fr = d["frame"]
    first = fr == fr.min()
    mi = model().fit(X[first], y[first])
    rest = ~first
    out["inshot_matte"] = float(np.abs(y[rest]).mean())
    out["inshot"] = float(np.abs(np.clip(m8[rest] + mi.predict(X[rest]), 0, 1) - truth[rest]).mean())
    res[w] = {k: round(v, 5) for k, v in out.items()}
    print(w, res[w], flush=True)
summary = {k: round(float(np.mean([r[k] for r in res.values()])), 5) for k in next(iter(res.values()))}
summary["loso_better_windows"] = sum(r["loso_1.0"] < r["matte"] for r in res.values())
summary["windows"] = len(res)
print("SUMMARY", summary)
(HERE / f"pixel_feather_{a.tag}.json").write_text(json.dumps({"summary": summary, "windows": res,
                                                              "features": [names[i] for i in keep]}, indent=1))
