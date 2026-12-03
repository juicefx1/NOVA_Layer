"""Leave-one-shot-out evaluation of the shot DB v0 (no truth of the held-out shot is used).

1. Expected error: predict a window's 8 px edge MAE from its fingerprint, using only the other
   shots: k-nearest neighbours (standardised log features, k=3, distance-weighted) and ridge
   regression; compared with predicting the mean. Spearman rank correlation and prediction MAE.
2. Setting: choose 8 or 48 px by the neighbours' mean (edge48 - edge8); compared with always 8 px
   (rule v6), rule v5 (shape_chg >= 0.035 -> 48) and the oracle.
Usage: evaluate_shot_db.py [--exclude PREFIX ...] [--features a,b,c]"""
import argparse
import json
from pathlib import Path

import numpy as np

DB = Path(__file__).resolve().parents[1] / "shot_db_v0.json"
ALL = ["area", "complexity", "shape_chg", "speed", "soft_w", "bg_busy", "contrast", "noise",
       "disagree", "ext48", "blur_soft"]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--features", default=",".join(ALL))
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    feats = a.features.split(",")
    recs = [r for r in json.loads(DB.read_text())["records"].values()
            if not any(r["window"].startswith(e) for e in a.exclude)]
    X = np.array([[np.log1p(max(r["fingerprint"][f] or 0, 0)) for f in feats] for r in recs])
    y8 = np.array([r["outcome"]["edge8"] for r in recs])
    y48 = np.array([r["outcome"]["edge48"] for r in recs])
    shots = [r["shot"] for r in recs]
    pk, pr, pm, choice = [], [], [], []
    for i, r in enumerate(recs):
        train = [j for j in range(len(recs)) if shots[j] != shots[i]]
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        Z = (X - mu) / sd
        d = np.linalg.norm(Z[train] - Z[i], axis=1)
        order = np.argsort(d)[:a.k]
        wts = 1 / (d[order] + 1e-3)
        nb = [train[j] for j in order]
        pk.append(float(np.sum(wts * y8[nb]) / wts.sum()))
        A = np.hstack([Z[train], np.ones((len(train), 1))])
        coef = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ y8[train])
        pr.append(float(np.append(Z[i], 1) @ coef))
        pm.append(float(y8[train].mean()))
        delta = float(np.sum(wts * (y48[nb] - y8[nb])) / wts.sum())
        choice.append(48 if delta < 0 else 8)
    pk, pr, pm = map(np.array, (pk, pr, pm))
    out = {"windows": len(recs), "shots": len(set(shots)), "features": feats,
           "expected_error": {
               name: {"spearman": round(spearman(p, y8), 3), "mae": round(float(np.abs(p - y8).mean()), 4)}
               for name, p in (("knn", pk), ("ridge", pr), ("mean", pm))}}
    pol = np.where(np.array(choice) == 48, y48, y8)
    v5 = np.where(np.array([r["fingerprint"]["shape_chg"] or 0 for r in recs]) >= 0.035, y48, y8)
    out["setting"] = {"knn": round(float(pol.mean()), 4), "always8": round(float(y8.mean()), 4),
                      "rule_v5": round(float(v5.mean()), 4),
                      "oracle": round(float(np.minimum(y8, y48).mean()), 4),
                      "knn_chose_48": [r["window"] for r, c in zip(recs, choice, strict=True) if c == 48],
                      "48_better": [r["window"] for r in recs if r["outcome"]["edge48"] < r["outcome"]["edge8"]]}
    out["per_window"] = {r["window"]: {"edge8": round(float(y), 4), "knn": round(float(p), 4)}
                         for r, y, p in zip(recs, y8, pk, strict=True)}
    print(json.dumps({k: v for k, v in out.items() if k != "per_window"}, indent=1))
    return out


if __name__ == "__main__":
    main()
