"""Leave-one-shot-out feather correction: predict log(width_truth / width_matte) from the shot
fingerprint (ridge on the other shots), apply the variant whose expected width change is closest.
Variant width factors are measured on the training shots (median ratio of variant to matte width is
approximated by the variant's sigma/gain). Reports mean edge MAE: matte, oracle variant, predicted."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
F = json.loads((HERE / "feather_study.json").read_text())
D = json.loads((HERE / "shot_db_v0.json").read_text())["records"]
names = [n for n in F if n in D]
feats = ["area", "complexity", "shape_chg", "speed", "soft_w", "bg_busy", "contrast", "noise",
         "disagree", "ext48"]
X = np.array([[np.log1p(max(D[n]["fingerprint"][f] or 0, 0)) for f in feats] for n in names])
y = np.array([np.log(F[n]["width_truth"] / F[n]["width_matte"]) for n in names])
variants = [k for k in F[names[0]] if not k.startswith("width")]


def target_variant(ratio_log):
    # positive -> truth softer -> blur; map log-ratio to a variant by thresholds
    if ratio_log > 0.25:
        return "blur1.5"
    if ratio_log > 0.10:
        return "blur1.0"
    if ratio_log > 0.03:
        return "blur0.5"
    if ratio_log < -0.15:
        return "gain1.25"
    return "matte"


shots = [D[n]["shot"] for n in names]
pred, chosen = [], []
for i, n in enumerate(names):
    tr = [j for j in range(len(names)) if shots[j] != shots[i]]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    A = np.hstack([Z[tr], np.ones((len(tr), 1))])
    coef = np.linalg.solve(A.T @ A + 3.0 * np.eye(A.shape[1]), A.T @ y[tr])
    p = float(np.append(Z[i], 1) @ coef)
    pred.append(p)
    chosen.append(target_variant(p))
res = {
    "windows": len(names),
    "matte": round(float(np.mean([F[n]["matte"] for n in names])), 5),
    "oracle": round(float(np.mean([min(F[n][v] for v in variants) for n in names])), 5),
    "true_ratio_rule": round(float(np.mean([F[n][target_variant(r)] for n, r in zip(names, y, strict=True)])), 5),
    "predicted": round(float(np.mean([F[n][c] for n, c in zip(names, chosen, strict=True)])), 5),
    "corr_pred_true_ratio": round(float(np.corrcoef(pred, y)[0, 1]), 3),
    "chosen": dict(zip(names, chosen, strict=True)),
}
print(json.dumps(res, indent=1))
(HERE / "feather_evaluation.json").write_text(json.dumps(res, indent=1))
