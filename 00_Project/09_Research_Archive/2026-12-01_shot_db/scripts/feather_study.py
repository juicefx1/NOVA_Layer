"""Feather: is the 8 px matte's edge too hard or too soft against the truth, and can a per-shot
feather correction learned from other shots reduce the error?

Per window (8 px matte on the real SAM track; truth = key / linear key / artist comp matte; the
crowd plate's hard vendor roto is left out because a spline truth always rewards hardness):
  width_truth / width_matte   pixels with 0.1 < alpha < 0.9 per edge length (edge transition width)
  feather variants of the matte, applied only within 24 px of its 0.5 edge:
    blur s     Gaussian blur, sigma s px (softer)
    gain g     alpha' = clip((alpha - 0.5) * g + 0.5) (harder)
  edge MAE (+/-24 px of the truth edge, valid, rows 45:1030) for each variant.
Writes feather_study.json (incremental). Usage: feather_study.py [WINDOW ...]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
B = ROOT / "06_Test/benchmarks"
OUT = Path(__file__).resolve().parents[1] / "feather_study.json"
BLURS = (0.5, 1.0, 1.5, 2.0, 3.0)
GAINS = (1.25, 1.5, 2.0)


def num(p):
    return int("".join(c for c in p.stem if c.isdigit()))


def idx(folder):
    return {num(p): p for p in folder.glob("*.png")} if folder.exists() else {}


def gray(p):
    a = np.asarray(Image.open(p))
    return (a[..., 0] if a.ndim == 3 else a).astype(np.float32) / 255


def width(alpha, edge_len):
    return float(((alpha > 0.1) & (alpha < 0.9)).sum() / max(edge_len, 1))


def window(name):
    G = B / name
    T, M = idx(G / "keyer"), idx(G / "model_s8")
    V = idx(G / "valid")
    frames = sorted(set(T) & set(M))
    acc = {"width_truth": [], "width_matte": []}
    k49 = np.ones((49, 49), np.uint8)
    for n in frames:
        t, m = gray(T[n]), gray(M[n])
        v = gray(V[n]) > 0.5 if n in V else np.ones_like(t, bool)
        v[:45] = False
        v[1030:] = False
        tm = t > 0.5
        band = (cv2.dilate(tm.astype(np.uint8), k49) > 0) & ~(cv2.erode(tm.astype(np.uint8), k49) > 0) & v
        cs, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        tlen = sum(cv2.arcLength(c, True) for c in cs)
        cs, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        mlen = sum(cv2.arcLength(c, True) for c in cs)
        acc["width_truth"].append(width(np.where(band, t, 0), tlen))
        acc["width_matte"].append(width(np.where(band, m, 0), mlen))
        mb = (cv2.dilate((m > 0.5).astype(np.uint8), k49) > 0) & ~(cv2.erode((m > 0.5).astype(np.uint8), k49) > 0)
        variants = {"matte": m}
        for s in BLURS:
            variants[f"blur{s}"] = np.where(mb, cv2.GaussianBlur(m, (0, 0), s), m)
        for g in GAINS:
            variants[f"gain{g}"] = np.where(mb, np.clip((m - 0.5) * g + 0.5, 0, 1), m)
        for key, a in variants.items():
            acc.setdefault(key, []).append(float(np.abs(a - t)[band].mean()))
    return {k: round(float(np.mean(x)), 5) for k, x in acc.items()}


if __name__ == "__main__":
    db = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = sys.argv[1:] or sorted(
        p.name for p in B.iterdir()
        if (p / "keyer").is_dir() and (p / "model_s8").is_dir() and not p.name.startswith("kr_")
        and (p / "sam2s_shape_masks").is_dir())
    for name in names:
        if name in db:
            continue
        db[name] = window(name)
        OUT.write_text(json.dumps(db, indent=1))
        print(name, db[name]["width_truth"], db[name]["width_matte"], db[name]["matte"],
              min((v, k) for k, v in db[name].items() if not k.startswith("width")), flush=True)
