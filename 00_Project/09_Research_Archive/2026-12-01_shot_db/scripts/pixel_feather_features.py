"""Per-pixel features (no truth) + target (truth - matte8) in the matte's edge band, per window.

Pixels: up to SAMPLES per frame, uniform within 24 px of the 8 px matte's 0.5 edge (the band the
artist would touch; chosen without the truth), rows 45:1030, valid. Features:
  m8, m48, m48-m8, signed distance to the m8 edge (+ inside), m8 local mean/std (9 and 25 px),
  luminance, Lab, local luminance std (texture), gradient magnitude,
  colour-unmix alpha: alpha_c = <I - B, F - B> / |F - B|^2 with F / B the mean colour of nearby
  m8 > 0.95 / < 0.05 pixels (25 px), |F - B| (how separable the colours are), |I - F|, |I - B|,
  window-level soft_w and speed (shot DB fingerprint).
Saves 06_Test/reports/feather_px/<window>.npz (X, y, frame). Usage: pixel_feather_features.py [W..]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
B = ROOT / "06_Test/benchmarks"
OUT = ROOT / "06_Test/reports/feather_px"
DB = json.loads((Path(__file__).resolve().parents[1] / "shot_db_v0.json").read_text())["records"]
SAMPLES = 6000
NAMES = ["m8", "m48", "d48", "sdist", "mean9", "std9", "mean25", "std25", "lum", "L", "a", "b",
         "tex", "grad", "alpha_c", "fb_sep", "dist_f", "dist_b", "soft_w", "speed"]


def num(p):
    return int("".join(c for c in p.stem if c.isdigit()))


def idx(folder):
    return {num(p): p for p in folder.glob("*.png")} if folder.exists() else {}


def gray(p):
    a = np.asarray(Image.open(p))
    return (a[..., 0] if a.ndim == 3 else a).astype(np.float32) / 255


def box(a, k):
    return cv2.blur(a, (k, k))


def window(name):
    G = B / name
    T, M8, M48, V, F = (idx(G / d) for d in ("keyer", "model_s8", "model_s48", "valid", "frames"))
    rng = np.random.default_rng(0)
    rows, ys, frames = [], [], []
    fp = DB[name]["fingerprint"]
    for n in sorted(set(T) & set(M8) & set(M48) & set(F)):
        t, m8, m48 = gray(T[n]), gray(M8[n]), gray(M48[n])
        rgb = np.asarray(Image.open(F[n]).convert("RGB")).astype(np.float32) / 255
        v = gray(V[n]) > 0.5 if n in V else np.ones_like(t, bool)
        v[:45] = False
        v[1030:] = False
        hard = (m8 > 0.5).astype(np.uint8)
        din = cv2.distanceTransform(hard, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 5)
        sd = np.where(hard > 0, din, -dout)
        band = (np.abs(sd) <= 24) & v
        yy, xx = np.nonzero(band)
        if len(yy) == 0:
            continue
        pick = rng.choice(len(yy), min(SAMPLES, len(yy)), replace=False)
        yy, xx = yy[pick], xx[pick]
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        lab = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) / 255
        mean9, mean25 = box(m8, 9), box(m8, 25)
        std9 = np.sqrt(np.maximum(box(m8 * m8, 9) - mean9 ** 2, 0))
        std25 = np.sqrt(np.maximum(box(m8 * m8, 25) - mean25 ** 2, 0))
        tex = np.sqrt(np.maximum(box(lum * lum, 7) - box(lum, 7) ** 2, 0))
        gx, gy = cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1)
        fg = (m8 > 0.95).astype(np.float32)
        bg = (m8 < 0.05).astype(np.float32)
        k = (51, 51)
        Fc = cv2.blur(rgb * fg[..., None], k) / (cv2.blur(fg, k)[..., None] + 1e-4)
        Bc = cv2.blur(rgb * bg[..., None], k) / (cv2.blur(bg, k)[..., None] + 1e-4)
        I, Fp, Bp = rgb[yy, xx], Fc[yy, xx], Bc[yy, xx]
        fb = Fp - Bp
        sep = np.linalg.norm(fb, axis=1)
        alpha_c = np.clip(np.sum((I - Bp) * fb, 1) / (sep ** 2 + 1e-4), -0.5, 1.5)
        X = np.stack([m8[yy, xx], m48[yy, xx], (m48 - m8)[yy, xx], sd[yy, xx], mean9[yy, xx],
                      std9[yy, xx], mean25[yy, xx], std25[yy, xx], lum[yy, xx],
                      lab[yy, xx, 0], lab[yy, xx, 1], lab[yy, xx, 2], tex[yy, xx],
                      np.hypot(gx, gy)[yy, xx], alpha_c, sep, np.linalg.norm(I - Fp, axis=1),
                      np.linalg.norm(I - Bp, axis=1), np.full(len(yy), fp["soft_w"] or 0),
                      np.full(len(yy), fp["speed"] or 0)], 1).astype(np.float32)
        rows.append(X)
        ys.append((t - m8)[yy, xx])
        frames.append(np.full(len(yy), n))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", X=np.vstack(rows), y=np.concatenate(ys),
                        frame=np.concatenate(frames), names=np.array(NAMES))
    return sum(len(r) for r in rows)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(n for n in DB if not n.startswith("kr_"))
    for name in names:
        if (OUT / f"{name}.npz").exists():
            continue
        print(name, window(name), flush=True)
