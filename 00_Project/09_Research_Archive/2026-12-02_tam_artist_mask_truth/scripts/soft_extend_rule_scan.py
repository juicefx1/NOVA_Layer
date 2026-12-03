"""For every benchmark window: truth-free ratio = plate edge width / matte soft width (edge_width_feature.py),
and the edge MAE of the 8 px matte before / after the soft extension a' = max(a, clip(2*blur(a, 10), 0, 1)),
plus the best (sigma, gain). Masks/alphas: det_masks+det_m8 or sam2s_shape_masks+model_s8.
Usage: soft_extend_rule_scan.py [WINDOW ...] (default: all with a truth)  -> prints one line per window"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4] / "06_Test/benchmarks"
K49 = np.ones((49, 49), np.uint8)
png = lambda p: np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255  # noqa: E731


def layout(B):
    for m, a in (("det_masks", "det_m8"), ("sam2s_shape_masks", "model_s8")):
        if (B / m).is_dir() and (B / a).is_dir():
            return m, a
    return None


def alpha_path(B, a, n):
    for name in (f"frame_{n:06d}.png", f"frame_{n:04d}.png"):
        if (B / a / name).exists():
            return B / a / name


def extend(a, s, g):
    return a if s == 0 else np.maximum(a, np.clip(cv2.GaussianBlur(a, (0, 0), s) * g, 0, 1))


names = sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if (p / "keyer").is_dir() and layout(p))
for name in names:
    B = ROOT / name
    lay = layout(B)
    if not lay:
        continue
    mdir, adir = lay
    truth = {int(p.stem[-6:]): p for p in (B / "keyer").glob("*.png")}
    vdir = {int(p.stem[-4:]): p for p in (B / "valid").glob("*.png")}
    ew, sw, rows = [], [], []
    for n in sorted(truth)[::3]:
        ap = alpha_path(B, adir, n)
        mp = alpha_path(B, mdir, n)
        if ap is None or mp is None:
            continue
        a = png(ap); t = png(truth[n]); tm = t > 0.5
        valid = (png(vdir[n]) > 0.5) if n in vdir else np.ones(t.shape, bool)
        valid[:45] = False; valid[1030:] = False
        band = (cv2.dilate(tm.astype(np.uint8), K49) > 0) & ~(cv2.erode(tm.astype(np.uint8), K49) > 0) & valid
        m = png(mp) > 0.5; mu = m.astype(np.uint8)
        edge = (cv2.dilate(mu, np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(mu, np.ones((3, 3), np.uint8)) > 0)
        if edge.sum() < 50 or not band.any():
            continue
        rgb = np.asarray(Image.open(B / "frames" / f"frame_{n:04d}.png").convert("RGB")).astype(np.float32) / 255
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        g = np.sqrt(cv2.Sobel(lum, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lum, cv2.CV_32F, 0, 1) ** 2) / 8.0
        inner = (cv2.erode(mu, np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(mu, np.ones((21, 21), np.uint8)) > 0)
        outer = (cv2.dilate(mu, np.ones((21, 21), np.uint8)) > 0) & ~(cv2.dilate(mu, np.ones((5, 5), np.uint8)) > 0)
        rm = lambda sel: cv2.blur((lum * sel).astype(np.float32), (41, 41)) / np.maximum(cv2.blur(sel.astype(np.float32), (41, 41)), 1e-3)  # noqa: E731
        width = np.abs(rm(inner) - rm(outer))[edge] / np.maximum(g[edge], 1e-4)
        ew.append(float(np.median(width))); sw.append(float(((a > 0.05) & (a < 0.95)).sum() / edge.sum()))
        rows.append((a, t, band))
    if not rows:
        continue
    e, s = float(np.mean(ew)), float(np.mean(sw)); ratio = e / max(s, 0.1)
    score = lambda sg: float(np.mean([np.abs(extend(a, *sg) - t)[band].mean() for a, t, band in rows]))  # noqa: E731
    base = score((0, 1)); fixed = score((10, 2.0))
    grid = {(si, gi): score((si, gi)) for si in (3, 6, 10, 16) for gi in (1.0, 1.5, 2.0, 3.0)}
    best = min(grid, key=grid.get)
    print(f"{name:26s} ratio {ratio:5.2f} (ew {e:5.2f} sw {s:4.2f})  base {base:.4f}  s10g2 {fixed:.4f} ({(fixed/base-1)*100:+5.1f}%)  best s{best[0]}g{best[1]} {grid[best]:.4f} ({(grid[best]/base-1)*100:+5.1f}%)", flush=True)
