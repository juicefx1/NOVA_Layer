"""Truth-free blur-width feature along the tracked mask boundary: edge_width = contrast / gradient, where
contrast = mean |luma(inside 2-10 px) - luma(outside 2-10 px)| sampled per boundary pixel via blurred rings, and
gradient = mean |grad luma| on the boundary (frames are LogC png, luma 0-1). Also the 8 px matte's soft
width (soft_w: pixels with 0.05<a<0.95 per boundary px) and the ratio edge_width / soft_w.
Usage: edge_width_feature.py BENCH [BENCH ...]"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4] / "06_Test/benchmarks"
for name in sys.argv[1:]:
    B = ROOT / name
    masks = sorted((B / "det_masks").glob("frame_*.png"))
    ew, sw, gr, ct = [], [], [], []
    for mp in masks[::4]:
        n = int(mp.stem[-4:])
        m = np.asarray(Image.open(mp).convert("L")) > 127
        rgb = np.asarray(Image.open(B / "frames" / f"frame_{n:04d}.png").convert("RGB")).astype(np.float32) / 255
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        a = np.asarray(Image.open(B / "det_m8" / f"frame_{n:06d}.png").convert("L")).astype(np.float32) / 255
        mu = m.astype(np.uint8); k3 = np.ones((3, 3), np.uint8)
        edge = (cv2.dilate(mu, k3) > 0) & ~(cv2.erode(mu, k3) > 0)
        if edge.sum() < 50:
            continue
        g = np.sqrt(cv2.Sobel(lum, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lum, cv2.CV_32F, 0, 1) ** 2) / 8.0  # per px
        inner = (cv2.erode(mu, np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(mu, np.ones((21, 21), np.uint8)) > 0)
        outer = (cv2.dilate(mu, np.ones((21, 21), np.uint8)) > 0) & ~(cv2.dilate(mu, np.ones((5, 5), np.uint8)) > 0)
        # local ring means via box blur of masked sums
        def ring_mean(sel):
            s = cv2.blur((lum * sel).astype(np.float32), (41, 41)); c = cv2.blur(sel.astype(np.float32), (41, 41))
            return s / np.maximum(c, 1e-3)
        contrast = np.abs(ring_mean(inner) - ring_mean(outer))[edge]
        grad = g[edge]
        width = contrast / np.maximum(grad, 1e-4)
        ew.append(float(np.median(width))); gr.append(float(grad.mean())); ct.append(float(contrast.mean()))
        sw.append(float(((a > 0.05) & (a < 0.95)).sum() / edge.sum()))
    e, s = np.mean(ew), np.mean(sw)
    print(f"{name:26s} edge_width {e:6.2f} px  soft_w {s:5.2f}  ratio {e / max(s, 0.1):5.2f}  grad {np.mean(gr):.4f} contrast {np.mean(ct):.3f}")
