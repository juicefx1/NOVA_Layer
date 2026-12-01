"""Mask sequence -> animated cubic Bezier shape (one outer outline, fixed point count) + scores.

Points: on the first usable frame, Douglas-Peucker (eps) picks N vertices (clamped); their arc-length
fractions are kept for every frame, so point i stays on the same part of the outline. Each frame's
outline is resampled densely and cyclically aligned to the previous frame (start point and direction)
before the fractions are applied. Tangents: Catmull-Rom (P[i+1] - P[i-1]) / 6. Optional temporal
smoothing of point paths (Gaussian sigma in frames). Scores per frame: IoU of the filled Bezier with
the source mask and with the truth (where given), and point "boil" (frame-to-frame point motion minus
the outline's mean motion).
Usage: mask_to_bezier.py MASK_DIR [TRUTH_DIR] [--eps 2.0] [--sigma 1.0] [--out shapes.json]"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def index(folder):
    out = {}
    for p in Path(folder).glob("*.png"):
        nums = re.findall(r"\d+", p.stem)
        if nums:
            out[int(nums[-1])] = p
    return out


PAD = 24


def outline(mask, smooth=2.0):
    """Outer outline of the mask. Parts that touch the same frame edge are joined outside the frame
    (a band PAD px wide between the first and last contact), so a person cut by the frame edge into
    pieces stays one shape whose extra points lie off-screen."""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), smooth) > 0.5 if smooth else mask
    h, w = m.shape
    p = np.zeros((h + 2 * PAD, w + 2 * PAD), np.uint8)
    p[PAD:PAD + h, PAD:PAD + w] = m
    for edge, band in ((m[0], p[:PAD + 1, PAD:PAD + w]), (m[-1], p[PAD + h - 1:, PAD:PAD + w]),
                       (m[:, 0], p[PAD:PAD + h, :PAD + 1].T), (m[:, -1], p[PAD:PAD + h, PAD + w - 1:].T)):
        hit = np.nonzero(edge)[0]
        if len(hit):
            band[:, hit[0]:hit[-1] + 1] = 1
    cs, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float64) - PAD
    if cv2.contourArea(c.astype(np.float32)) < 0:  # make counter-clockwise in image coords
        c = c[::-1]
    return c


def resample(c, n):
    seg = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    cc = np.vstack([c, c[:1]])
    return np.stack([np.interp(t, s, cc[:, 0]), np.interp(t, s, cc[:, 1])], 1)


def align(dense, prev_dense):
    """Cyclic shift of dense so it best matches prev_dense (same length)."""
    n = len(dense)
    step = max(1, n // 256)
    best, best_d = 0, None
    for k in range(0, n, step):
        d = np.mean(np.sum((np.roll(dense, -k, 0)[::8] - prev_dense[::8]) ** 2, 1))
        if best_d is None or d < best_d:
            best, best_d = k, d
    for k in range(best - step, best + step + 1):
        d = np.mean(np.sum((np.roll(dense, -k, 0)[::8] - prev_dense[::8]) ** 2, 1))
        if d < best_d:
            best, best_d = k, d
    return np.roll(dense, -best, 0)


def tangents(p):
    t = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / 6.0
    return -t, t  # left (in), right (out) offsets


def raster(p, lt, rt, shape, samples=12):
    pts = []
    n = len(p)
    u = np.linspace(0, 1, samples, endpoint=False)[:, None]
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        c1, c2 = a + rt[i], b + lt[(i + 1) % n]
        pts.append((1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * b)
    poly = np.round(np.vstack(pts)).astype(np.int32)
    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [poly], 1)
    return out.astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("masks")
    ap.add_argument("truth", nargs="?")
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--min-points", type=int, default=24)
    ap.add_argument("--max-points", type=int, default=160)
    ap.add_argument("--out")
    ap.add_argument("--rows", default="0:1030")
    a = ap.parse_args()
    masks = index(a.masks)
    truth = index(a.truth) if a.truth else {}
    r0, r1 = (int(x) for x in a.rows.split(":"))
    frames = sorted(masks)
    dense_n = 4096
    first, fractions, prev = None, None, None
    paths = {}
    for n in frames:
        m = load(masks[n])
        c = outline(m)
        if c is None or len(c) < 20:
            continue
        dense = resample(c, dense_n)
        if prev is None:
            approx = cv2.approxPolyDP(dense.astype(np.float32).reshape(-1, 1, 2), a.eps, True)[:, 0, :]
            k = int(np.clip(len(approx), a.min_points, a.max_points))
            if len(approx) == k:  # fractions of the DP vertices along the dense outline
                idx = sorted(int(np.argmin(np.sum((dense - v) ** 2, 1))) for v in approx)
            else:
                idx = list(np.linspace(0, dense_n, k, endpoint=False).astype(int))
            fractions = np.array(idx)
            first = n
        else:
            dense = align(dense, prev)
        prev = dense
        paths[n] = dense[fractions]
    keys = sorted(paths)
    P = np.stack([paths[n] for n in keys])  # frames x points x 2
    if a.sigma > 0 and len(keys) > 2:
        from scipy.ndimage import gaussian_filter1d
        P = gaussian_filter1d(P, a.sigma, axis=0, mode="nearest")
    shape = load(masks[keys[0]]).shape
    rows = np.zeros(shape, bool)
    rows[r0:r1] = True
    s_mask, s_truth, boil = [], [], []
    for i, n in enumerate(keys):
        lt, rt = tangents(P[i])
        filled = raster(P[i], lt, rt, shape)
        s_mask.append(iou(filled & rows, load(masks[n]) & rows))
        if n in truth:
            s_truth.append((n, iou(filled & rows, load(truth[n]) & rows),
                            iou(load(masks[n]) & rows, load(truth[n]) & rows)))
        if i:
            d = P[i] - P[i - 1]
            boil.append(float(np.mean(np.linalg.norm(d - d.mean(0), axis=1))))
    res = {"points": int(P.shape[1]), "frames": len(keys), "first": first, "eps": a.eps, "sigma": a.sigma,
           "iou_vs_mask_mean": round(float(np.mean(s_mask)), 4), "iou_vs_mask_min": round(float(np.min(s_mask)), 4),
           "boil_px_mean": round(float(np.mean(boil)), 3) if boil else 0.0}
    if s_truth:
        res["iou_vs_truth_bezier"] = round(float(np.mean([x[1] for x in s_truth])), 4)
        res["iou_vs_truth_mask"] = round(float(np.mean([x[2] for x in s_truth])), 4)
    print(json.dumps(res))
    if a.out:
        H = shape[0]
        out = {"format": "nova_roto_shapes_v1", "width": shape[1], "height": shape[0],
               "coordinates": "nuke (origin bottom-left, pixels)", "source": str(a.masks),
               "shapes": [{"name": "nova_outline", "points": int(P.shape[1]), "keys": {}}]}
        for i, n in enumerate(keys):
            lt, rt = tangents(P[i])
            out["shapes"][0]["keys"][str(n)] = [
                [round(float(x), 2), round(float(H - y), 2), round(float(l[0]), 2), round(float(-l[1]), 2),
                 round(float(r[0]), 2), round(float(-r[1]), 2)] for (x, y), l, r in zip(P[i], lt, rt)]
        Path(a.out).write_text(json.dumps(out))
        res["scores"] = s_mask


if __name__ == "__main__":
    main()
