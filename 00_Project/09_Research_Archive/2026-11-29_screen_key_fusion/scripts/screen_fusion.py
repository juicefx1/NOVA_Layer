"""Screen shots: AI matte (BiRefNet HR-2K, screen preset) fused with a colour-difference key.

No ground truth exists for these clips (and a keyed truth would be circular), so the outputs
are judged by reference-free flicker (Farneback, independent) and by looking at frames.

Key: clean screen B estimated per frame by normalized convolution of pixels outside the
dilated SAM mask; K = 1 - clip((G - max(R,B)) / (G_B - max(R_B,B_B))).
Variants inside the edge band (AI 0.02<a<0.98 dilated 3 px, within 24 px of the SAM mask edge):
  key     band alpha = K
  min     band alpha = min(A, K)
  soft    band alpha = 0.5 (A + K)
  gkey / gsoft  as key / soft with K passed through a guided filter on luma (r 4) to remove
          the 4:2:0 chroma blocks of the compressed source
  gai / gaisoft  CONTROL: the same guided filter applied to the AI matte (no key), to tell
          a key benefit from plain smoothing
  pocket  only interior screen pockets opened: K<0.15 & A>0.5 components >= 40 px that do
          not touch the AI matte edge, alpha = min(A, K) there (follow-up of 2026-11-26).
Usage: screen_fusion.py CLIP_DIR FIRST LAST OUT_ROOT [FRAMES_SUB ALPHA_SUB]  (green or blue screen, detected)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

clip, first, last, out_root = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
FRAMES, ALPHA = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else ("frames", "onnx_hr2k")
SCREEN = [1]  # channel index of the screen colour, set from the first frame
VARIANTS = ("ai", "key", "min", "soft", "pocket", "gkey", "gsoft", "gai", "gaisoft")
for v in VARIANTS:
    (out_root / v).mkdir(parents=True, exist_ok=True)

def guided(guide, src, r=4, eps=1e-3):
    """He et al. guided filter (grey guide): keeps luma edges, removes chroma blocks."""
    k = (2 * r + 1, 2 * r + 1)
    m = lambda x: cv2.boxFilter(x, -1, k)
    mi, mp = m(guide), m(src)
    a = (m(guide * src) - mi * mp) / (m(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return np.clip(m(a) * guide + m(b), 0, 1)

def diff(img):
    c = SCREEN[0]
    o = [i for i in range(3) if i != c]
    return img[..., c] - np.maximum(img[..., o[0]], img[..., o[1]])

stats = {v: [] for v in VARIANTS}
for f in range(first, last + 1):
    I = np.asarray(Image.open(clip / FRAMES / f"frame_{f:04d}.png").convert("RGB")).astype(np.float32) / 255
    A = np.asarray(Image.open(clip / ALPHA / f"frame_{f:06d}.png").convert("L")).astype(np.float32) / 255
    M = (np.asarray(Image.open(clip / "masks" / f"mask_{f:04d}.png").convert("L")) > 127).astype(np.uint8)
    # clean screen estimate
    outside = (cv2.dilate(M, np.ones((61, 61), np.uint8)) == 0).astype(np.float32)
    outside *= (A < 0.01)
    sig = 25
    num = cv2.GaussianBlur(I * outside[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(outside, (0, 0), sig)[..., None]
    for s in (60, 150):  # fill large holes with wider kernels
        hole = den[..., 0] < 1e-3
        if not hole.any():
            break
        n2 = cv2.GaussianBlur(I * outside[..., None], (0, 0), s)
        d2 = cv2.GaussianBlur(outside, (0, 0), s)[..., None]
        num[hole] = n2[hole]; den[hole] = d2[hole]
    B = num / np.maximum(den, 1e-6)
    if f == first:
        SCREEN[0] = 2 if np.median(B[..., 2]) > np.median(B[..., 1]) else 1
    dB = np.maximum(diff(B), 0.05)
    K = 1 - np.clip(diff(I) / dB, 0, 1)
    # edge band
    edge = cv2.morphologyEx(M, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    near = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5) <= 24
    semi = cv2.dilate(((A > 0.02) & (A < 0.98)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    band = near & semi
    outs = {"ai": A, "key": np.where(band, K, A), "min": np.where(band, np.minimum(A, K), A),
            "soft": np.where(band, 0.5 * (A + K), A)}
    Kg = guided(I.mean(axis=2), K)
    outs["gkey"] = np.where(band, Kg, A)
    outs["gsoft"] = np.where(band, 0.5 * (A + Kg), A)
    Ag = guided(I.mean(axis=2), A)  # control: same smoothing, no key
    outs["gai"] = np.where(band, Ag, A)
    outs["gaisoft"] = np.where(band, 0.5 * (A + Ag), A)
    # interior pockets
    cand = ((K < 0.15) & (A > 0.5)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ai_edge = cv2.dilate(((A > 0.02) & (A < 0.5)).astype(np.uint8), np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    pocket = np.zeros_like(cand, bool)
    for i in range(1, n):
        comp = lab == i
        if st[i, cv2.CC_STAT_AREA] >= 40 and not (ai_edge[comp] > 0).any():
            pocket |= comp
    pk = cv2.dilate(pocket.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outs["pocket"] = np.where(pk, np.minimum(A, K), A)
    for v, a in outs.items():
        Image.fromarray((np.clip(a, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(out_root / v / f"frame_{f:06d}.png")
        stats[v].append(float(np.abs(a - A)[band].mean()) if band.any() else 0.0)
    stats["pocket"][-1] = float(pocket.sum())
    if f == first:
        np.save(out_root / f"screen_{f}.npy", B.astype(np.float16)); np.save(out_root / f"key_{f}.npy", K.astype(np.float16))
for v in VARIANTS[1:4]:
    print(f"{clip.name} {v}: mean |change| in band {np.mean(stats[v]):.4f}")
print(f"{clip.name} pocket px/frame: mean {np.mean(stats['pocket']):.0f}, frames with pockets {sum(1 for x in stats['pocket'] if x>0)}/{len(stats['pocket'])}")
