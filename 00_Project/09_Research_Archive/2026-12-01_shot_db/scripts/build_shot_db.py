"""Shot DB v0: truth-free shot fingerprints + measured outcomes for every benchmark window.

Windows: every 06_Test/benchmarks folder with a truth (keyer), the real SAM 2.1 Small track
(sam2s_shape_masks) and its 8 px and 48 px BiRefNet mattes (model_s8, model_s48).
Fingerprint (no truth used; per frame, then the window mean):
  area        subject area / frame area
  complexity  perimeter / sqrt(area)
  shape_chg   1 - IoU of consecutive masks after centring (the rule v3-v6 signal)
  speed       centroid motion per frame / sqrt(area)
  soft_w      pixels with 0.05 < matte8 < 0.95, per perimeter px (soft edge width, hair/blur)
  bg_busy     mean gradient magnitude 10-60 px outside the mask
  contrast    Lab distance between the 0-10 px rings inside and outside the mask edge
  noise       std of the high-pass (3x3) picture in the background ring
  disagree    mean |matte48 - matte8| within 48 px of the mask edge
  ext48       matte48 alpha mass beyond mask + 8 px, per perimeter px
  blur_soft   plate edge width (luma contrast / gradient at the mask boundary, px) / soft_w: > 5 means the
              8 px matte came out hard on a blurred edge (added 2026-12-04, tam entry section 6)
Outcomes (truth; rows 45:1030, valid): edge MAE (+/-24 px of truth > 0.5) and soft MAE (truth
0.02..0.98, dilated 4 px) for the 8 and 48 px mattes.
Writes shot_db_v0.json next to this folder (one record per window; incremental).
Usage: build_shot_db.py [--rebuild] [WINDOW ...]   (--rebuild recomputes windows already in the DB)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
B = ROOT / "06_Test/benchmarks"
OUT = Path(__file__).resolve().parents[1] / "shot_db_v0.json"


def shot_of(name):
    for key, shot in (("224_0900", "TAM_102_224_0900"), ("231_2100", "TAM_102_231_2100"), ("231_1900", "TAM_102_231_1900"), ("101_012", "LIE_101_012"), ("long_hair", "LIE_101_012"),
                      ("107_012_0010", "LIE_107_012_0010_ai"), ("107_012", "LIE_107_012"), ("051_0410", "BIB_101_051_0410"),
                      ("051_0480", "BIB_101_051_0480"),
                      ("107_030", "BIB_107_030_0030"), ("107_012_0010", "LIE_107_012_0010_ai"), ("108_025", "BIB_108_025_0140"), ("101_004", "LIE_101_004"),
                      ("101_056", "LIE_101_056"), ("102_008", "LIE_102_008"),
                      ("102_013", "LIE_102_013"), ("102_014", "LIE_102_014"),
                      ("116_028", "LIE_116_028"), ("short_hair", "short_hair")):
        if key in name:
            return shot
    return name


def truth_type(name):
    """How the truth was made: edges are drawn differently, so learning must not mix types."""
    if name.startswith("kp_"):
        return "artist_comp_matte"
    if name.startswith("ka_"):
        return "ai_video_key"  # keyed AI-generated green screen video: not a camera plate
    if name.startswith("kbb_") or name.startswith("kbl_"):
        return "linear_key"
    if name.startswith("kr_"):
        return "vendor_roto"
    if name.startswith("kg_"):
        return "artist_cutout"
    return "movie_key"


def num(p):
    return int("".join(c for c in p.stem if c.isdigit()))


def idx(folder):
    return {num(p): p for p in folder.glob("*.png")} if folder.exists() else {}


def gray(p):
    a = np.asarray(Image.open(p))
    return (a[..., 0] if a.ndim == 3 else a).astype(np.float32) / 255


def ring(mask, a, b):
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)  # noqa: E731
    m = mask.astype(np.uint8)
    outer = cv2.dilate(m, k(b)) > 0 if b > 0 else mask
    inner = cv2.dilate(m, k(a)) > 0 if a > 0 else mask
    return outer & ~inner


def window(name):
    G = B / name
    # windows tracked by the single-person runner keep their person-detection track in det_*
    dirs = (("keyer", "model_s8", "model_s48", "sam2s_shape_masks") if (G / "model_s8").is_dir()
            else ("keyer", "det_m8", "det_m48", "det_masks"))
    T, M8, M48, S = (idx(G / d) for d in dirs)
    V, F = idx(G / "valid"), idx(G / "frames")
    frames = sorted(set(T) & set(M8) & set(M48) & set(S) & set(F))
    feats = {k: [] for k in ("area", "complexity", "shape_chg", "speed", "soft_w", "bg_busy",
                             "contrast", "noise", "disagree", "ext48", "blur_soft")}
    out = {k: [] for k in ("edge8", "edge48", "soft8", "soft48")}
    prev = None
    for n in frames:
        mask = gray(S[n]) > 0.5
        rgb = np.asarray(Image.open(F[n]).convert("RGB"))
        m8, m48, t = gray(M8[n]), gray(M48[n]), gray(T[n])
        h, w = mask.shape
        area = mask.sum()
        if area < 100:
            continue
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = sum(cv2.arcLength(c, True) for c in cs)
        feats["area"].append(area / (h * w))
        feats["complexity"].append(perim / np.sqrt(area))
        ys, xs = np.nonzero(mask)
        c = np.array([xs.mean(), ys.mean()])
        if prev is not None:
            pm, pc = prev
            shift = np.round(c - pc).astype(int)
            moved = np.roll(np.roll(pm, shift[1], 0), shift[0], 1)
            feats["shape_chg"].append(1 - (moved & mask).sum() / max((moved | mask).sum(), 1))
            feats["speed"].append(float(np.linalg.norm(c - pc) / np.sqrt(area)))
        prev = (mask, c)
        feats["soft_w"].append(((m8 > 0.05) & (m8 < 0.95)).sum() / max(perim, 1))
        lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1)
        bg = ring(mask, 10, 60)
        feats["bg_busy"].append(float(np.hypot(gx, gy)[bg].mean()))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        inside = mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
        outside = ring(mask, 0, 10)
        feats["contrast"].append(float(np.linalg.norm(lab[inside].mean(0) - lab[outside].mean(0))))
        hp = lum - cv2.blur(lum, (3, 3))
        feats["noise"].append(float(hp[bg].std()))
        near = ring(mask, 0, 48) | (mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((97, 97), np.uint8)) > 0))
        feats["disagree"].append(float(np.abs(m48 - m8)[near].mean()))
        feats["ext48"].append(float(m48[ring(mask, 8, 200)].sum() / max(perim, 1)))
        # blur width along the boundary: local |inner ring mean - outer ring mean| over |grad| (luma 0-1)
        mu = mask.astype(np.uint8)
        edge = (cv2.dilate(mu, np.ones((3, 3), np.uint8)) > 0) & ~(cv2.erode(mu, np.ones((3, 3), np.uint8)) > 0)
        lum1 = lum / 255.0
        g1 = np.hypot(cv2.Sobel(lum1, cv2.CV_32F, 1, 0), cv2.Sobel(lum1, cv2.CV_32F, 0, 1)) / 8.0
        inner_r = (cv2.erode(mu, np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(mu, np.ones((21, 21), np.uint8)) > 0)
        outer_r = ring(mask, 2, 10)
        rm = lambda sel: cv2.blur((lum1 * sel).astype(np.float32), (41, 41)) / np.maximum(cv2.blur(sel.astype(np.float32), (41, 41)), 1e-3)  # noqa: E731
        width = np.abs(rm(inner_r) - rm(outer_r))[edge] / np.maximum(g1[edge], 1e-4)
        soft_px = ((m8 > 0.05) & (m8 < 0.95)).sum() / max(float(edge.sum()), 1)
        feats["blur_soft"].append(float(np.median(width)) / max(soft_px, 0.1) if edge.any() else np.nan)
        v = gray(V[n]) > 0.5 if n in V else np.ones_like(mask)
        v[:45] = False
        v[1030:] = False
        tm = t > 0.5
        k49 = np.ones((49, 49), np.uint8)
        band = (cv2.dilate(tm.astype(np.uint8), k49) > 0) & ~(cv2.erode(tm.astype(np.uint8), k49) > 0) & v
        soft = (cv2.dilate(((t > 0.02) & (t < 0.98)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & v
        for tag, a in (("8", m8), ("48", m48)):
            e = np.abs(a - t)
            out["edge" + tag].append(float(e[band].mean()))
            out["soft" + tag].append(float(e[soft].mean()) if soft.any() else np.nan)
    return {"window": name, "shot": shot_of(name), "truth_type": truth_type(name),
            "frames": len(frames),
            "fingerprint": {k: round(float(np.nanmean(v)), 5) if v else None for k, v in feats.items()},
            "outcome": {k: round(float(np.nanmean(v)), 5) for k, v in out.items()},
            "methods": {"8": f"birefnet_hr2k_comfyui radius 8 on SAM 2.1 Small track ({dirs[3]})",
                        "48": "same, radius 48"}}


if __name__ == "__main__":
    db = json.loads(OUT.read_text()) if OUT.exists() else {"version": "shot_db_v0", "records": {}}
    rebuild = "--rebuild" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--rebuild"]
    names = args or sorted(
        p.name for p in B.iterdir()
        if all((p / d).is_dir() for d in ("keyer", "model_s8", "model_s48", "sam2s_shape_masks", "frames")))
    for name in names:
        if name in db["records"] and not rebuild:
            continue
        db["records"][name] = window(name)
        OUT.write_text(json.dumps(db, indent=1))
        print(name, db["records"][name]["outcome"], flush=True)
