"""Hair: Bezier core + edge matte/key in a band vs matte alone (existing renders only).

Windows with a real SAM 2.1 Small track (sam2s_shape_masks), its 8 px BiRefNet matte (model_s8) and
a truth (keyed truth for kb/kbb, the artist's comp matte for kp). Per window, per frame:
  matte      NOVA matte (model_s8)
  bez_mask   Bezier of the SAM mask (hard), roto_shapes defaults
  bez_matte  Bezier of matte > 0.5 (hard)
  core       Bezier of the solid matte (matte > 0.95): the artist's core roto
  core+m{W}  max(core, matte inside the band = core dilated W px)
  core+fill  max(core, matte) (core only fills holes)
  m*band{W}  matte inside the band only (cuts stray alpha far from the subject)
  core+key{W} max(core, colour-difference key inside the band) -- kp only, keyed on the original
             blue-screen plate; the kp truth is the artist's comp matte, independent of this key
Scores (rows 45:1030, valid): edge MAE (+/-24 px of truth > 0.5), soft MAE (truth 0.02..0.98,
dilated 4 px: hair, motion blur), full MAE, missed and extra px.
Usage: core_plus_edge.py [WINDOW ...]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "02_Source/src"))
from nova_layer.roto_shapes import rasterize, track_outline  # noqa: E402

B = ROOT / "06_Test/benchmarks"
DEFAULT = ["kbb_051_0410", "kbb_051_0410b", "kbb_051_0480", "kbb_051_0480b", "kp_107_012_a",
           "kp_107_012_b", "kp_107_012_c"] + [f"kb_101_012_w{w}" for w in
                                              ("000", "042", "078", "096", "162", "216", "240")]
WINDOWS = sys.argv[1:] or DEFAULT
BANDS = (16, 32, 48)


def num(p):
    return int("".join(c for c in p.stem if c.isdigit()))


def load(p, scale=255.0):
    a = np.asarray(Image.open(p))
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.float32) / scale


def dil(m, r):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def bezier(masks):
    tr = track_outline(masks, sigma=0)
    return {n: rasterize(tr.keys[n], next(iter(masks.values())).shape) for n in tr.keys}


def key_blue(plate, core):
    """Difference key against the screen colour sampled far from the subject (screen colour may be
    cyan-blue: no channel-difference assumption): 0 at the screen, 1 at the subject's distance."""
    rgb = plate.astype(np.float32) / 255
    far = ~dil(core, 80)
    screen = np.median(rgb[far], axis=0) if far.any() else rgb.reshape(-1, 3).mean(0)
    dist = np.linalg.norm(rgb - screen, axis=2)
    inner = ~dil(~core, 12) & core
    ref = np.median(dist[inner]) if inner.any() else dist.max()
    lo = np.percentile(dist[far], 95) if far.any() else 0.02  # clip black at the screen's grain
    hi = max(ref * 0.6, lo + 1e-3)
    return np.clip((dist - lo) / (hi - lo), 0, 1)


OUT = ROOT / "Claude outputs/core_plus_edge.json"
report = json.loads(OUT.read_text()) if OUT.exists() else {}
for w in WINDOWS:
    G = B / w
    T = {num(p): p for p in (G / "keyer").glob("*.png")}
    M = {num(p): p for p in (G / "model_s8").glob("*.png")}
    S = {num(p): p for p in (G / "sam2s_shape_masks").glob("*.png")}
    V = {num(p): p for p in (G / "valid").glob("*.png")}
    P = {num(p): p for p in (G / "plate").glob("*.png")} if (G / "plate").exists() else {}
    frames = sorted(set(T) & set(M) & set(S))
    matte = {n: load(M[n]) for n in frames}
    sets = {"bez_mask": bezier({n: load(S[n]) > 0.5 for n in frames}),
            "bez_matte": bezier({n: matte[n] > 0.5 for n in frames}),
            "core": bezier({n: matte[n] > 0.95 for n in frames})}
    for e in (4, 8, 16):  # an artist's core roto sits inside the edge
        sets[f"core_e{e}"] = bezier({n: ~dil(~(matte[n] > 0.95), e) for n in frames})
    acc = {}
    for n in frames:
        t = load(T[n])
        v = (load(V[n]) > 0.5) if n in V else np.ones_like(t, bool)
        v[:45] = False
        v[1030:] = False
        tm = t > 0.5
        k = np.ones((49, 49), np.uint8)
        band_t = (cv2.dilate(tm.astype(np.uint8), k) > 0) & ~(cv2.erode(tm.astype(np.uint8), k) > 0) & v
        soft = dil((t > 0.02) & (t < 0.98), 4) & v
        m = matte[n]
        core = sets["core"][n].astype(np.float32)
        out = {"matte": m, "bez_mask": sets["bez_mask"][n].astype(np.float32),
               "bez_matte": sets["bez_matte"][n].astype(np.float32), "core": core,
               "core+fill": np.maximum(core, m)}
        # holes: background enclosed by the outline (gap between arm and body) -> subtract them
        outer = sets["core"][n]
        cnt, lab, st, _ = cv2.connectedComponentsWithStats(((m < 0.5) & outer).astype(np.uint8))
        holes = np.zeros_like(outer)
        for i in range(1, cnt):
            if st[i, 4] >= 300:
                holes |= lab == i
        ch = (outer & ~holes).astype(np.float32)
        out["core_h"] = ch
        out["holes_px"] = holes.astype(np.float32)
        out["core_h+fill"] = np.maximum(ch, m)
        out["matte_holes_px"] = m * 0 + holes.astype(np.float32) * 0  # placeholder (not scored)
        for e in (4, 8, 16):
            ce = sets[f"core_e{e}"][n].astype(np.float32)
            out[f"core_e{e}+fill"] = np.maximum(ce, m)
            out[f"core_e{e}"] = ce
        kk = None
        if w.startswith("kp_") and n in P:
            kk = key_blue(np.asarray(Image.open(P[n]).convert("RGB")), ch > 0.5)
            out["key"] = kk
        for W in BANDS:
            band = (dil(ch > 0.5, W) & ~(holes & ~dil(~holes, 2))).astype(np.float32)
            out[f"core_h+m{W}"] = np.maximum(ch, m * band)
            out[f"m*band{W}"] = m * band
            if kk is not None:
                out[f"core_h+key{W}"] = np.maximum(ch, kk * band)
        out.pop("matte_holes_px")
        hp = out.pop("holes_px")
        acc.setdefault("_holes", {"px": []})["px"].append(float(hp.sum()))
        for name, a in out.items():
            e = np.abs(a - t)
            r = acc.setdefault(name, {"edge": [], "soft": [], "full": [], "missed": [], "extra": []})
            if name == "_holes":
                continue
            r["edge"].append(float(e[band_t].mean()))
            r["soft"].append(float(e[soft].mean()) if soft.any() else np.nan)
            r["full"].append(float(e[v].mean()))
            r["missed"].append(float((tm & (a < 0.5) & v).sum()))
            r["extra"].append(float((~tm & (a > 0.5) & v).sum()))
    report[w] = {k: {m: round(float(np.nanmean(x)), 4) for m, x in r.items()} for k, r in acc.items()}
    print(w, len(frames), {k: (r["edge"], r["soft"], r["full"]) for k, r in report[w].items() if "edge" in r}, flush=True)
    OUT.write_text(json.dumps(report, indent=1))
