"""Per-pixel feature stack for learning fine hair (step 1: features).

For each run (clip, mask source, 8 px pass, 48 px pass) and frame, in the edge zone of the run's
own mask (8 px inside to 48 px outside) compute:
  passes   a8, a48, a48-a8, blurred a8/a48 (sigma 3), local max of a48 (7x7)
  geometry signed distance to the mask (outside +)
  colour   Lab L, a, b
  texture  local std of L (5x5), high-pass L, Hessian eigenvalues at sigma 1 and 2 (thin bright /
           dark lines), structure-tensor coherence (sigma 3; oriented strands), gradient magnitude
  context  local background B (pixels both passes call clear) and foreground F (both opaque) by
           normalized convolution (sigma 12); |I-B|, |I-F|, |F-B| in Lab, projected colour alpha
Saves float16 rows for the zone plus the truth, and the zone index, to OUT/<run>_<frame>.npz.
Usage: fh_features.py RUN_ID OUT_DIR
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha  # noqa: E402
from PIL import Image  # noqa: E402

B = Path.home() / "mnt/NOVA_Layer/06_Test/benchmarks"
RUNS = {
    "long": ("long_hair", 181, 192, "masks_model", "model_d8", "model_f48"),
    "wind_m": ("kb_101_012_windhair", 120, 131, "masks_model", "model_d8", "model_f48"),
    "short": ("short_hair", 101, 112, "masks_model", "model_d8", "model_f48"),
    "man": ("kb_102_013_man", 60, 71, "masks_model", "model_d8", "model_f48"),
    "flyaway": ("kb_101_056_flyaway", 20, 31, "masks_model", "model_d8", "model_f48"),
    "wind_s2t": ("kb_101_012_windhair", 121, 143, "sam2t_masks", "s2t_d8", "s2t_f48"),
    "wind_s2s": ("kb_101_012_windhair", 121, 143, "sam2s_masks", "s2s_d8", "s2s_f48"),
    # added 2026-11-30 with tracker-like masks v2 (model_masks_v2.py)
    "back": ("kb_107_012_field", 12, 23, "masks_model", "model_d8", "model_f48"),
    "messy": ("kb_102_008_messy", 8, 19, "masks_model", "model_d8", "model_f48"),
    "longback": ("kb_116_028_longback", 10, 21, "masks_model", "model_d8", "model_f48"),
    "green": ("kb_102_014_green", 10, 21, "masks_model", "model_d8", "model_f48"),
}
NAMES = ["a8", "a48", "d48_8", "a8_blur", "a48_blur", "a48_max7", "sdist", "L", "A", "Bc", "L_std",
         "L_hp", "h1_max", "h1_min", "h2_max", "h2_min", "coher", "grad", "dIB", "dIF", "dFB", "col_a"]


def hessian(g, s):
    gs = cv2.GaussianBlur(g, (0, 0), s)
    xx = cv2.Sobel(gs, cv2.CV_32F, 2, 0) * s * s
    yy = cv2.Sobel(gs, cv2.CV_32F, 0, 2) * s * s
    xy = cv2.Sobel(gs, cv2.CV_32F, 1, 1) * s * s
    tr, det = xx + yy, xx * yy - xy * xy
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    return tr / 2 + disc, tr / 2 - disc


def nconv(img, w, s):
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), s)
    den = cv2.GaussianBlur(w, (0, 0), s)[..., None]
    return num / np.maximum(den, 1e-4), den[..., 0]


def frame_features(rgb, a8, a48, mm):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] / 100.0
    labn = np.dstack([L, lab[..., 1] / 100.0, lab[..., 2] / 100.0])
    din = cv2.distanceTransform(mm, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - mm, cv2.DIST_L2, 5)
    sd = np.where(mm > 0, -din, dout)
    zone = (sd >= -8) & (sd <= 48)
    mu = cv2.blur(L, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mu * mu, 0))
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    h1a, h1b = hessian(L, 1.0)
    h2a, h2b = hessian(L, 2.0)
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), 3) for v in (gx * gx, gy * gy, gx * gy))
    coher = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    grad = np.sqrt(gx * gx + gy * gy)
    clear = ((a8 < 0.02) & (a48 < 0.02)).astype(np.float32)
    solid = ((a8 > 0.98) & (a48 > 0.98)).astype(np.float32)
    Bh, _ = nconv(labn, clear, 12)
    Fh, _ = nconv(labn, solid, 12)
    dIB = np.linalg.norm(labn - Bh, axis=2)
    dIF = np.linalg.norm(labn - Fh, axis=2)
    FB = Fh - Bh
    dFB = np.linalg.norm(FB, axis=2)
    cola = np.clip(((labn - Bh) * FB).sum(2) / np.maximum(dFB ** 2, 1e-3), -0.5, 1.5)
    feats = [a8, a48, a48 - a8, cv2.GaussianBlur(a8, (0, 0), 3), cv2.GaussianBlur(a48, (0, 0), 3),
             cv2.dilate(a48, np.ones((7, 7), np.uint8)), sd / 48.0, labn[..., 0], labn[..., 1],
             labn[..., 2], std, hp, h1a, h1b, h2a, h2b, coher, grad, dIB, dIF, dFB, cola]
    return zone, np.stack([f[zone] for f in feats], axis=1).astype(np.float16)


def main():
    run, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    clip, a, b, mdir, d8, d48 = RUNS[run]
    T, M, F = index(B / clip / "keyer"), index(B / clip / mdir), index(B / clip / "frames")
    A8, A48 = index(B / clip / d8), index(B / clip / d48)
    for k in range(a, b + 1):
        dst = out / f"{run}_{k}.npz"
        if dst.exists():
            continue
        rgb = np.asarray(Image.open(F[k]).convert("RGB"))
        a8, a48 = load_alpha(A8[k]), load_alpha(A48[k])
        mm = (load_alpha(M[k]) > 0.5).astype(np.uint8)
        zone, X = frame_features(rgb, a8, a48, mm)
        t = load_alpha(T[k])[zone].astype(np.float16)
        np.savez(dst, X=X, t=t, idx=np.flatnonzero(zone).astype(np.int32), shape=np.array(zone.shape))
        print(run, k, X.shape, flush=True)


if __name__ == "__main__":
    main()
