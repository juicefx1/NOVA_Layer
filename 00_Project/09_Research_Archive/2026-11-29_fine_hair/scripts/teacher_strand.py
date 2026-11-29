"""Automatic strand-transparency teacher: colour alpha with a STRAND-LOCAL background.

A thin strand shows the background right beside it, so instead of a wide background average (which
failed over crowd plates, core_fringe study) the background B for a pixel is sampled D px to both
sides of it along the normal of the local orientation (structure tensor, sigma 2), keeping the side
sample that looks least like hair. Hair colour F = normalized-convolution mean of pixels both passes
call opaque (sigma 15). alpha = clip(((I-B).(F-B)) / |F-B|^2). Used only where |F-B| > CMIN and the
pixel lies in the edge zone (8 px inside to 48 px outside the run's mask) and the 48 px pass or a
line filter says something is there; elsewhere the teacher keeps a base pass.
Usage: teacher_strand.py RUN BASE(d8|d48) D CMIN FRAME...   -> fh_teach_strand<base><D>_<run>"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

run, base, D, cmin = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
keys = [int(v) for v in sys.argv[5:]]
clip, a, b, mdir, d8, d48 = RUNS[run]
F_, M, A8, A48 = (index(B / clip / x) for x in ("frames", mdir, d8, d48))
out = B / clip / f"fh_teach_strand{base}{int(D)}_{run}"
out.mkdir(exist_ok=True)


def nconv(img, w, s):
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), s)
    den = cv2.GaussianBlur(w, (0, 0), s)[..., None]
    return num / np.maximum(den, 1e-4), den[..., 0]


stats = []
for k in keys:
    I = np.asarray(Image.open(F_[k]).convert("RGB")).astype(np.float32) / 255
    a8, a48 = load_alpha(A8[k]).astype(np.float32), load_alpha(A48[k]).astype(np.float32)
    mm = (load_alpha(M[k]) > 0.5).astype(np.uint8)
    L = I.mean(2)
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), 2) for v in (gx * gx, gy * gy, gx * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # direction of strongest gradient = strand normal
    nx, ny = np.cos(theta), np.sin(theta)
    h, w = L.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    Fh, fden = nconv(I, ((a8 > 0.97) & (a48 > 0.97)).astype(np.float32), 15)
    side = []
    for s in (1, -1):
        smp = cv2.remap(I, X + s * D * nx, Y + s * D * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sa = cv2.remap(np.maximum(a8, a48), X + s * D * nx, Y + s * D * ny, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        side.append((smp, np.linalg.norm(smp - Fh, axis=2), sa))
    # background = the side sample farther from hair colour (ties: lower pass alpha)
    pick0 = side[0][1] - 0.2 * side[0][2] >= side[1][1] - 0.2 * side[1][2]
    Bh = np.where(pick0[..., None], side[0][0], side[1][0])
    FB = Fh - Bh
    c2 = (FB * FB).sum(2)
    col = np.clip(((I - Bh) * FB).sum(2) / np.maximum(c2, 1e-4), 0, 1)
    din = cv2.distanceTransform(mm, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(1 - mm, cv2.DIST_L2, 5)
    zone = (din <= 8) & (dout <= 48) & (fden > 0.05)
    ridge = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5)), (0, 0), 1) > 0.01
    use = zone & (np.sqrt(c2) > cmin) & ((a48 > 0.02) | ridge) & (np.maximum(a8, a48) < 0.98)
    basea = a8 if base == "d8" else a48
    t = np.where(use, col, basea)
    stats.append(use.mean())
    Image.fromarray((t * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
print(run, base, D, cmin, f"replaced {100*np.mean(stats):.2f}% of the frame")
