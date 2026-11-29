"""Exclude the rim of a screen opening (car window) from validity: those edges belong to the
set (window frame), not to the subject seen through it."""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
B = Path(sys.argv[1]); band = int(sys.argv[2]); screen = sys.argv[3]
out = B / "valid_subject"; out.mkdir(exist_ok=True)
fr = []
for p in sorted((B / "plate").glob("frame_*.png")):
    n = int(p.stem.split("_")[1])
    im = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    s = (b - r) if screen == "blue" else g - np.maximum(r, b)
    s = cv2.GaussianBlur(s, (0, 0), 1.0)
    use = np.zeros(s.shape, bool); use[45:1030] = True
    lvl = np.median(s[use & (s > np.percentile(s[use], 75))])
    scr = (use & (s > 0.6 * lvl)).astype(np.uint8)
    scr = cv2.morphologyEx(scr, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(scr)
    keep = np.isin(lab, [i for i in range(1, cnt) if st[i, cv2.CC_STAT_AREA] > 5000])
    pts = cv2.findNonZero(keep.astype(np.uint8))
    hull = np.zeros(s.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(pts)], 1)
    edge = cv2.morphologyEx(hull, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rim = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*band+1, 2*band+1))) > 0
    v = np.asarray(Image.open(B / "valid" / f"valid_{n:04d}.png").convert("L")) > 127
    nv = v & ~rim
    Image.fromarray((nv * 255).astype(np.uint8)).save(out / f"valid_{n:04d}.png")
    fr.append((n, v.mean(), nv.mean()))
print(B.name, "frames", len(fr), "valid %.3f -> %.3f" % (np.mean([f[1] for f in fr]), np.mean([f[2] for f in fr])))
