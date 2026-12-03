"""Score alpha PNG folders of a benchmark against its truth with single_person_compare's metrics
(edge = mean |a - t| within +/-24 px of truth > 0.5, inside valid and rows 45:1030; full; missed; extra).
Usage: score_alpha_dir.py BENCH DIR [DIR ...]   (frame files frame_<n>.png or frame_<6n>.png)"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

B = Path(sys.argv[1])
truth = {int(p.stem[-6:]): p for p in (B / "keyer").glob("*.png")}
vdir = {int(p.stem[-4:]): p for p in (B / "valid").glob("*.png")}
png = lambda p: np.asarray(Image.open(p).convert("L"))  # noqa: E731
K = np.ones((49, 49), np.uint8)
for d in sys.argv[2:]:
    acc = {"edge": [], "full": [], "missed": [], "extra": []}
    for n in sorted(truth):
        f = next((B / d / name for name in (f"frame_{n:04d}.png", f"frame_{n:06d}.png") if (B / d / name).exists()), None)
        if f is None:
            continue
        t = png(truth[n]).astype(np.float32) / 255
        tm = t > 0.5
        valid = (png(vdir[n]) > 127) if n in vdir else np.ones(t.shape, bool)
        valid[:45] = False; valid[1030:] = False
        a = png(f).astype(np.float32) / 255
        band = (cv2.dilate(tm.astype(np.uint8), K) > 0) & ~(cv2.erode(tm.astype(np.uint8), K) > 0) & valid
        e = np.abs(a - t)
        acc["edge"].append(float(e[band].mean())); acc["full"].append(float(e[valid].mean()))
        acc["missed"].append(float((tm & (a < 0.5) & valid).sum())); acc["extra"].append(float((~tm & (a > 0.5) & valid).sum()))
    print(B.name, d, len(acc["edge"]), "frames", {k: round(float(np.mean(v)), 4) for k, v in acc.items()} if acc["edge"] else "no frames")
