"""Automatic teacher from neighbouring frames: for key frame k, warp the pass (8 px or 48 px) of
frames k-R..k+R onto k with DIS optical flow (computed on the plate, backward), then take the
per-pixel median (or mean). Same model, other views of the same hair.
Usage: teacher_temporal.py RUN PASS(d8|d48) R STAT(median|mean) FRAME...  -> fh_teach_t<pass><R><stat>_<run>"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from fh_features import RUNS, B  # noqa: E402
from research_fusion_benchmark import index, load_alpha  # noqa: E402

run, which, R, stat = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
keys = [int(v) for v in sys.argv[5:]]
clip, a, b, mdir, d8, d48 = RUNS[run]
F = index(B / clip / "frames")
A = index(B / clip / (d8 if which == "d8" else d48))
out = B / clip / f"fh_teach_t{which}{R}{stat}_{run}"
out.mkdir(exist_ok=True)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
gray = lambda k: cv2.cvtColor(np.asarray(Image.open(F[k]).convert("RGB")), cv2.COLOR_RGB2GRAY)
for k in keys:
    g0 = gray(k)
    h, w = g0.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    stack = [load_alpha(A[k])]
    for j in range(k - R, k + R + 1):
        if j == k or j not in A or j not in F:
            continue
        flow = dis.calc(g0, gray(j), None)  # where each pixel of k is in frame j
        stack.append(cv2.remap(load_alpha(A[j]).astype(np.float32), gx + flow[..., 0], gy + flow[..., 1],
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    s = np.stack(stack)
    t = np.median(s, 0) if stat == "median" else s.mean(0)
    Image.fromarray((np.clip(t, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(out / f"frame_{k:06d}.png")
print(run, which, R, stat, "frames", len(stack))
