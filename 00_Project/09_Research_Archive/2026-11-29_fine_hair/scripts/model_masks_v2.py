"""Tracker-like masks v2: general BiRefNet segmentation (> 0.5) limited to within R px of the
benchmark subject, holes filled. v1 kept whole connected components, so a person in the background
plate who touches the subject was swallowed (IoU 0.43-0.68, clips excluded). A video tracker follows
the subject, so v2 keeps the segmentation's own edge errors near the subject and drops lookalikes
further than R px away. Reports how far the model mask edge sits from the truth edge on the scored
(valid) boundary: median and 90th percentile in px.
Usage: model_masks_v2.py BENCH:FIRST[:COUNT] [...]   (default 12 frames, missing frames skipped; writes masks_model/)"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.home() / "mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha  # noqa: E402

B = Path.home() / "mnt/NOVA_Layer/06_Test/benchmarks"
S = Path.home() / "mnt/juicefx/ComfyUI/temp/seg_out"
R = 40
for spec in sys.argv[1:]:
    n, a, *rest = spec.split(":"); a = int(a); count = int(rest[0]) if rest else 12
    out = B / n / "masks_model"; out.mkdir(exist_ok=True)
    M = index(B / n / "masks")
    V = index(B / n / "valid") if (B / n / "valid").exists() else None
    meds, p90s = [], []
    for k in [k for k in range(a, a + count) if k in M]:
        ref = (load_alpha(M[k]) > 0.5).astype(np.uint8)
        h, w = ref.shape
        seg = np.asarray(Image.open(S / f"{n}_{k:04d}.png")).astype(np.float32) / 65535
        if seg.shape != (h, w):
            seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR)
        near = cv2.distanceTransform(1 - ref, cv2.DIST_L2, 5) <= R
        m = ((seg > 0.5) & near).astype(np.uint8)
        f = m.copy(); cv2.floodFill(f, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2); m = (f != 2)
        Image.fromarray((m * 255).astype(np.uint8)).save(out / f"mask_{k:04d}.png")
        eb = cv2.morphologyEx(ref, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        em = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        d = cv2.distanceTransform((~em).astype(np.uint8), cv2.DIST_L2, 5)
        sel = eb.copy(); sel[:45] = False; sel[1030:] = False
        if V:
            sel &= load_alpha(V[k]) > 0.5
        meds.append(np.median(d[sel])); p90s.append(np.percentile(d[sel], 90))
    print(f"{n:22s} model mask v2: edge distance on scored boundary median {np.mean(meds):.1f} px, p90 {np.mean(p90s):.1f} px")
