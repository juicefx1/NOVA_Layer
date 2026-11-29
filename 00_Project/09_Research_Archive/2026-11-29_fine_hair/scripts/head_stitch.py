"""Paste the head-centred zoom tile (60% of each side, inferred at 1280) back into the whole-crop
1280 mask, feathered over 24 px at the tile border. head_all: the tile everywhere it covers;
head_band: only where either mask is soft (0.02-0.98, dilated 5 px) within 48 px of the subject."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
C = Path.home()/'mnt/juicefx/ComfyUI/temp'
meta = json.load(open(C/'nova_bench/teach/head.json'))
n = 0
for key, m in meta.items():
    r, stem = key.split('/')
    hp, fp = C/'teach_out/head48'/r/f'{stem}.png', C/'teach_out/s1280'/r/f'{stem}.png'
    if not (hp.exists() and fp.exists()):
        continue
    full = np.asarray(Image.open(fp)).astype(np.float64) / 65535
    x0, y0, x1, y1 = m['box']
    t = np.asarray(Image.open(hp)).astype(np.float64) / 65535
    if t.shape != (y1 - y0, x1 - x0):
        t = cv2.resize(t, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[:y1 - y0, :x1 - x0]
    edge = np.minimum.reduce([xx, x1 - x0 - 1 - xx, yy, y1 - y0 - 1 - yy]).astype(np.float64)
    W, H = m['size']
    # do not feather at the crop's own border (nothing outside to blend with)
    if x0 == 0: edge = np.where(xx < 24, np.maximum(edge, 24), edge)
    if y0 == 0: edge = np.where(yy < 24, np.maximum(edge, 24), edge)
    if x1 == W: edge = np.where(x1 - x0 - 1 - xx < 24, np.maximum(edge, 24), edge)
    if y1 == H: edge = np.where(y1 - y0 - 1 - yy < 24, np.maximum(edge, 24), edge)
    w = np.clip(edge / 24, 0, 1)
    allm = full.copy(); allm[y0:y1, x0:x1] = w * t + (1 - w) * full[y0:y1, x0:x1]
    soft = (((full > 0.02) & (full < 0.98)) | ((allm > 0.02) & (allm < 0.98))).astype(np.uint8)
    soft = cv2.dilate(soft, np.ones((11, 11), np.uint8)) > 0
    near = cv2.distanceTransform(1 - (full > 0.5).astype(np.uint8), cv2.DIST_L2, 5) <= 48
    band = np.where(soft & near, allm, full)
    for var, arr in (('head_all', allm), ('head_band', band)):
        o = C/'teach_out'/var/r; o.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(np.clip(arr, 0, 1) * 65535).astype(np.uint16)).save(o/f'{stem}.png')
    n += 1
print('head stitched', n)
