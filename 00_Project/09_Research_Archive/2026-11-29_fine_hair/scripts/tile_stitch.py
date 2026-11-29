"""Stitch zoomed tile masks (2x2 tiles, ~56% of each side, each inferred at 1280) back to the crop and
build two teachers in ComfyUI temp/teach_out/<variant>/<run>/k<frame>.png (16-bit, crop size):
  tile_all  : the stitched tiles everywhere (linear feathering across the overlaps)
  tile_band : the stitched tiles only where the full-crop 1280 mask or the tiles are soft
              (0.02 < a < 0.98, dilated 5 px) within 48 px of the full mask's subject (> 0.5);
              elsewhere the full-crop 1280 mask (tiles lack the whole-subject context)"""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
C = Path.home()/'mnt/juicefx/ComfyUI/temp'
meta = json.load(open(C/'nova_bench/teach/tiles.json'))
done = 0
for key, m in meta.items():
    r, stem = key.split('/')
    W, H = m['size']
    tiles = [C/'teach_out/s1280'/r/f'{stem}_t{i}.png' for i in range(4)]
    full_p = C/'teach_out/s1280'/r/f'{stem}.png'
    if not all(p.exists() for p in tiles) or not full_p.exists():
        continue
    acc, wsum = np.zeros((H, W)), np.zeros((H, W))
    for (x0, y0, x1, y1), p in zip(m['boxes'], tiles):
        a = np.asarray(Image.open(p)).astype(np.float64) / 65535
        th, tw = a.shape
        yy, xx = np.mgrid[:th, :tw]
        wgt = np.minimum.reduce([xx + 1, tw - xx, yy + 1, th - yy]).astype(np.float64)
        acc[y0:y1, x0:x1] += a * wgt
        wsum[y0:y1, x0:x1] += wgt
    st = acc / np.maximum(wsum, 1e-9)
    full = np.asarray(Image.open(full_p)).astype(np.float64) / 65535
    soft = (((full > 0.02) & (full < 0.98)) | ((st > 0.02) & (st < 0.98))).astype(np.uint8)
    soft = cv2.dilate(soft, np.ones((11, 11), np.uint8)) > 0
    near = cv2.distanceTransform(1 - (full > 0.5).astype(np.uint8), cv2.DIST_L2, 5) <= 48
    band = np.where(soft & near, st, full)
    for var, arr in (('tile_all', st), ('tile_band', band)):
        o = C/'teach_out'/var/r; o.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(np.clip(arr, 0, 1) * 65535).astype(np.uint16)).save(o/f'{stem}.png')
    done += 1
print('stitched', done, 'of', len(meta))
