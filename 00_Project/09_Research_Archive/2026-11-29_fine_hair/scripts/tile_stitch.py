"""Stitch zoomed tile masks (2x2 tiles, ~56% of each side, each inferred at 1280) back to the crop and
build two teachers in ComfyUI temp/teach_out/<variant>/<run>/k<frame>.png (16-bit, crop size):
  tile_all  : the stitched tiles everywhere (linear feathering across the overlaps)
  tile_band : the stitched tiles only where the full-crop 1280 mask or the tiles are soft
              (0.02 < a < 0.98, dilated 5 px) within 48 px of the full mask's subject (> 0.5);
              elsewhere the full-crop 1280 mask (tiles lack the whole-subject context)"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
C = Path.home()/'mnt/juicefx/ComfyUI/temp'
SRC = sys.argv[1] if len(sys.argv) > 1 else 's1280'      # folder of the tile masks
PREFIX = sys.argv[2] if len(sys.argv) > 2 else 'tile'    # -> <prefix>_all, <prefix>_band
CROPS = sys.argv[3] if len(sys.argv) > 3 else 'teach'    # crop folder under nova_bench (teach = 48 px, teach8 = 8 px)
FULL = sys.argv[4] if len(sys.argv) > 4 else 's1280'     # whole-crop masks under teach_out
meta = json.load(open(C/'nova_bench'/CROPS/'tiles.json'))
done = 0
for key, m in meta.items():
    r, stem = key.split('/')
    W, H = m['size']
    tiles = [C/'teach_out'/SRC/r/f'{stem}_t{i}.png' for i in range(4)]
    full_p = C/'teach_out'/FULL/r/f'{stem}.png'
    if not all(p.exists() for p in tiles) or not full_p.exists():
        continue
    acc, wsum = np.zeros((H, W)), np.zeros((H, W))
    for (x0, y0, x1, y1), p in zip(m['boxes'], tiles):
        a = np.asarray(Image.open(p)).astype(np.float64) / 65535
        if a.shape != (y1 - y0, x1 - x0):  # e.g. AI-upscaled tiles: mask at 2x, back to tile size
            a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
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
    for var, arr in ((f'{PREFIX}_all', st), (f'{PREFIX}_band', band)):
        o = C/'teach_out'/var/r; o.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(np.clip(arr, 0, 1) * 65535).astype(np.uint16)).save(o/f'{stem}.png')
    done += 1
print('stitched', done, 'of', len(meta))
