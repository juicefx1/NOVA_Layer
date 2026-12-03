"""Overlay a UHD (3840x2160) roto PNG on its plate using the mapping read from the roto Nuke script:
roto = (plate - (cx, cy)) * k + (1920, 1080). Writes a 1152-wide check jpg. Usage:
roto_map_check.py PLATE_EXR ROTO_PNG[,ROTO_PNG...] k cx cy OUT_JPG"""
import sys

import cv2
import numpy as np
import OpenEXR

plate, rotos, k, cx, cy, out = sys.argv[1], sys.argv[2].split(","), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
AP = np.array([[1.4514393161, -0.2365107469, -0.2149285693], [-0.0765537734, 1.1762296998, -0.0996759264],
               [0.0083161484, -0.0060324498, 0.9977163014]], np.float32)
rgb = OpenEXR.File(plate).channels()["RGB"].pixels.astype(np.float32)
H, W = rgb.shape[:2]
lin = np.maximum(rgb @ AP.T, 0); lin *= 0.10 / np.median(lin @ np.array([0.2126, 0.7152, 0.0722], np.float32))
v = (np.clip(lin * 2, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1]
a = np.max([cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., 3] for p in rotos], axis=0).astype(np.float32) / 255
# inverse map: plate = (roto - (1920,1080)) / k + c  -> affine from roto to plate
M = np.array([[1 / k, 0, cx - 1920 / k], [0, 1 / k, cy - 1080 / k]], np.float32)
full = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
ov = v.astype(np.float32); ov[..., 2] = ov[..., 2] * (1 - full) + 255 * full
s = 1152 / W
cv2.imwrite(out, np.hstack([cv2.resize(v, (1152, int(H * s))), cv2.resize(ov.astype(np.uint8), (1152, int(H * s)))]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("ok", W, H, "roto cov %.1f%%" % ((full > 0.5).mean() * 100))
