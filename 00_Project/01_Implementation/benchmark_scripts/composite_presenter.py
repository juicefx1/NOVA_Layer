"""Short-hair benchmark (2026-11-26): keyed green-screen presenter over the LIE_103 crowd.

Reference record of the code that built 06_Test/benchmarks/short_hair (paths were the
cloud workspace's). Key alpha from keyer_greenscreen.py; foreground despilled
(G <= max(R, B)); background = LIE_103 frames 110-133 with the letterbox cropped
(rows 112:968) and resized to 1920x1080.
"""
import cv2
import numpy as np
from PIL import Image

for i in range(24):
    n = 100 + i
    b = 110 + i
    p = np.asarray(Image.open(f"presenter/frames/frame_{n:04d}.png").convert("RGB")).astype(np.float32) / 255
    a = np.asarray(Image.open(f"presenter/keyer/frame_{n:06d}.png")).astype(np.float32) / 255
    bg = np.asarray(Image.open(f"crowd/frames/frame_{b:04d}.png").convert("RGB")).astype(np.float32)[112:968] / 255
    bg = cv2.resize(bg, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_CUBIC)
    fg = p.copy()
    fg[..., 1] = np.minimum(fg[..., 1], np.maximum(fg[..., 0], fg[..., 2]))
    c = fg * a[..., None] + bg * (1 - a[..., None])
    Image.fromarray(np.round(np.clip(c, 0, 1) * 255).astype(np.uint8)).save(f"comp/frames/frame_{n:04d}.png")
