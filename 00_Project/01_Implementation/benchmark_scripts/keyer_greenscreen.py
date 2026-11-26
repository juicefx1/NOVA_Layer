"""Reference colour-difference keyer (IBK-style) for green-screen comparison.

alpha = 1 - clip((G - max(R, B)) / screen_difference, 0, 1), where the screen
difference comes from a smooth clean-plate estimate (background pixels outside the
dilated SAM mask, filled and blurred). A standard comp-style key, used only as a
reference: it is not ground truth (spill and screen markers affect it).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

tag, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
root = Path("/home/claude/gs") / tag
out = root / "keyer"
out.mkdir(exist_ok=True)
for n in range(start, end + 1):
    rgb = np.asarray(Image.open(root / "frames" / f"frame_{n:04d}.png").convert("RGB")).astype(np.float32) / 255
    mask = np.asarray(Image.open(root / "masks" / f"mask_{n:04d}.png")) > 127
    diff = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
    background = ~cv2.dilate(mask.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
    # Clean-plate screen difference: normalised blur of background-only values.
    weight = cv2.GaussianBlur(background.astype(np.float32), (0, 0), 40)
    plate = cv2.GaussianBlur(np.where(background, diff, 0).astype(np.float32), (0, 0), 40)
    plate = plate / np.maximum(weight, 1e-4)
    plate = np.maximum(plate, 0.05)
    alpha = 1.0 - np.clip(diff / plate, 0.0, 1.0)
    # Clamp far background and deep core like a comp garbage/core matte would.
    alpha[background & (alpha < 0.15)] = 0.0
    core = cv2.erode(mask.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    alpha[core] = 1.0
    Image.fromarray(np.round(alpha * 255).astype(np.uint8)).save(out / f"frame_{n:06d}.png")
print("keyed", tag, end - start + 1)
