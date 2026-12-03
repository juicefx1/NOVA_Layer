"""Matte a tracked mask after dilating it outward by D px (defocused / motion-blurred edges: the SAM
track sits inside the blur halo, so the matting band never reaches the halo's outer edge).
Same engine as ideal_mask_matte.py (ComfyUI fast runtime, BiRefNet HR-2K). Run on the Mac.
Usage: dilate_mask_matte.py BENCH MASKS_DIR DILATE RADIUS FIRST LAST
   -> BENCH/<masks>_d<DILATE>_m<RADIUS>/frame_<n>.png (skips existing)"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "02_Source/src"))
from nova_layer.app.alpha_extraction import create_matting_engine, recipe_options  # noqa: E402
from nova_layer.app.inference_runtime import apply_matting_runtime  # noqa: E402
from nova_layer.app.video_extraction_service import FrameExtractionInput, VideoExtractionService  # noqa: E402
from nova_layer.domain.models import AlphaExtractionRecipe  # noqa: E402

bench, masks, dil, radius, first, last = (Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
                                          int(sys.argv[5]), int(sys.argv[6]))
out = bench / f"{masks.replace('_masks', '')}_d{dil}_m{radius}"
out.mkdir(exist_ok=True)
apply_matting_runtime("comfyui_fast")
service = VideoExtractionService(create_matting_engine("birefnet_onnx"))
opts = recipe_options(AlphaExtractionRecipe(mode="birefnet_onnx", matting_unknown_radius=radius))
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
for n in range(first, last + 1):
    dst = out / f"frame_{n:04d}.png"
    if dst.exists():
        continue
    t = time.time()
    rgb = np.asarray(Image.open(bench / "frames" / f"frame_{n:04d}.png").convert("RGB"))
    m = np.asarray(Image.open(bench / masks / f"frame_{n:04d}.png").convert("L")) > 127
    m = cv2.dilate(m.astype(np.uint8), k) > 0
    o = service.extract_frame(FrameExtractionInput(n, rgb, np.where(m, 255, 0).astype(np.uint8)),
                              should_cancel=lambda: False, provider_options=opts)
    Image.fromarray(o.rgba[..., 3]).save(dst)
    print(n, round(time.time() - t, 1), "s", flush=True)
