"""BiRefNet HR-2K matte from the ideal mask (key alpha > 0.5, as the "truth" method of single_person_compare),
through the ComfyUI fast runtime (same engine as single_person_compare), run on the Mac.
Usage: ideal_mask_matte.py BENCH RADIUS FIRST LAST   -> BENCH/ideal_m<RADIUS>/frame_<n>.png (skips existing)"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "02_Source/src"))
from nova_layer.app.alpha_extraction import create_matting_engine, recipe_options  # noqa: E402
from nova_layer.app.inference_runtime import apply_matting_runtime  # noqa: E402
from nova_layer.app.video_extraction_service import FrameExtractionInput, VideoExtractionService  # noqa: E402
from nova_layer.domain.models import AlphaExtractionRecipe  # noqa: E402

bench, radius, first, last = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
import os  # noqa: E402
MASKS = os.environ.get("MASKS")  # e.g. det_masks: matte a tracked mask instead of the ideal one
out = bench / (f"{MASKS.replace('_masks', '')}_m{radius}" if MASKS else f"ideal_m{radius}")
out.mkdir(exist_ok=True)
apply_matting_runtime("comfyui_fast")
service = VideoExtractionService(create_matting_engine("birefnet_onnx"))
opts = recipe_options(AlphaExtractionRecipe(mode="birefnet_onnx", matting_unknown_radius=radius))
for n in range(first, last + 1):
    dst = out / f"frame_{n:04d}.png"
    if dst.exists():
        continue
    t = time.time()
    rgb = np.asarray(Image.open(bench / "frames" / f"frame_{n:04d}.png").convert("RGB"))
    src = bench / MASKS / f"frame_{n:04d}.png" if MASKS else bench / "keyer" / f"frame_{n:06d}.png"
    key = np.asarray(Image.open(src).convert("L"))
    o = service.extract_frame(FrameExtractionInput(n, rgb, np.where(key > 127, 255, 0).astype(np.uint8)),
                              should_cancel=lambda: False, provider_options=opts)
    Image.fromarray(o.rgba[..., 3]).save(dst)
    print(n, round(time.time() - t, 1), "s", flush=True)
