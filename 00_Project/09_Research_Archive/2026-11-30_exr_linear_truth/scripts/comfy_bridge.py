"""Run NOVA's hair-preset BiRefNet pipeline with ComfyUI inference relayed through files.
capture: save the exact crops NOVA would upload; replay: build NOVA alphas from ComfyUI masks."""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
from nova_layer.app.alpha_extraction import recipe_options
from nova_layer.app.alpha_presets import apply_alpha_preset
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.object_workflow.adapters.comfyui_birefnet import ComfyUIBiRefNetMattingBackend, decode_comfyui_mask_8bit
from nova_layer.object_workflow.adapters.local_matting_extraction import LocalMattingExtractionEngine
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.ports.precision_extraction import PrecisionExtractionRequest, PrecisionExtractionSuccess

import os
DECODE = os.environ.get('NOVA_BENCH_DECODE', '1') == '1'
mode, bench, rng = sys.argv[1], sys.argv[2], sys.argv[3]
B = Path(os.environ["NOVA_BENCH_ROOT"])/bench if os.environ.get("NOVA_BENCH_ROOT") else Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"/bench
TEMP = Path.home()/"mnt/juicefx/ComfyUI/temp"
CROPS = TEMP/"nova_bench"; CROPS.mkdir(parents=True, exist_ok=True)
mapping = json.loads(Path(sys.argv[4]).read_text()) if mode == "replay" else {}

class Relay(ComfyUIBiRefNetMattingBackend):
    frame = 0
    def _prepare_inference(self): return (1024, 1024)
    def _infer_crop(self, crop_rgb, model_size, should_cancel):
        key = f"{bench}_{self.frame:04d}"
        if mode == "capture":
            Image.fromarray(crop_rgb).save(CROPS/f"{key}.png", compress_level=1)
            return np.zeros(crop_rgb.shape[:2], np.float32)
        src = Path(mapping[key]) if mapping[key].startswith("/") else TEMP/mapping[key]
        m = Image.open(src)
        a = np.asarray(m)
        if a.dtype == np.uint16:
            f = a.astype(np.float32)/65535.0
            if m.size != (crop_rgb.shape[1], crop_rgb.shape[0]):  # model-size mask
                size = (crop_rgb.shape[1], crop_rgb.shape[0])
                up = os.environ.get("NOVA_BENCH_UP", "bilinear")
                if up == "bilinear":  # ONNX path
                    f = np.asarray(Image.fromarray(np.clip(f, 0, 1)).resize(size, Image.Resampling.BILINEAR), np.float32)
                else:
                    import cv2
                    p = np.clip(f.astype(np.float64), 1e-6, 1 - 1e-6)
                    src = np.log(p / (1 - p)) if up.endswith("logit") else p
                    interp = {"bicubic_logit": cv2.INTER_CUBIC, "bicubic_prob": cv2.INTER_CUBIC, "bilinear_logit": cv2.INTER_LINEAR, "area_logit": cv2.INTER_AREA}[up]
                    r = cv2.resize(src.astype(np.float32), size, interpolation=interp)
                    f = (1 / (1 + np.exp(-r))).astype(np.float32) if up.endswith("logit") else np.clip(r, 0, 1).astype(np.float32)
            return f
        assert m.size == (crop_rgb.shape[1], crop_rgb.shape[0]), (m.size, crop_rgb.shape)
        a = np.asarray(m.convert("L"))
        return decode_comfyui_mask_8bit(a) if DECODE else a.astype(np.float32)/255.0

first, last = (int(v) for v in rng.split("-"))
recipe = apply_alpha_preset(AlphaExtractionRecipe(mode="birefnet_onnx"), os.environ.get("NOVA_BENCH_PRESET", "hair"), hr_model=True)
backend = Relay(environ={})
backend._model_name = "birefnet.safetensors"
options = recipe_options(recipe) | {"matting_backend_impl": backend}
engine = LocalMattingExtractionEngine(matting_backend="color_affinity")
frames, masks = index(B/os.environ.get("NOVA_BENCH_FRAMES", "frames")), index(B/os.environ.get("NOVA_BENCH_MASKS", "masks"))
out = B/(sys.argv[5] if len(sys.argv) > 5 else "comfy_birefnet"); out.mkdir(exist_ok=True)
for n in [k for k in range(first, last+1) if k in frames]:
    backend.frame = n
    rgb = np.asarray(Image.open(frames[n]).convert("RGB"))
    mask = (load_alpha(masks[n]) > 0.5).astype(np.uint8)*255
    h, w = mask.shape
    if not mask.any():  # object left the frame / fully hidden: empty alpha, nothing to infer
        if mode == "replay":
            Image.fromarray(np.zeros((h, w), np.uint8)).save(out/f"frame_{n:06d}.png")
        continue
    r = engine.extract(PrecisionExtractionRequest(request_id=str(n), source_width=w, source_height=h,
        source_rgb=rgb.tobytes(), mask=BinaryMask.from_pixels(w, h, mask.tobytes()), provider_options=options))
    assert isinstance(r, PrecisionExtractionSuccess), r
    if mode == "replay":
        a = np.frombuffer(r.image.data, np.uint8).reshape(h, w, 4)[:, :, 3]
        Image.fromarray(a).save(out/f"frame_{n:06d}.png")
print(mode, bench, "done", sorted(p.name for p in CROPS.glob(f"{bench}_*"))[:2])
