"""End-to-end check of the product per-person path (app code, not research scripts) on the Mac:
extract_alpha_clip with recipe matting_subjects="per_person" -> default factory (SAM 3.1 detection
in ComfyUI + the app's SAM 2.1 tracker) -> BiRefNet HR-2K via the ComfyUI fast runtime, 8 px.
Selection = the group SAM 2.1 track of kr_101_004_sc_a (what the app would hold as confirmed masks).
Writes kr_101_004_sc_a/app_pp8 and app_g8 (same pipeline, together) and scores both against the
vendor roto."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "02_Source/src"))
sys.path.insert(0, str(ROOT / "02_Source/tools"))
from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip  # noqa: E402
from nova_layer.app.alpha_extraction import create_matting_engine  # noqa: E402
from nova_layer.app.inference_runtime import apply_matting_runtime  # noqa: E402
from nova_layer.app.video_extraction_service import VideoExtractionService  # noqa: E402
from nova_layer.domain.models import AlphaExtractionRecipe  # noqa: E402

B = ROOT / "06_Test/benchmarks/kr_101_004_sc_a"
FIRST, LAST = 1041, 1051
apply_matting_runtime("comfyui_fast")
service = VideoExtractionService(create_matting_engine("birefnet_onnx"))
sources = tuple((n, f"m{n}") for n in range(FIRST, LAST + 1))


def read_frame(n):
    return np.asarray(Image.open(B / "frames" / f"frame_{n:04d}.png").convert("RGB"))


def read_mask(ref):
    n = int(ref[1:])
    return np.where(np.asarray(Image.open(B / "sam2s_shape_masks" / f"frame_{n:06d}.png").convert("L")) > 127, 255, 0).astype(np.uint8)


report = {}
for subjects, out_name in (("per_person", "app_pp8"), ("together", "app_g8")):
    out = B / out_name
    out.mkdir(exist_ok=True)

    def stage(output, out=out):
        Image.fromarray(output.rgba[..., 3]).save(out / f"frame_{output.frame_number:06d}.png")
        return str(out / f"frame_{output.frame_number:06d}.png")

    start = time.time()
    result = extract_alpha_clip(
        AlphaClipRequest(FIRST, LAST, sources, AlphaExtractionRecipe(
            mode="birefnet_onnx", matting_unknown_radius=8, matting_subjects=subjects,
        )),
        service, read_frame=read_frame, read_mask=read_mask, stage_frame=stage,
        should_cancel=lambda: False,
        report_progress=lambda i, n, msg: print(f"  [{subjects}] {i}/{n} {msg}", flush=True),
    )
    report[subjects] = {
        "seconds": round(time.time() - start, 1),
        "record": result.alpha_extraction.model_dump(mode="json"),
        "per_person": result.diagnostics.get("per_person"),
    }
    print(subjects, "done in", report[subjects]["seconds"], "s", flush=True)

from research_fusion_benchmark import index, load_alpha  # noqa: E402
import cv2  # noqa: E402

T, M = index(B / "keyer"), index(B / "masks")
k3 = np.ones((3, 3), np.uint8)
for name in ("model_s8", "model_pp8", "app_g8", "app_pp8"):
    A = index(B / name)
    errs = []
    for n in range(FIRST, LAST + 1):
        if n not in A:
            continue
        m = (load_alpha(M[n]) > 0.5).astype(np.uint8)
        band = (cv2.dilate(m, k3, iterations=24) > 0) & ~(cv2.erode(m, k3, iterations=24) > 0)
        band[:45] = False
        band[1030:] = False
        errs.append(float(np.abs(load_alpha(A[n]) - load_alpha(T[n]))[band].mean()))
    report[name] = round(float(np.mean(errs)), 4) if errs else None
    print(f"{name:10s} edge MAE vs roto {report[name]}", flush=True)
(ROOT / "Claude outputs/app_per_person_e2e.json").write_text(json.dumps(report, indent=1, default=str))
