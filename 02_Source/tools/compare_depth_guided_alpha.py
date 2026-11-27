"""Review a saved real-shot mask with and without local depth guidance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from nova_layer.adapters.capabilities.depth_anything_v2 import preprocess_source_rgb_for_dav2
from nova_layer.object_workflow.adapters.local_matting_extraction import LocalMattingExtractionEngine
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.ports.precision_extraction import PrecisionExtractionRequest, PrecisionExtractionSuccess
from nova_layer.object_workflow.adapters.trimap import build_trimap_from_binary_mask


def depth_prior_alpha(rgb_alpha: np.ndarray, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Experimental depth likelihood confined to the existing unknown band."""
    height, width = mask.shape
    trimap = build_trimap_from_binary_mask(
        width=width, height=height, binary_foreground=mask > 0, unknown_radius=8,
    ).as_array()
    low, high = np.percentile(depth, [2, 98])
    normalized = np.clip((depth-low)/max(high-low, 1e-6), 0, 1)
    fg = (trimap == 255).astype(np.float32)
    bg = (trimap == 0).astype(np.float32)
    kernel = (35, 35)
    mean_fg = cv2.boxFilter(normalized*fg, -1, kernel) / np.maximum(cv2.boxFilter(fg, -1, kernel), 1e-5)
    mean_bg = cv2.boxFilter(normalized*bg, -1, kernel) / np.maximum(cv2.boxFilter(bg, -1, kernel), 1e-5)
    difference = mean_fg-mean_bg
    likelihood = np.clip((normalized-mean_bg)*difference/np.maximum(difference*difference, 1e-5), 0, 1)
    confidence = np.clip((np.abs(difference)-.04)/.12, 0, 1)*.5
    valid = (trimap == 128) & (cv2.boxFilter(fg, -1, kernel) > .01) & (cv2.boxFilter(bg, -1, kernel) > .01)
    result = rgb_alpha.copy()
    result[valid] = ((1-confidence)*rgb_alpha + confidence*likelihood)[valid]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Folder containing source_frame.png and candidate_0.png")
    parser.add_argument("model", type=Path, help="Local Depth Anything V2 Small ONNX checkpoint")
    args = parser.parse_args()
    rgb = np.asarray(Image.open(args.trial / "source_frame.png").convert("RGB"))
    mask = np.asarray(Image.open(args.trial / "candidate_0.png").convert("L"))
    height, width = mask.shape
    tensor, _ = preprocess_source_rgb_for_dav2(rgb)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    raw = session.run(None, {session.get_inputs()[0].name: tensor.numpy()})[0]
    depth = cv2.resize(np.squeeze(raw).astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(depth).all() or float(np.ptp(depth)) < 1e-6:
        raise ValueError("Depth model returned an invalid or flat map")
    np.save(args.trial / "depth_guidance.npy", depth)
    lo, hi = np.percentile(depth, [2, 98])
    depth_preview = np.rint(np.clip((depth-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype(np.uint8)
    Image.fromarray(depth_preview).save(args.trial / "depth_preview.png")
    images = []
    scores = {}
    for name, guidance in (("rgb_only", None), ("depth_guided", depth)):
        options = {} if guidance is None else {"depth_guidance": guidance}
        result = LocalMattingExtractionEngine().extract(PrecisionExtractionRequest(
            request_id=name, source_width=width, source_height=height,
            source_rgb=rgb.tobytes(), mask=BinaryMask.from_pixels(width, height, mask.tobytes()),
            provider_options=options,
        ))
        if not isinstance(result, PrecisionExtractionSuccess):
            raise RuntimeError(f"{name}: {result}")
        rgba = np.frombuffer(result.image.data, np.uint8).reshape(height, width, 4).copy()
        Image.fromarray(rgba).save(args.trial / f"{name}_rgba.png")
        Image.fromarray(rgba[:, :, 3]).save(args.trial / f"{name}_alpha.png")
        alpha = rgba[:, :, 3:4].astype(np.float32)/255
        background = np.array([25,170,85], np.float32)
        composite = Image.fromarray(np.rint(rgb*alpha+background*(1-alpha)).astype(np.uint8))
        composite.save(args.trial / f"{name}_green.png")
        images.append(composite.resize((960,540)))
        scores[name] = {"soft_fraction": round(float(np.mean((rgba[:,:,3]>0)&(rgba[:,:,3]<255))),6),
                        "depth_guidance_used": result.diagnostics.get("depth_guidance_used")}
    sheet = Image.new("RGB",(1920,570),"#171717")
    for index,(name,image) in enumerate(zip(scores,images)):
        sheet.paste(image,(index*960,30))
        ImageDraw.Draw(sheet).text((index*960+12,8),name,fill="white")
    sheet.save(args.trial / "depth_comparison.jpg", quality=93)
    base = np.asarray(Image.open(args.trial / "depth_guided_alpha.png"), dtype=np.float32)/255
    prior = depth_prior_alpha(base, depth, mask)
    Image.fromarray(np.rint(prior*255).astype(np.uint8)).save(args.trial / "depth_prior_experiment_alpha.png")
    prior_composite = np.rint(
        rgb*prior[...,None]+np.array([25,170,85],np.float32)*(1-prior[...,None])
    ).astype(np.uint8)
    Image.fromarray(prior_composite).save(args.trial / "depth_prior_experiment_green.png")
    rgb_alpha = np.asarray(Image.open(args.trial / "rgb_only_alpha.png"), dtype=np.int16)
    delta = np.abs(np.rint(prior*255).astype(np.int16)-rgb_alpha)
    with args.model.open("rb") as source:
        model_hash = hashlib.file_digest(source,"sha256").hexdigest()
    report = {"source_trial":str(args.trial.resolve()),"model":str(args.model.resolve()),
              "model_sha256":model_hash,"depth_range":[float(depth.min()),float(depth.max())],
              "results":scores,"depth_prior_experiment":{"changed_pixels":int(np.count_nonzero(delta)),
                    "mean_absolute_alpha_delta":float(delta.mean())},
              "ground_truth_available":False,"artist_approved":False,
              "scope":"one frame, same SAM2 mask, RGB-only vs depth-guided"}
    (args.trial / "depth_comparison_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
