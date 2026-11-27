"""Make review-only SAM2 and alpha comparisons for a local video frame."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from nova_layer.adapters.capabilities.sam2_image import Sam2ImageSegmentationCapability
from nova_layer.domain.models import BoundingRegion, GuidancePoint
from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LegacyColorAffinityMattingBackend, LocalMattingExtractionEngine,
)
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.ports.precision_extraction import PrecisionExtractionRequest, PrecisionExtractionSuccess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--positive", type=int, nargs=2, action="append", required=True)
    parser.add_argument("--negative", type=int, nargs=2, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError("Cannot open video")
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, bgr = capture.read()
    if not ok:
        raise ValueError("Cannot decode requested frame")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    Image.fromarray(rgb).save(args.output / "source_frame.png")
    x, y, bw, bh = args.box
    region = BoundingRegion(x=x/width, y=y/height, width=bw/width, height=bh/height)
    points = [GuidancePoint(x=px/width, y=py/height, polarity=polarity)
              for polarity, items in (("positive", args.positive), ("negative", args.negative))
              for px, py in items]
    model = Sam2ImageSegmentationCapability(
        Path(__file__).resolve().parents[2] / "03_AI/models/sam2.1_hiera_tiny.pt", device="cpu")
    started = time.monotonic()
    candidates = model.predict_candidates(frame_number=args.frame, image=rgb, width=width,
                                          height=height, points=points, bounding_region=region)
    selected = candidates.score_selected_candidate
    mask = np.where(np.asarray(selected.mask) > 0, 255, 0).astype(np.uint8)
    for index, candidate in enumerate(candidates.candidates):
        Image.fromarray(np.where(np.asarray(candidate.mask)>0,255,0).astype(np.uint8)).save(
            args.output / f"candidate_{index}.png")
    compare = []
    algorithms = {}
    for name, backend in (("previous", LegacyColorAffinityMattingBackend()), ("statistical", None)):
        engine = LocalMattingExtractionEngine(backend=backend) if backend else LocalMattingExtractionEngine()
        outcome = engine.extract(PrecisionExtractionRequest(
            request_id=f"{name}-{args.frame}", source_width=width, source_height=height,
            source_rgb=rgb.tobytes(), mask=BinaryMask.from_pixels(width,height,mask.tobytes())))
        if not isinstance(outcome, PrecisionExtractionSuccess):
            raise RuntimeError(f"{name} extraction failed: {outcome.error_code}")
        rgba = np.frombuffer(outcome.image.data,np.uint8).reshape(height,width,4).copy()
        Image.fromarray(rgba).save(args.output / f"{name}_rgba.png")
        Image.fromarray(rgba[:, :, 3]).save(args.output / f"{name}_alpha.png")
        alpha = rgba[:,:,3:4].astype(np.float32)/255
        for bg_name, bg in (("green",np.array([25,170,85],np.float32)),
                            ("magenta",np.array([170,35,145],np.float32))):
            pixels=np.rint(rgb*alpha+bg*(1-alpha)).astype(np.uint8)
            Image.fromarray(pixels).save(args.output / f"{name}_{bg_name}.png")
            compare.append((name,bg_name,Image.fromarray(pixels).resize((960,540))))
        algorithms[name]={"algorithm":outcome.diagnostics["algorithm"],
                          "soft_fraction":round(float(np.mean((rgba[:,:,3]>0)&(rgba[:,:,3]<255))),6)}
    sheet=Image.new("RGB",(1920,1140),"#171717")
    for index,(name,bg_name,frame) in enumerate(compare):
        left=(index//2)*960;top=(index%2)*570
        sheet.paste(frame,(left,top+30))
        ImageDraw.Draw(sheet).text((left+12,top+7),f"{name} / {bg_name}",fill="white")
    sheet.save(args.output/"comparison.jpg",quality=93)
    with args.video.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    report={"video":str(args.video.resolve()),"video_sha256":digest,"frame":args.frame,
            "dimensions":[width,height],"box":args.box,"positive":args.positive,
            "negative":args.negative,"selected_score":float(selected.confidence),
            "candidate_scores":[float(item.confidence) for item in candidates.candidates],
            "inference_seconds":round(time.monotonic()-started,2),"algorithms":algorithms,
            "artist_approved":False,"ground_truth_available":False,"scope":"single-frame review only"}
    (args.output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":main()
