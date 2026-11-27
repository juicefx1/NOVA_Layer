"""Non-destructive experimental alpha comparison on aligned frame numbers.

The supplied video is a candidate reference, not a verified source identity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from nova_layer.object_workflow.adapters.local_matting_extraction import (
    ColorAffinityMattingBackend, LegacyColorAffinityMattingBackend,
)
from nova_layer.object_workflow.adapters.trimap import build_trimap_from_binary_mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--alpha", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[75, 134, 136])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise ValueError("Cannot read candidate video")
    rows = []
    panels = []
    for index in args.frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = capture.read()
        original = cv2.imread(str(args.alpha / f"alpha_{index:06d}.png"), cv2.IMREAD_UNCHANGED)
        if not ok or original is None or original.ndim != 2 or bgr.shape[:2] != original.shape:
            raise ValueError(f"Frame {index} is unavailable or dimensions differ")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        trimap = build_trimap_from_binary_mask(
            width=original.shape[1], height=original.shape[0],
            binary_foreground=original >= 128, unknown_radius=8,
        )
        labels = trimap.as_array()
        old = LegacyColorAffinityMattingBackend().estimate_alpha(
            source_rgb=rgb, trimap=trimap, should_cancel=lambda: False,
        )
        new = ColorAffinityMattingBackend().estimate_alpha(
            source_rgb=rgb, trimap=trimap, should_cancel=lambda: False,
        )
        new_u8 = np.rint(new * 255).astype(np.uint8)
        Image.fromarray(new_u8).save(args.output / f"trial_alpha_{index:06d}.png")
        checker = np.full(rgb.shape, [26, 155, 80], np.float32)
        def composite(alpha):
            a = alpha[..., None].astype(np.float32)/255
            return np.rint(rgb*a + checker*(1-a)).clip(0,255).astype(np.uint8)
        comps = [composite(original), composite(np.rint(old*255).astype(np.uint8)), composite(new_u8)]
        for label, pixels in zip(("existing", "legacy fit", "statistical fit"), comps):
            sample = Image.fromarray(pixels).resize((640,360))
            panel = Image.new("RGB", (640,388), "#181818")
            panel.paste(sample,(0,28));ImageDraw.Draw(panel).text((8,7), f"frame {index} · {label}", fill="white")
            panels.append(panel)
        unknown = labels == 128
        rows.append({"frame": index,
                     "existing_soft_fraction": round(float(np.mean((original>0)&(original<255))),6),
                     "legacy_soft_fraction": round(float(np.mean((old>0)&(old<1))),6),
                     "new_soft_fraction": round(float(np.mean((new_u8>0)&(new_u8<255))),6),
                     "legacy_to_new_band_mean_absolute_change": round(float(np.mean(abs(new[unknown]-old[unknown]))),6)})
    sheet = Image.new("RGB", (1920, 388*len(args.frames)))
    for n, panel in enumerate(panels):sheet.paste(panel,((n%3)*640,(n//3)*388))
    sheet.save(args.output / "contact_sheet.jpg", quality=92)
    report={"candidate_video":str(args.video.resolve()),"existing_alpha":str(args.alpha.resolve()),
            "source_identity_verified":False,"ground_truth_available":False,
            "meaning":"Visual review trial only; soft fractions and changes do not measure accuracy.",
            "frames":rows}
    (args.output / "report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
