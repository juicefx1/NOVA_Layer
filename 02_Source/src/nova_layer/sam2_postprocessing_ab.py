"""Diagnostic, reproducible SAM 2 image postprocessing A/B comparison.

Run with ``python -m nova_layer.sam2_postprocessing_ab --help``. This does not
measure segmentation quality: neither output is compared with human ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from nova_layer.adapters.capabilities.sam2_image import Sam2ImageSegmentationCapability
from nova_layer.domain.models import BoundingRegion, GuidancePoint
from nova_layer.ports.capabilities import SegmentationCandidateSet
from nova_layer.ports.media import MediaReadError

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _point(value: str) -> tuple[float, float, str]:
    parts = value.split(",")
    if len(parts) not in {2, 3}:
        raise argparse.ArgumentTypeError("point must be x,y[,positive|negative] in pixels")
    try:
        x, y = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("point coordinates must be numbers") from exc
    polarity = parts[2].strip().lower() if len(parts) == 3 else "positive"
    if not np.isfinite([x, y]).all() or polarity not in {"positive", "negative"}:
        raise argparse.ArgumentTypeError("point requires finite coordinates and valid polarity")
    return x, y, polarity


def _box(value: str) -> tuple[float, float, float, float]:
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("box must be x0,y0,x1,y1 in pixels")
    try:
        coords = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("box coordinates must be numbers") from exc
    if not np.isfinite(coords).all():
        raise argparse.ArgumentTypeError("box coordinates must be finite")
    return coords  # type: ignore[return-value]


def _guidance(
    width: int,
    height: int,
    points: Sequence[tuple[float, float, str]],
    box: tuple[float, float, float, float] | None,
) -> tuple[list[GuidancePoint], BoundingRegion | None]:
    if not points and box is None:
        raise ValueError("at least one --point or --box is required")
    guidance: list[GuidancePoint] = []
    for x, y, polarity in points:
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"point ({x}, {y}) is outside {width}x{height} source")
        guidance.append(GuidancePoint(x=x / width, y=y / height, polarity=polarity))  # type: ignore[arg-type]
    region = None
    if box is not None:
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
            raise ValueError(
                f"box {box} must satisfy 0 <= x0 < x1 < {width}, 0 <= y0 < y1 < {height}"
            )
        region = BoundingRegion(
            x=x0 / width,
            y=y0 / height,
            width=(x1 - x0) / width,
            height=(y1 - y0) / height,
        )
    return guidance, region


def _mask_comparison(off: NDArray[np.uint8], on: NDArray[np.uint8]) -> dict[str, float | int]:
    if off.shape != on.shape:
        raise ValueError("OFF/ON mask dimensions differ")
    off_binary = off > 0
    on_binary = on > 0
    union = int(np.logical_or(off_binary, on_binary).sum())
    intersection = int(np.logical_and(off_binary, on_binary).sum())
    return {
        "mask_agreement_iou": intersection / union if union else 1.0,
        "off_area_pixels": int(off_binary.sum()),
        "on_area_pixels": int(on_binary.sum()),
        "changed_pixels": int(np.logical_xor(off_binary, on_binary).sum()),
    }


def _read_frame(source: Path, frame: int) -> NDArray[np.uint8]:
    if source.suffix.lower() in _IMAGE_SUFFIXES:
        if frame != 0:
            raise ValueError("a still image only has frame 0")
        with Image.open(source) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    # Import lazily so still-image diagnostics work without the optional video extra.
    from nova_layer.adapters.media.pyav_reader import PyAvMediaReader

    return PyAvMediaReader().read_frame(source, frame)


def _save_contact_sheet(
    rows: Sequence[tuple[int, NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]],
    path: Path,
) -> None:
    if not rows:
        raise ValueError("contact sheet requires at least one row")
    height, width = rows[0][1].shape[:2]
    label_height = 24
    sheet = Image.new("RGB", (3 * width, len(rows) * (height + label_height)), "#222222")
    draw = ImageDraw.Draw(sheet)
    for index, (frame, source, off, on) in enumerate(rows):
        if (
            source.shape != (height, width, 3)
            or off.shape != (height, width)
            or on.shape
            != (
                height,
                width,
            )
        ):
            raise ValueError("contact sheet inputs must share dimensions")
        top = index * (height + label_height)
        for column, label, image in (
            (0, "SOURCE", Image.fromarray(source)),
            (1, "POSTPROCESSING OFF", Image.fromarray(off).convert("RGB")),
            (2, "POSTPROCESSING ON", Image.fromarray(on).convert("RGB")),
        ):
            left = column * width
            draw.text((left + 5, top + 5), f"frame {frame} - {label}", fill="white")
            sheet.paste(image, (left, top + label_height))
    sheet.save(path)


def _save_candidate_contact_sheet(
    rows: Sequence[
        tuple[
            int,
            NDArray[np.uint8],
            SegmentationCandidateSet,
            SegmentationCandidateSet,
        ]
    ],
    path: Path,
) -> None:
    """Save every runtime candidate without implying which one is correct."""
    if not rows:
        raise ValueError("candidate contact sheet requires at least one row")
    height, width = rows[0][1].shape[:2]
    max_off = max(len(off.candidates) for _, _, off, _ in rows)
    max_on = max(len(on.candidates) for _, _, _, on in rows)
    label_height = 32
    column_count = 1 + max_off + max_on
    sheet = Image.new(
        "RGB",
        (column_count * width, len(rows) * (height + label_height)),
        "#222222",
    )
    draw = ImageDraw.Draw(sheet)
    for row_index, (frame, source, off_set, on_set) in enumerate(rows):
        if source.shape != (height, width, 3):
            raise ValueError("candidate contact sheet sources must share dimensions")
        top = row_index * (height + label_height)
        draw.text((5, top + 5), f"frame {frame} - SOURCE", fill="white")
        sheet.paste(Image.fromarray(source), (0, top + label_height))
        for variant, candidate_set, start_column in (
            ("OFF", off_set, 1),
            ("ON", on_set, 1 + max_off),
        ):
            for candidate in candidate_set.candidates:
                if candidate.mask.shape != (height, width):
                    raise ValueError("candidate contact sheet masks must share dimensions")
                column = start_column + candidate.runtime_index
                left = column * width
                selected = candidate.runtime_index == candidate_set.score_selected_index
                suffix = " - SCORE PICK" if selected else ""
                draw.text(
                    (left + 5, top + 5),
                    (
                        f"frame {frame} - {variant} C{candidate.runtime_index} "
                        f"score {candidate.confidence:.4f}{suffix}"
                    ),
                    fill="white",
                )
                sheet.paste(
                    Image.fromarray(candidate.mask).convert("RGB"),
                    (left, top + label_height),
                )
    sheet.save(path)


def _predict_candidates(
    adapter: Sam2ImageSegmentationCapability,
    frame: int,
    image: NDArray[np.uint8],
    points: Sequence[GuidancePoint],
    region: BoundingRegion | None,
) -> tuple[SegmentationCandidateSet, float]:
    started = perf_counter()
    result = adapter.predict_candidates(
        frame_number=frame,
        image=image,
        width=image.shape[1],
        height=image.shape[0],
        points=points,
        bounding_region=region,
    )
    return result, perf_counter() - started


def _candidate_summary(
    candidate_set: SegmentationCandidateSet,
    *,
    stem: str,
    run_dir: Path,
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    pixel_count = candidate_set.candidates[0].mask.size
    for candidate in candidate_set.candidates:
        filename = f"{stem}_candidate_{candidate.runtime_index:02d}.png"
        Image.fromarray(candidate.mask).save(run_dir / filename)
        area = int(np.count_nonzero(candidate.mask))
        summaries.append(
            {
                "runtime_index": candidate.runtime_index,
                "mask_file": filename,
                "confidence": candidate.confidence,
                "area_pixels": area,
                "area_fraction": area / pixel_count,
                "score_selected": (candidate.runtime_index == candidate_set.score_selected_index),
            }
        )
    return summaries


def run_comparison(
    *,
    source: Path,
    checkpoint: Path,
    output_dir: Path,
    frames: Sequence[int],
    points: Sequence[tuple[float, float, str]],
    box: tuple[float, float, float, float] | None,
    device: str = "cpu",
    model_config: str = _DEFAULT_CONFIG,
) -> Path:
    """Save one unique diagnostic run below output_dir; never replace an earlier run."""
    run_started = perf_counter()
    source = source.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"source file not found: {source}")
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint file not found: {checkpoint}")
    if not frames or len(set(frames)) != len(frames) or any(frame < 0 for frame in frames):
        raise ValueError("--frames requires unique, non-negative frame numbers")
    if not device.strip() or not model_config.strip():
        raise ValueError("--device and --model-config must not be empty")
    if source.suffix.lower() in _IMAGE_SUFFIXES and frames != [0] and tuple(frames) != (0,):
        raise ValueError("a still image only supports --frames 0")
    ordered_frames = sorted(frames)
    first_decode_started = perf_counter()
    first_image = _read_frame(source, ordered_frames[0])
    first_decode_seconds = perf_counter() - first_decode_started
    height, width = first_image.shape[:2]
    if first_image.shape != (height, width, 3):
        raise ValueError("source must decode to an RGB image")
    guidance, region = _guidance(width, height, points, box)

    source_hash = _sha256(source)
    checkpoint_hash = _sha256(checkpoint)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / f"sam2_ab_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    run_dir.mkdir(exist_ok=False)
    incomplete_marker = run_dir / "INCOMPLETE.txt"
    incomplete_marker.write_text(
        "This run did not finish. Do not use its partial images as an A/B comparison.\n",
        encoding="utf-8",
    )

    off_adapter = Sam2ImageSegmentationCapability(
        checkpoint, model_config=model_config, device=device, apply_postprocessing=False
    )
    on_adapter = Sam2ImageSegmentationCapability(
        checkpoint, model_config=model_config, device=device, apply_postprocessing=True
    )
    rows: list[tuple[int, NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]] = []
    candidate_rows: list[
        tuple[
            int,
            NDArray[np.uint8],
            SegmentationCandidateSet,
            SegmentationCandidateSet,
        ]
    ] = []
    frame_results: list[dict[str, object]] = []
    for frame in ordered_frames:
        if frame == ordered_frames[0]:
            image = first_image
            decode_seconds = first_decode_seconds
        else:
            decode_started = perf_counter()
            image = _read_frame(source, frame)
            decode_seconds = perf_counter() - decode_started
        if image.shape != (height, width, 3):
            raise ValueError(f"frame {frame} does not match first frame dimensions")
        off_set, off_seconds = _predict_candidates(off_adapter, frame, image, guidance, region)
        on_set, on_seconds = _predict_candidates(on_adapter, frame, image, guidance, region)
        off = off_set.score_selected_candidate
        on = on_set.score_selected_candidate
        stem = f"frame_{frame:06d}"
        source_file = f"{stem}_source.png"
        off_file = f"{stem}_off_mask.png"
        on_file = f"{stem}_on_mask.png"
        Image.fromarray(image).save(run_dir / source_file)
        Image.fromarray(off.mask).save(run_dir / off_file)
        Image.fromarray(on.mask).save(run_dir / on_file)
        off_candidates = _candidate_summary(
            off_set,
            stem=f"{stem}_off",
            run_dir=run_dir,
        )
        on_candidates = _candidate_summary(
            on_set,
            stem=f"{stem}_on",
            run_dir=run_dir,
        )
        indexed_agreement = [
            {
                "runtime_index": index,
                **_mask_comparison(
                    off_set.candidates[index].mask,
                    on_set.candidates[index].mask,
                ),
            }
            for index in range(min(len(off_set.candidates), len(on_set.candidates)))
        ]
        frame_results.append(
            {
                "frame": frame,
                "source_file": source_file,
                "off_mask_file": off_file,
                "on_mask_file": on_file,
                **_mask_comparison(off.mask, on.mask),
                "off_confidence": off.confidence,
                "on_confidence": on.confidence,
                "off_score_selected_index": off_set.score_selected_index,
                "on_score_selected_index": on_set.score_selected_index,
                "off_candidates": off_candidates,
                "on_candidates": on_candidates,
                "candidate_index_agreement": indexed_agreement,
                "decode_seconds": decode_seconds,
                "off_inference_seconds": off_seconds,
                "on_inference_seconds": on_seconds,
            }
        )
        rows.append((frame, image, off.mask, on.mask))
        candidate_rows.append((frame, image, off_set, on_set))
    contact_sheet = "contact_sheet.png"
    _save_contact_sheet(rows, run_dir / contact_sheet)
    candidate_contact_sheet = "candidate_contact_sheet.png"
    _save_candidate_contact_sheet(candidate_rows, run_dir / candidate_contact_sheet)
    payload = {
        "schema_version": 2,
        "status": "complete",
        "evaluation_scope": "diagnostic_only_no_human_ground_truth",
        "metric_note": (
            "IoU is agreement between OFF and ON masks, not accuracy against ground truth. "
            "Area and changed pixels are also diagnostic only. First inference per variant "
            "includes lazy model loading; fixed execution order is OFF then ON."
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": {
            "adapter": "sam2.1_hiera_image",
            "model_config": model_config,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "device": device,
            "sam2_version": off_adapter.provenance.adapter_version,
        },
        "source": {"path": str(source), "sha256": source_hash, "width": width, "height": height},
        "parameters": {
            "frames": ordered_frames,
            "points_pixels": [{"x": x, "y": y, "polarity": polarity} for x, y, polarity in points],
            "box_xyxy_pixels": box,
            "multimask_selection": "highest SAM2 score (adapter default)",
            "execution_order": ["postprocessing_off", "postprocessing_on"],
        },
        "frames": frame_results,
        "contact_sheet_file": contact_sheet,
        "candidate_contact_sheet_file": candidate_contact_sheet,
        "total_wall_seconds": perf_counter() - run_started,
    }
    (run_dir / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    incomplete_marker.unlink()
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Video or still image file")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local SAM 2 checkpoint")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Parent for a new unique run folder"
    )
    parser.add_argument(
        "--frames", type=int, nargs="+", required=True, help="Zero-based frame numbers"
    )
    parser.add_argument(
        "--point", type=_point, action="append", default=[], help="x,y[,polarity] pixels"
    )
    parser.add_argument("--box", type=_box, help="x0,y0,x1,y1 pixels")
    parser.add_argument("--device", default="cpu", help="SAM2 device (default: cpu)")
    parser.add_argument("--model-config", default=_DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    try:
        run_dir = run_comparison(
            source=args.input,
            checkpoint=args.checkpoint,
            output_dir=args.output_dir,
            frames=args.frames,
            points=args.point,
            box=args.box,
            device=args.device,
            model_config=args.model_config,
        )
    except (ValueError, OSError, MediaReadError) as exc:
        parser.error(str(exc))
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
