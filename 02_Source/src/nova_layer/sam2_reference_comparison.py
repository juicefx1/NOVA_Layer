"""Read-only SAM 2 candidate diagnostics against qualified benchmark references.

Run with ``python -m nova_layer.sam2_reference_comparison --help``.  This tool
does not open or mutate a NOVA project, choose a product mask, or enforce a
quality gate.  The reference-best candidate is a post-hoc diagnostic oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from nova_layer.adapters.capabilities.sam2_image import Sam2ImageSegmentationCapability
from nova_layer.adapters.media.pyav_reader import PyAvMediaReader
from nova_layer.app.processing_frames import compare_binary_masks
from nova_layer.domain.models import BoundingRegion, GuidancePoint
from nova_layer.ports.capabilities import SegmentationCandidateSet
from nova_layer.ports.media import MediaReader
from nova_layer.real_footage_benchmark import (
    BenchmarkCase,
    load_manifest,
    validate_quality_reference_case,
)

_DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
_MASK_THRESHOLD = 127
_CONTACT_COLUMNS = 4
_CONTACT_MAX_PANEL = (480, 270)


class PromptVariant(StrEnum):
    """Fixed prompt projections supported by the diagnostic."""

    MANIFEST = "manifest"
    POSITIVE_ONLY = "positive-only"
    POINTS_ONLY = "points-only"
    BOX_ONLY = "box-only"


class CandidateCapability(Protocol):
    def predict_candidates(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        points: Sequence[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> SegmentationCandidateSet: ...


@dataclass(frozen=True, slots=True)
class _Prompt:
    variant: PromptVariant
    points: tuple[GuidancePoint, ...]
    bounding_region: BoundingRegion | None


@dataclass(frozen=True, slots=True)
class _PreflightCase:
    case: BenchmarkCase
    safe_id: str
    image: NDArray[np.uint8]
    reference: NDArray[np.uint8]
    source_sha256: str
    source_frame_pixels_sha256: str
    reference_sha256: str
    reference_pixels_sha256: str
    actual_media_fingerprint: str
    prompts: tuple[_Prompt, ...]


@dataclass(frozen=True, slots=True)
class _EvaluatedCandidate:
    variant: PromptVariant
    runtime_index: int
    mask: NDArray[np.uint8]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_mask(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def _safe_case_id(case_id: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", case_id).strip("-")
    if not safe_id:
        raise ValueError(f"Case {case_id!r}: ID cannot form a safe artifact directory name.")
    return safe_id


def _has_nova_ancestor(path: Path) -> bool:
    return any(node.name.casefold().endswith(".nova") for node in (path, *path.parents))


def _validate_output_parent(output_parent: Path) -> Path:
    expanded = output_parent.expanduser()
    lexical = Path(os.path.abspath(os.fspath(expanded)))
    resolved = expanded.resolve(strict=False)
    if _has_nova_ancestor(lexical) or _has_nova_ancestor(resolved):
        raise ValueError("Diagnostic output must not be inside a .nova package.")
    if lexical.exists() and not lexical.is_dir():
        raise ValueError(f"Diagnostic output parent is not a directory: {lexical}")
    return lexical


def _normalize_variants(variants: Sequence[PromptVariant | str]) -> tuple[PromptVariant, ...]:
    if not variants:
        raise ValueError("At least one prompt variant is required.")
    try:
        normalized = tuple(PromptVariant(item) for item in variants)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in PromptVariant)
        raise ValueError(f"Unsupported prompt variant; expected one of: {allowed}.") from exc
    if len(set(normalized)) != len(normalized):
        raise ValueError("Prompt variants must be unique.")
    return normalized


def _prompt_for_case(case: BenchmarkCase, variant: PromptVariant) -> _Prompt:
    points = case.points
    region = case.bounding_region
    if variant is PromptVariant.POSITIVE_ONLY:
        points = tuple(point for point in points if point.polarity == "positive")
    elif variant is PromptVariant.POINTS_ONLY:
        region = None
    elif variant is PromptVariant.BOX_ONLY:
        points = ()
    if not points and region is None:
        raise ValueError(f"Case {case.case_id}: prompt variant {variant.value!r} has no guidance.")
    return _Prompt(variant=variant, points=points, bounding_region=region)


def _select_cases(
    cases: Sequence[BenchmarkCase], case_ids: Sequence[str] | None
) -> tuple[BenchmarkCase, ...]:
    if not cases:
        raise ValueError("Benchmark manifest contains no cases.")
    by_id: dict[str, BenchmarkCase] = {}
    for case in cases:
        if not case.case_id.strip():
            raise ValueError("Benchmark case IDs must be nonempty.")
        if case.case_id in by_id:
            raise ValueError(f"Benchmark manifest contains duplicate case ID: {case.case_id}")
        by_id[case.case_id] = case
    if case_ids is None:
        return tuple(cases)
    if not case_ids:
        raise ValueError("Selected case IDs must not be empty.")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Selected case IDs must be unique.")
    missing = [case_id for case_id in case_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"Selected case ID not found: {', '.join(missing)}")
    return tuple(by_id[case_id] for case_id in case_ids)


def _validate_reference_contract(case: BenchmarkCase) -> None:
    validate_quality_reference_case(case)


def _preflight(
    *,
    cases: Sequence[BenchmarkCase],
    case_ids: Sequence[str] | None,
    variants: tuple[PromptVariant, ...],
    checkpoint: Path,
    output_parent: Path,
    media_reader: MediaReader,
    mask_loader: Callable[[Path], NDArray[np.uint8]],
) -> tuple[Path, Path, tuple[_PreflightCase, ...]]:
    safe_output = _validate_output_parent(output_parent)
    resolved_checkpoint = checkpoint.expanduser().resolve()
    if not resolved_checkpoint.is_file():
        raise ValueError(f"SAM 2 checkpoint not found: {resolved_checkpoint}")
    selected = _select_cases(cases, case_ids)
    safe_ids: set[str] = set()
    prepared: list[_PreflightCase] = []
    for case in selected:
        _validate_reference_contract(case)
        safe_id = _safe_case_id(case.case_id)
        if safe_id in safe_ids:
            raise ValueError("Selected case IDs collide after artifact-name normalization.")
        safe_ids.add(safe_id)
        expected_fingerprint = case.source_media_fingerprint
        if expected_fingerprint is None or not expected_fingerprint.strip():
            raise ValueError(f"Case {case.case_id}: source-media fingerprint is missing.")
        source_hash_before = _sha256_file(case.media_path)
        media = media_reader.inspect(case.media_path)
        if not media.fingerprint.strip():
            raise ValueError(f"Case {case.case_id}: actual media fingerprint is empty.")
        if media.fingerprint != expected_fingerprint:
            raise ValueError(f"Case {case.case_id}: source-media fingerprint mismatch.")
        if media.width <= 0 or media.height <= 0 or media.frame_count <= 0:
            raise ValueError(f"Case {case.case_id}: source media dimensions/range are invalid.")
        if not 0 <= case.frame_number < media.frame_count:
            raise ValueError(f"Case {case.case_id}: frame is outside the source media range.")
        image = media_reader.read_frame(case.media_path, case.frame_number)
        if image.dtype != np.uint8 or image.shape != (media.height, media.width, 3):
            raise ValueError(
                f"Case {case.case_id}: decoded frame must be RGB uint8 matching media dimensions."
            )
        source_hash_after = _sha256_file(case.media_path)
        if source_hash_after != source_hash_before:
            raise ValueError(f"Case {case.case_id}: source media changed during preflight.")
        reference_hash_before = _sha256_file(case.ground_truth_path)
        if reference_hash_before != case.reference_mask_sha256:
            raise ValueError(
                f"Case {case.case_id}: reference mask changed after strict manifest loading."
            )
        reference = mask_loader(case.ground_truth_path)
        if reference.dtype != np.uint8 or reference.ndim != 2:
            raise ValueError(f"Case {case.case_id}: reference must be a grayscale uint8 mask.")
        if reference.shape != (media.height, media.width):
            raise ValueError(f"Case {case.case_id}: reference dimensions do not match the frame.")
        values = np.unique(reference)
        if not np.isin(values, np.asarray((0, 255), dtype=np.uint8)).all():
            raise ValueError(f"Case {case.case_id}: reference mask must contain only 0 and 255.")
        reference_hash_after = _sha256_file(case.ground_truth_path)
        if reference_hash_after != reference_hash_before:
            raise ValueError(f"Case {case.case_id}: reference mask changed during preflight.")
        image_snapshot = np.ascontiguousarray(image).copy()
        reference_snapshot = np.ascontiguousarray(reference).copy()
        prompts = tuple(_prompt_for_case(case, variant) for variant in variants)
        prepared.append(
            _PreflightCase(
                case=case,
                safe_id=safe_id,
                image=image_snapshot,
                reference=reference_snapshot,
                source_sha256=source_hash_after,
                source_frame_pixels_sha256=hashlib.sha256(image_snapshot.tobytes()).hexdigest(),
                reference_sha256=reference_hash_after,
                reference_pixels_sha256=hashlib.sha256(reference_snapshot.tobytes()).hexdigest(),
                actual_media_fingerprint=media.fingerprint,
                prompts=prompts,
            )
        )
    return safe_output, resolved_checkpoint, tuple(prepared)


def _binary_mask(mask: NDArray[np.uint8], shape: tuple[int, int]) -> NDArray[np.uint8]:
    array = np.asarray(mask)
    if array.dtype != np.uint8 or array.shape != shape:
        raise ValueError("SAM 2 candidate mask must be uint8 and match the source frame.")
    return np.where(array > _MASK_THRESHOLD, 255, 0).astype(np.uint8)


def _precision_recall(
    candidate: NDArray[np.uint8], reference: NDArray[np.uint8]
) -> tuple[float, float]:
    predicted = candidate > _MASK_THRESHOLD
    expected = reference > _MASK_THRESHOLD
    intersection = int(np.count_nonzero(predicted & expected))
    predicted_count = int(np.count_nonzero(predicted))
    expected_count = int(np.count_nonzero(expected))
    precision = intersection / predicted_count if predicted_count else float(expected_count == 0)
    recall = intersection / expected_count if expected_count else float(predicted_count == 0)
    return precision, recall


def _prompt_payload(prompt: _Prompt) -> dict[str, object]:
    return {
        "variant": prompt.variant.value,
        "points": [point.model_dump(mode="json") for point in prompt.points],
        "bounding_region": (
            prompt.bounding_region.model_dump(mode="json")
            if prompt.bounding_region is not None
            else None
        ),
    }


def _overlay(image: NDArray[np.uint8], mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
    result = image.astype(np.float32)
    selected = mask > _MASK_THRESHOLD
    result[selected] = result[selected] * 0.55 + np.asarray([255.0, 48.0, 96.0]) * 0.45
    return np.clip(result, 0, 255).astype(np.uint8)


def _save_png(array: NDArray[np.uint8], path: Path) -> None:
    Image.fromarray(array).save(path)


def _save_contact_sheet(panels: Sequence[tuple[str, NDArray[np.uint8]]], path: Path) -> None:
    if not panels:
        raise ValueError("Contact sheet requires at least one panel.")
    thumbnails: list[tuple[str, Image.Image]] = []
    for label, array in panels:
        image = Image.fromarray(array).convert("RGB")
        image.thumbnail(_CONTACT_MAX_PANEL, Image.Resampling.LANCZOS)
        thumbnails.append((label, image.copy()))
    cell_width = max(image.width for _, image in thumbnails)
    image_height = max(image.height for _, image in thumbnails)
    label_height = 36
    columns = min(_CONTACT_COLUMNS, len(thumbnails))
    rows = (len(thumbnails) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * (image_height + label_height)), "#222")
    draw = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(thumbnails):
        column = index % columns
        row = index // columns
        left = column * cell_width
        top = row * (image_height + label_height)
        draw.text((left + 5, top + 5), label, fill="white")
        sheet.paste(image, (left, top + label_height))
    sheet.save(path)


def _comparison_payload(a: NDArray[np.uint8], b: NDArray[np.uint8]) -> dict[str, object]:
    comparison = compare_binary_masks(a, b, threshold=_MASK_THRESHOLD)
    return {
        "identical": comparison.identical,
        "iou": comparison.iou,
        "changed_pixel_count": comparison.changed_pixel_count,
        "area_delta": comparison.area_delta,
        "bbox_delta": comparison.bbox_delta,
    }


def _all_pair_agreement(
    candidates: Sequence[_EvaluatedCandidate],
) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    for left_index, left in enumerate(candidates):
        for right in candidates[left_index + 1 :]:
            pairs.append(
                {
                    "left": {
                        "variant": left.variant.value,
                        "runtime_index": left.runtime_index,
                    },
                    "right": {
                        "variant": right.variant.value,
                        "runtime_index": right.runtime_index,
                    },
                    **_comparison_payload(left.mask, right.mask),
                }
            )
    return pairs


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_comparison(
    *,
    manifest: Path,
    checkpoint: Path,
    output_dir: Path,
    variants: Sequence[PromptVariant | str] = (PromptVariant.MANIFEST,),
    case_ids: Sequence[str] | None = None,
    device: str = "cpu",
    model_config: str = _DEFAULT_CONFIG,
    apply_postprocessing: bool = True,
    capability: CandidateCapability | None = None,
    media_reader: MediaReader | None = None,
    mask_loader: Callable[[Path], NDArray[np.uint8]] = _load_mask,
) -> Path:
    """Create one immutable diagnostic run after complete input preflight."""

    if not device.strip() or not model_config.strip():
        raise ValueError("Device and model config must be nonempty.")
    normalized_variants = _normalize_variants(variants)
    manifest_path = manifest.expanduser().resolve()
    # Deliberately use only the strict loader: no permissive parsing or review bypass.
    manifest_hash_before = _sha256_file(manifest_path)
    suite, loaded_cases = load_manifest(manifest_path)
    manifest_hash_after = _sha256_file(manifest_path)
    if manifest_hash_after != manifest_hash_before:
        raise ValueError("Benchmark manifest changed while it was being loaded.")
    reader = media_reader or PyAvMediaReader()
    safe_output, checkpoint_path, prepared = _preflight(
        cases=loaded_cases,
        case_ids=case_ids,
        variants=normalized_variants,
        checkpoint=checkpoint,
        output_parent=output_dir,
        media_reader=reader,
        mask_loader=mask_loader,
    )
    manifest_sha256 = manifest_hash_after
    checkpoint_sha256 = _sha256_file(checkpoint_path)

    safe_output.mkdir(parents=True, exist_ok=True)
    run_name = f"sam2_reference_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    run_dir = safe_output / run_name
    staging_run_dir = safe_output / f".{run_name}.{uuid4().hex}.staging"
    staging_run_dir.mkdir(exist_ok=False)
    _atomic_write_json(
        staging_run_dir / "INCOMPLETE.json",
        {
            "schema_version": 1,
            "status": "incomplete",
            "note": "Partial artifacts are not a completed diagnostic comparison.",
        },
    )
    os.replace(staging_run_dir, run_dir)
    marker = run_dir / "INCOMPLETE.json"

    active_capability: CandidateCapability = capability or Sam2ImageSegmentationCapability(
        checkpoint_path,
        model_config=model_config,
        device=device,
        apply_postprocessing=apply_postprocessing,
    )
    case_reports: list[dict[str, object]] = []
    for item in prepared:
        case_dir = run_dir / "cases" / item.safe_id
        case_dir.mkdir(parents=True)
        source_path = case_dir / "source.png"
        reference_path = case_dir / "reference.png"
        reference_overlay_path = case_dir / "reference_overlay.png"
        _save_png(item.image, source_path)
        _save_png(item.reference, reference_path)
        reference_overlay = _overlay(item.image, item.reference)
        _save_png(reference_overlay, reference_overlay_path)
        panels: list[tuple[str, NDArray[np.uint8]]] = [
            ("SOURCE", item.image),
            ("QUALIFIED REFERENCE", reference_overlay),
        ]
        variant_reports: list[dict[str, object]] = []
        evaluated: list[_EvaluatedCandidate] = []
        for prompt in item.prompts:
            candidate_set = active_capability.predict_candidates(
                frame_number=item.case.frame_number,
                image=item.image.copy(),
                width=item.image.shape[1],
                height=item.image.shape[0],
                points=prompt.points,
                bounding_region=prompt.bounding_region,
            )
            variant_dir = case_dir / prompt.variant.value
            variant_dir.mkdir()
            candidate_records: list[dict[str, object]] = []
            candidate_ious: list[float] = []
            for candidate in candidate_set.candidates:
                if not np.isfinite(candidate.confidence):
                    raise ValueError("SAM 2 candidate confidence must be finite.")
                mask = _binary_mask(candidate.mask, item.reference.shape)
                comparison = compare_binary_masks(mask, item.reference, threshold=_MASK_THRESHOLD)
                precision, recall = _precision_recall(mask, item.reference)
                candidate_ious.append(comparison.iou)
                mask_path = variant_dir / f"candidate_{candidate.runtime_index:02d}.png"
                overlay_path = variant_dir / f"candidate_{candidate.runtime_index:02d}_overlay.png"
                overlay = _overlay(item.image, mask)
                _save_png(mask, mask_path)
                _save_png(overlay, overlay_path)
                panels.append(
                    (
                        f"{prompt.variant.value} C{candidate.runtime_index} "
                        f"score={candidate.confidence:.4f}",
                        overlay,
                    )
                )
                evaluated.append(
                    _EvaluatedCandidate(
                        variant=prompt.variant,
                        runtime_index=candidate.runtime_index,
                        mask=mask,
                    )
                )
                area_pixels = int(np.count_nonzero(mask > _MASK_THRESHOLD))
                candidate_records.append(
                    {
                        "runtime_index": candidate.runtime_index,
                        "confidence": candidate.confidence,
                        "mask_file": mask_path.relative_to(run_dir).as_posix(),
                        "mask_file_sha256": _sha256_file(mask_path),
                        "overlay_file": overlay_path.relative_to(run_dir).as_posix(),
                        "iou": comparison.iou,
                        "precision": precision,
                        "recall": recall,
                        "area_pixels": area_pixels,
                        "area_fraction": area_pixels / mask.size,
                        "score_selected": (
                            candidate.runtime_index == candidate_set.score_selected_index
                        ),
                    }
                )
            reference_best_index = max(
                range(len(candidate_ious)), key=lambda index: candidate_ious[index]
            )
            score_selected_index = candidate_set.score_selected_index
            for record in candidate_records:
                record["reference_best"] = record["runtime_index"] == reference_best_index
            score_selected_record = candidate_records[score_selected_index]
            reference_best_record = candidate_records[reference_best_index]
            variant_reports.append(
                {
                    "variant": prompt.variant.value,
                    "prompt": _prompt_payload(prompt),
                    "provenance": candidate_set.provenance.model_dump(mode="json"),
                    "score_selected_index": score_selected_index,
                    "score_selection_reason": candidate_set.score_selection_reason,
                    "reference_best_index": reference_best_index,
                    "reference_best_label": "diagnostic_oracle_only_not_product_selection",
                    "score_selected_metrics": {
                        "iou": score_selected_record["iou"],
                        "precision": score_selected_record["precision"],
                        "recall": score_selected_record["recall"],
                    },
                    "reference_best_metrics": {
                        "iou": reference_best_record["iou"],
                        "precision": reference_best_record["precision"],
                        "recall": reference_best_record["recall"],
                    },
                    "selection_regret_iou": candidate_ious[reference_best_index]
                    - candidate_ious[score_selected_index],
                    "candidates": candidate_records,
                }
            )
        contact_sheet_path = case_dir / "contact_sheet.png"
        _save_contact_sheet(panels, contact_sheet_path)
        case_reports.append(
            {
                "case_id": item.case.case_id,
                "frame_number": item.case.frame_number,
                "source": {
                    "path": str(item.case.media_path),
                    "sha256": item.source_sha256,
                    "decoded_frame_pixels_sha256": item.source_frame_pixels_sha256,
                    "reviewed_fingerprint": item.case.source_media_fingerprint,
                    "actual_fingerprint": item.actual_media_fingerprint,
                    "width": item.image.shape[1],
                    "height": item.image.shape[0],
                    "artifact_file": source_path.relative_to(run_dir).as_posix(),
                },
                "reference": {
                    "path": str(item.case.ground_truth_path),
                    "sha256": item.reference_sha256,
                    "reviewed_sha256": item.case.reference_mask_sha256,
                    "loaded_reference_pixels_sha256": item.reference_pixels_sha256,
                    "authorship": item.case.reference_authorship,
                    "contract_sha256": item.case.reference_contract_sha256,
                    "review_sha256": item.case.review_sha256,
                    "width": item.reference.shape[1],
                    "height": item.reference.shape[0],
                    "artifact_file": reference_path.relative_to(run_dir).as_posix(),
                    "overlay_file": reference_overlay_path.relative_to(run_dir).as_posix(),
                },
                "variants": variant_reports,
                "candidate_agreement_all_pairs": _all_pair_agreement(evaluated),
                "contact_sheet_file": contact_sheet_path.relative_to(run_dir).as_posix(),
            }
        )

    report: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "evaluation_scope": "diagnostic_only_no_gates_no_auto_selection_no_project_mutation",
        "oracle_note": (
            "reference_best is a post-hoc diagnostic oracle and must not be used as an "
            "automatic product selection or project commit."
        ),
        "binary_mask_contract": {
            "dtype": "uint8",
            "qualified_reference_values": [0, 255],
            "foreground_rule": "value > 127",
            "comparison_function": "compare_binary_masks",
            "comparison_threshold": _MASK_THRESHOLD,
            "persisted_candidate_values": [0, 255],
        },
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "suite": suite,
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha256},
        "checkpoint": {"path": str(checkpoint_path), "sha256": checkpoint_sha256},
        "runtime": {
            "device": device,
            "model_config": model_config,
            "apply_postprocessing": apply_postprocessing,
        },
        "selected_case_ids": [item.case.case_id for item in prepared],
        "prompt_variants": [variant.value for variant in normalized_variants],
        "cases": case_reports,
    }
    checkpoint_sha256_after = _sha256_file(checkpoint_path)
    if checkpoint_sha256_after != checkpoint_sha256:
        raise ValueError("SAM 2 checkpoint changed while the diagnostic was running.")
    report_path = run_dir / "comparison.json"
    _atomic_write_json(report_path, report)
    marker.unlink()
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Strict approved benchmark manifest")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local SAM 2 checkpoint")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Parent for a unique diagnostic run"
    )
    parser.add_argument("--case-id", action="append", help="Case ID to include (repeatable)")
    parser.add_argument(
        "--variant",
        action="append",
        choices=[item.value for item in PromptVariant],
        help="Fixed prompt variant (repeatable; default: manifest)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-config", default=_DEFAULT_CONFIG)
    parser.add_argument("--no-postprocessing", action="store_true")
    args = parser.parse_args(argv)
    run_dir = run_comparison(
        manifest=args.manifest,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        variants=args.variant or (PromptVariant.MANIFEST,),
        case_ids=args.case_id,
        device=args.device,
        model_config=args.model_config,
        apply_postprocessing=not args.no_postprocessing,
    )
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
