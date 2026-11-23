from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from nova_layer.benchmark_dataset import review_dataset_case
from nova_layer.benchmark_reference import INDEPENDENT_HUMAN_AUTHORED
from nova_layer.domain.models import BoundingRegion, CapabilityProvenance, GuidancePoint
from nova_layer.ports.capabilities import SegmentationCandidate, SegmentationCandidateSet
from nova_layer.ports.media import MediaInfo
from nova_layer.sam2_reference_comparison import PromptVariant, run_comparison


class ReferenceMediaReader:
    def __init__(self, *, fingerprint: str = "sha256:reviewed-media") -> None:
        self.fingerprint = fingerprint

    def inspect(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path,
            fingerprint=self.fingerprint,
            frame_count=2,
            frame_rate=24.0,
            width=5,
            height=4,
            time_base="1/24",
            pixel_format="rgb24",
        )

    def read_frame(self, path: Path, frame_number: int) -> NDArray[np.uint8]:
        del path, frame_number
        image = np.zeros((4, 5, 3), dtype=np.uint8)
        image[:, :, 1] = 64
        return image


class ReferenceMutatingMediaReader(ReferenceMediaReader):
    def __init__(self, reference_path: Path) -> None:
        super().__init__()
        self.reference_path = reference_path

    def inspect(self, path: Path) -> MediaInfo:
        replacement = np.zeros((4, 5), dtype=np.uint8)
        replacement[0, 0] = 255
        Image.fromarray(replacement).save(self.reference_path)
        return super().inspect(path)


class CandidateCapability:
    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.calls: list[tuple[tuple[GuidancePoint, ...], BoundingRegion | None]] = []
        self.fail_on_call = fail_on_call

    def predict_candidates(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        points: Sequence[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> SegmentationCandidateSet:
        del frame_number, width, height
        self.calls.append((tuple(points), bounding_region))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("injected inference failure")
        exact = np.zeros(image.shape[:2], dtype=np.uint8)
        exact[1:3, 1:3] = 255
        score_pick = exact.copy()
        score_pick[2, 2] = 0
        score_pick[0, 0] = 255
        empty = np.zeros_like(exact)
        provenance = CapabilityProvenance(
            capability="interactive_segmentation",
            adapter="test_candidates",
            adapter_version="1",
            model_identifier="fixture",
            device="cpu",
        )
        return SegmentationCandidateSet(
            candidates=(
                SegmentationCandidate(runtime_index=0, mask=score_pick, confidence=0.95),
                SegmentationCandidate(runtime_index=1, mask=exact, confidence=0.60),
                SegmentationCandidate(runtime_index=2, mask=empty, confidence=0.10),
            ),
            provenance=provenance,
            score_selected_index=0,
            score_selection_reason="highest_model_score",
        )


class CheckpointMutatingCapability(CandidateCapability):
    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        self.checkpoint = checkpoint

    def predict_candidates(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        points: Sequence[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> SegmentationCandidateSet:
        result = super().predict_candidates(
            frame_number=frame_number,
            image=image,
            width=width,
            height=height,
            points=points,
            bounding_region=bounding_region,
        )
        self.checkpoint.write_bytes(b"checkpoint changed during inference")
        return result


def _write_manifest(
    tmp_path: Path,
    *,
    case_id: str = "subject-a",
    reference: NDArray[np.uint8] | None = None,
    points: list[dict[str, object]] | None = None,
    bounding_region: dict[str, float] | None = None,
    without_bounding_region: bool = False,
) -> tuple[Path, Path]:
    media = tmp_path / f"{case_id}.mov"
    media.write_bytes(b"stable fake media bytes")
    reference_path = tmp_path / f"{case_id}.png"
    if reference is None:
        reference = np.zeros((4, 5), dtype=np.uint8)
        reference[1:3, 1:3] = 255
    Image.fromarray(reference).save(reference_path)
    if points is None:
        points = [
            {"x": 0.4, "y": 0.5, "polarity": "positive"},
            {"x": 0.9, "y": 0.1, "polarity": "negative"},
        ]
    if bounding_region is None and not without_bounding_region:
        bounding_region = {"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "suite": "qualified-reference-fixture",
                "cases": [
                    {
                        "id": case_id,
                        "media": media.name,
                        "source_media_fingerprint": "sha256:reviewed-media",
                        "frame": 1,
                        "ground_truth_mask": reference_path.name,
                        "points": points,
                        "bounding_region": bounding_region,
                        "minimum_iou": 0.8,
                        "annotation_source": "independent_test_annotation",
                        "annotation_status": "candidate",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    review_dataset_case(
        manifest,
        case_id,
        status="approved",
        reviewer="fixture-reviewer",
        notes="independent fixture reference",
        reference_authorship=INDEPENDENT_HUMAN_AUTHORED,
    )
    return manifest, media


def _checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "sam2.pt"
    checkpoint.write_bytes(b"stable fixture checkpoint")
    return checkpoint


def test_run_reports_every_candidate_prompt_and_reference_oracle(tmp_path: Path) -> None:
    manifest, _ = _write_manifest(tmp_path)
    capability = CandidateCapability()
    run_dir = run_comparison(
        manifest=manifest,
        checkpoint=_checkpoint(tmp_path),
        output_dir=tmp_path / "runs",
        variants=tuple(PromptVariant),
        capability=capability,
        media_reader=ReferenceMediaReader(),
    )

    assert not (run_dir / "INCOMPLETE.json").exists()
    report = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["status"] == "complete"
    assert "no_auto_selection" in report["evaluation_scope"]
    assert "post-hoc diagnostic oracle" in report["oracle_note"]
    assert report["binary_mask_contract"]["comparison_threshold"] == 127
    assert len(report["manifest"]["sha256"]) == 64
    assert len(report["checkpoint"]["sha256"]) == 64
    case = report["cases"][0]
    assert len(case["source"]["sha256"]) == 64
    assert len(case["source"]["decoded_frame_pixels_sha256"]) == 64
    assert len(case["reference"]["sha256"]) == 64
    assert case["reference"]["reviewed_sha256"] == case["reference"]["sha256"]
    assert len(case["reference"]["loaded_reference_pixels_sha256"]) == 64
    assert case["reference"]["authorship"] == INDEPENDENT_HUMAN_AUTHORED
    assert len(case["candidate_agreement_all_pairs"]) == 66
    assert (run_dir / case["contact_sheet_file"]).is_file()

    variants = {item["variant"]: item for item in case["variants"]}
    assert set(variants) == {item.value for item in PromptVariant}
    for variant in variants.values():
        assert variant["score_selected_index"] == 0
        assert variant["reference_best_index"] == 1
        assert variant["reference_best_label"] == "diagnostic_oracle_only_not_product_selection"
        assert variant["score_selected_metrics"]["iou"] == pytest.approx(0.6)
        assert variant["reference_best_metrics"] == {
            "iou": 1.0,
            "precision": 1.0,
            "recall": 1.0,
        }
        assert variant["selection_regret_iou"] > 0
        assert variant["candidates"][0]["score_selected"] is True
        assert variant["candidates"][1]["reference_best"] is True
        for candidate in variant["candidates"]:
            assert (run_dir / candidate["mask_file"]).is_file()
            assert (run_dir / candidate["overlay_file"]).is_file()

    manifest_call, positive_call, points_call, box_call = capability.calls
    assert len(manifest_call[0]) == 2 and manifest_call[1] is not None
    assert [point.polarity for point in positive_call[0]] == ["positive"]
    assert positive_call[1] is not None
    assert len(points_call[0]) == 2 and points_call[1] is None
    assert box_call[0] == () and box_call[1] is not None


@pytest.mark.parametrize("mode", ["fingerprint", "reference", "missing-case", "empty-prompt"])
def test_failed_preflight_creates_no_output(tmp_path: Path, mode: str) -> None:
    if mode == "reference":
        reference = np.zeros((4, 5), dtype=np.uint8)
        reference[1, 1] = 128
        manifest, _ = _write_manifest(tmp_path, reference=reference)
    elif mode == "empty-prompt":
        manifest, _ = _write_manifest(
            tmp_path,
            points=[{"x": 0.4, "y": 0.5, "polarity": "negative"}],
            without_bounding_region=True,
        )
    else:
        manifest, _ = _write_manifest(tmp_path)
    output = tmp_path / "runs"
    reader = ReferenceMediaReader(
        fingerprint="sha256:changed" if mode == "fingerprint" else "sha256:reviewed-media"
    )
    kwargs: dict[str, object] = {}
    if mode == "missing-case":
        kwargs["case_ids"] = ["not-present"]
    if mode == "empty-prompt":
        kwargs["variants"] = [PromptVariant.POSITIVE_ONLY]
    with pytest.raises(ValueError):
        run_comparison(
            manifest=manifest,
            checkpoint=_checkpoint(tmp_path),
            output_dir=output,
            capability=CandidateCapability(),
            media_reader=reader,
            **kwargs,  # type: ignore[arg-type]
        )
    assert not output.exists()


def test_output_rejects_lexical_and_resolved_nova_ancestors(tmp_path: Path) -> None:
    manifest, _ = _write_manifest(tmp_path)
    checkpoint = _checkpoint(tmp_path)
    package = tmp_path / "project.nova"
    package.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_package = outside / "linked"
    linked_package.symlink_to(package, target_is_directory=True)

    for output in (package / "diagnostics", linked_package / "diagnostics"):
        with pytest.raises(ValueError, match=r"\.nova"):
            run_comparison(
                manifest=manifest,
                checkpoint=checkpoint,
                output_dir=output,
                capability=CandidateCapability(),
                media_reader=ReferenceMediaReader(),
            )
        assert not output.exists()


def test_inference_failure_preserves_marker_without_final_report(tmp_path: Path) -> None:
    manifest, _ = _write_manifest(tmp_path)
    output = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="injected inference failure"):
        run_comparison(
            manifest=manifest,
            checkpoint=_checkpoint(tmp_path),
            output_dir=output,
            variants=(PromptVariant.MANIFEST, PromptVariant.POINTS_ONLY),
            capability=CandidateCapability(fail_on_call=2),
            media_reader=ReferenceMediaReader(),
        )

    runs = list(output.iterdir())
    assert len(runs) == 1
    assert (runs[0] / "INCOMPLETE.json").is_file()
    assert not (runs[0] / "comparison.json").exists()


def test_duplicate_case_selection_is_rejected_before_output(tmp_path: Path) -> None:
    manifest, _ = _write_manifest(tmp_path)
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match="unique"):
        run_comparison(
            manifest=manifest,
            checkpoint=_checkpoint(tmp_path),
            output_dir=output,
            case_ids=("subject-a", "subject-a"),
            capability=CandidateCapability(),
            media_reader=ReferenceMediaReader(),
        )
    assert not output.exists()


def test_reference_changed_after_strict_load_is_rejected_before_output(
    tmp_path: Path,
) -> None:
    manifest, _ = _write_manifest(tmp_path)
    reference_path = tmp_path / "subject-a.png"
    output = tmp_path / "runs"

    with pytest.raises(ValueError, match="changed after strict manifest loading"):
        run_comparison(
            manifest=manifest,
            checkpoint=_checkpoint(tmp_path),
            output_dir=output,
            capability=CandidateCapability(),
            media_reader=ReferenceMutatingMediaReader(reference_path),
        )

    assert not output.exists()


def test_checkpoint_change_preserves_incomplete_run_and_blocks_report(
    tmp_path: Path,
) -> None:
    manifest, _ = _write_manifest(tmp_path)
    checkpoint = _checkpoint(tmp_path)
    output = tmp_path / "runs"

    with pytest.raises(ValueError, match="checkpoint changed"):
        run_comparison(
            manifest=manifest,
            checkpoint=checkpoint,
            output_dir=output,
            capability=CheckpointMutatingCapability(checkpoint),
            media_reader=ReferenceMediaReader(),
        )

    runs = [item for item in output.iterdir() if not item.name.startswith(".")]
    assert len(runs) == 1
    assert (runs[0] / "INCOMPLETE.json").is_file()
    assert not (runs[0] / "comparison.json").exists()


def test_repeated_runs_are_unique_and_do_not_touch_nova_packages(tmp_path: Path) -> None:
    manifest, _ = _write_manifest(tmp_path)
    checkpoint = _checkpoint(tmp_path)
    package = tmp_path / "unrelated.nova"
    package.mkdir()
    sentinel = package / "sentinel.bin"
    sentinel.write_bytes(b"must remain unchanged")
    output = tmp_path / "runs"

    first = run_comparison(
        manifest=manifest,
        checkpoint=checkpoint,
        output_dir=output,
        capability=CandidateCapability(),
        media_reader=ReferenceMediaReader(),
    )
    second = run_comparison(
        manifest=manifest,
        checkpoint=checkpoint,
        output_dir=output,
        capability=CandidateCapability(),
        media_reader=ReferenceMediaReader(),
    )

    assert first != second
    assert sentinel.read_bytes() == b"must remain unchanged"
    assert list(package.iterdir()) == [sentinel]
    first_report = json.loads((first / "comparison.json").read_text(encoding="utf-8"))
    second_report = json.loads((second / "comparison.json").read_text(encoding="utf-8"))
    first_candidates = first_report["cases"][0]["variants"][0]["candidates"]
    second_candidates = second_report["cases"][0]["variants"][0]["candidates"]
    assert [item["mask_file_sha256"] for item in first_candidates] == [
        item["mask_file_sha256"] for item in second_candidates
    ]
