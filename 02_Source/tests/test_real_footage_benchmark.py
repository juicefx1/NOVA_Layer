import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nova_layer.adapters.capabilities.mock import MockSegmentationCapability
from nova_layer.benchmark_dataset import review_dataset_case
from nova_layer.benchmark_reference import (
    INDEPENDENT_HUMAN_AUTHORED,
    MODEL_SEEDED_HUMAN_CORRECTED,
    MODEL_SEEDED_REVIEW_ONLY,
)
from nova_layer.benchmark_review_assets import generate_review_assets
from nova_layer.domain.models import GuidancePoint
from nova_layer.ports.media import MediaInfo
from nova_layer.real_footage_benchmark import (
    BenchmarkCase,
    SuiteGates,
    boundary_f1,
    evaluate_suite,
    load_manifest,
    load_suite_gates,
    run_benchmark,
    segmentation_metrics,
    write_report,
)


class BenchmarkMediaReader:
    def inspect(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path,
            fingerprint="benchmark",
            frame_count=3,
            frame_rate=24.0,
            width=8,
            height=6,
            time_base="1/24",
            pixel_format="rgb24",
        )

    def read_frame(self, path: Path, frame_number: int) -> np.ndarray:
        del path, frame_number
        return np.zeros((6, 8, 3), dtype=np.uint8)


def test_segmentation_metrics_handle_overlap_and_empty_masks() -> None:
    expected = np.array([[255, 255], [0, 0]], dtype=np.uint8)
    predicted = np.array([[255, 0], [255, 0]], dtype=np.uint8)
    assert segmentation_metrics(predicted, expected) == (1 / 3, 0.5, 0.5)
    empty = np.zeros((2, 2), dtype=np.uint8)
    assert segmentation_metrics(empty, empty) == (1.0, 1.0, 1.0)


def test_boundary_f1_distinguishes_exact_shifted_and_empty_edges() -> None:
    reference = np.zeros((12, 12), dtype=np.uint8)
    reference[3:8, 3:8] = 255
    shifted = np.zeros_like(reference)
    shifted[3:8, 4:9] = 255
    assert boundary_f1(reference, reference, tolerance_pixels=0) == 1.0
    assert boundary_f1(shifted, reference, tolerance_pixels=0) < 1.0
    assert boundary_f1(shifted, reference, tolerance_pixels=1) == 1.0
    empty = np.zeros_like(reference)
    assert boundary_f1(empty, empty) == 1.0
    assert boundary_f1(empty, reference) == 0.0
    with pytest.raises(ValueError, match="equally sized"):
        boundary_f1(empty[:3], reference)


def test_manifest_benchmark_and_reports_are_reproducible(tmp_path: Path) -> None:
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(
        json.dumps(
            {
                "suite": "Representative Shots",
                "gates": {
                    "minimum_mean_iou": 0.95,
                    "minimum_mean_boundary_f1": 0.9,
                    "minimum_pass_rate": 1.0,
                    "maximum_mean_duration_seconds": 10.0,
                },
                "cases": [
                    {
                        "id": "person-closeup",
                        "media": "person.mov",
                        "source_media_fingerprint": "benchmark",
                        "frame": 1,
                        "ground_truth_mask": "person.png",
                        "points": [{"x": 0.5, "y": 0.5, "polarity": "positive"}],
                        "minimum_iou": 0.9,
                        "boundary_tolerance_pixels": 1,
                        "minimum_boundary_f1": 0.9,
                        "annotation_source": "independent_test_annotation",
                        "annotation_status": "candidate",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="human QA approval is required"):
        load_manifest(manifest)
    suite, candidate_cases = load_manifest(manifest, for_visual_review=True)
    gates = load_suite_gates(manifest)
    assert suite == "Representative Shots"
    assert gates.minimum_mean_iou == 0.95
    assert gates.minimum_mean_boundary_f1 == 0.9
    assert candidate_cases[0].media_path == (tmp_path / "person.mov").resolve()

    capability = MockSegmentationCapability()
    frame = np.zeros((6, 8, 3), dtype=np.uint8)
    ground_truth = capability.predict(
        frame_number=1,
        image=frame,
        width=8,
        height=6,
        points=(GuidancePoint(x=0.5, y=0.5, polarity="positive"),),
        bounding_region=None,
    ).mask
    Image.fromarray(ground_truth).save(tmp_path / "person.png")
    unqualified = run_benchmark(
        candidate_cases,
        capability,
        media_reader=BenchmarkMediaReader(),
    )
    assert unqualified[0].status == "error"
    assert "approved quality reference" in str(unqualified[0].error)
    review_dataset_case(
        manifest,
        "person-closeup",
        status="approved",
        reviewer="Fixture Artist",
        reference_authorship=INDEPENDENT_HUMAN_AUTHORED,
    )
    suite, cases = load_manifest(manifest)
    results = run_benchmark(
        cases,
        capability,
        media_reader=BenchmarkMediaReader(),
    )
    assert len(results) == 1
    assert results[0].status == "passed"
    assert results[0].iou == 1.0
    assert results[0].boundary_f1 == 1.0
    assert results[0].boundary_tolerance_pixels == 1
    assert results[0].reference_contract_sha256 == cases[0].reference_contract_sha256
    assert results[0].boundary_metric_version == "boundary_f1_square_tolerance_v1"
    assert results[0].adapter == "deterministic_mock"

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"fixed-model-weights")
    json_path, markdown_path = write_report(
        tmp_path / "reports",
        suite,
        results,
        runtime_mode="test",
        runtime_message="deterministic adapter",
        gates=gates,
        checkpoint_path=checkpoint,
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["passed"]
    assert payload["summary"]["case_passed"] == 1
    assert payload["summary"]["mean_iou"] == 1.0
    assert payload["summary"]["mean_boundary_f1"] == 1.0
    assert payload["summary"]["boundary_case_count"] == 1
    assert payload["model_provenance"][0]["adapter"] == "deterministic_mock"
    assert len(payload["checkpoint"]["sha256"]) == 64
    assert "person-closeup" in markdown_path.read_text(encoding="utf-8")
    assert "Boundary F1" in markdown_path.read_text(encoding="utf-8")
    assert not evaluate_suite(
        results,
        SuiteGates(maximum_mean_duration_seconds=0.000000001),
    ).passed
    missing_boundary = evaluate_suite(
        (replace(results[0], boundary_f1=None),),
        SuiteGates(minimum_mean_boundary_f1=0.9),
    )
    assert not missing_boundary.passed
    assert missing_boundary.mean_boundary_f1 is None

    review_index = generate_review_assets(
        candidate_cases,
        tmp_path / "review_assets",
        media_reader=BenchmarkMediaReader(),
        mask_loader=lambda path: ground_truth,
    )
    assert review_index.is_file()
    review_html = review_index.read_text(encoding="utf-8")
    assert "person-closeup" in review_html
    assert "Reference candidate overlay" in review_html
    assert "Reference candidate mask" in review_html
    assert "Ground Truth" not in review_html
    assert (review_index.parent / "person-closeup_overlay.png").is_file()
    changed_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    changed_manifest["cases"][0]["boundary_tolerance_pixels"] = 3
    manifest.write_text(json.dumps(changed_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="reference contract changed"):
        load_manifest(manifest)


def test_review_assets_label_only_approved_reference_as_ground_truth(tmp_path: Path) -> None:
    case = BenchmarkCase(
        case_id="approved-person",
        media_path=tmp_path / "source.mov",
        frame_number=0,
        ground_truth_path=tmp_path / "mask.png",
        points=(GuidancePoint(x=0.5, y=0.5, polarity="positive"),),
        bounding_region=None,
        minimum_iou=0.8,
        annotation_status="approved",
        source_media_fingerprint="benchmark",
        reference_authorship=INDEPENDENT_HUMAN_AUTHORED,
    )

    review_index = generate_review_assets(
        (case,),
        tmp_path / "approved_review_assets",
        media_reader=BenchmarkMediaReader(),
        mask_loader=lambda path: np.zeros((6, 8), dtype=np.uint8),
    )

    review_html = review_index.read_text(encoding="utf-8")
    assert "Approved benchmark reference overlay" in review_html
    assert "Approved benchmark reference mask" in review_html


def test_benchmark_records_case_errors_without_stopping_suite(tmp_path: Path) -> None:
    case = BenchmarkCase(
        case_id="bad-frame",
        media_path=tmp_path / "source.mov",
        frame_number=9,
        ground_truth_path=tmp_path / "mask.png",
        points=(GuidancePoint(x=0.5, y=0.5, polarity="positive"),),
        bounding_region=None,
        minimum_iou=0.8,
        annotation_status="approved",
        source_media_fingerprint="benchmark",
        reference_authorship=INDEPENDENT_HUMAN_AUTHORED,
        reference_contract_sha256="1" * 64,
        review_sha256="2" * 64,
        reference_mask_sha256="3" * 64,
    )
    result = run_benchmark(
        (case,),
        MockSegmentationCapability(),
        media_reader=BenchmarkMediaReader(),
    )[0]
    assert result.status == "error"
    assert result.error == "Frame number is outside the source media range."

    changed_media_case = BenchmarkCase(
        case_id="changed-media",
        media_path=tmp_path / "source.mov",
        frame_number=1,
        ground_truth_path=tmp_path / "mask.png",
        points=(GuidancePoint(x=0.5, y=0.5, polarity="positive"),),
        bounding_region=None,
        minimum_iou=0.8,
        annotation_status="approved",
        source_media_fingerprint="different-fingerprint",
        reference_authorship=INDEPENDENT_HUMAN_AUTHORED,
        reference_contract_sha256="1" * 64,
        review_sha256="2" * 64,
        reference_mask_sha256="3" * 64,
    )
    changed_media_result = run_benchmark(
        (changed_media_case,),
        MockSegmentationCapability(),
        media_reader=BenchmarkMediaReader(),
    )[0]
    assert changed_media_result.status == "error"
    assert changed_media_result.error == (
        "Source media fingerprint differs from the reviewed dataset case."
    )


def test_approved_ground_truth_is_checksum_locked(tmp_path: Path) -> None:
    mask_path = tmp_path / "mask.png"
    mask_path.write_bytes(b"reviewed-mask")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "locked-mask",
                        "media": "source.mov",
                        "source_media_fingerprint": "benchmark",
                        "frame": 0,
                        "ground_truth_mask": "mask.png",
                        "points": [{"x": 0.5, "y": 0.5, "polarity": "positive"}],
                        "minimum_iou": 0.8,
                        "annotation_source": "human_edge_pass",
                        "annotation_status": "candidate",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    review_dataset_case(
        manifest_path,
        "locked-mask",
        status="approved",
        reviewer="QA Artist",
        reference_authorship=MODEL_SEEDED_HUMAN_CORRECTED,
    )
    _, cases = load_manifest(manifest_path)
    assert cases[0].annotation_status == "approved"

    mask_path.write_bytes(b"modified-after-review")
    with pytest.raises(ValueError, match="changed after human QA approval"):
        load_manifest(manifest_path)
    review_dataset_case(
        manifest_path,
        "locked-mask",
        status="rejected",
        reviewer="QA Artist",
        notes="Revision needs another edge pass.",
    )
    with pytest.raises(ValueError, match="human QA approval is required"):
        load_manifest(manifest_path)
    review_dataset_case(
        manifest_path,
        "locked-mask",
        status="approved",
        reviewer="Senior QA Artist",
        notes="Revised mask approved.",
        reference_authorship=MODEL_SEEDED_HUMAN_CORRECTED,
    )
    _, revised_cases = load_manifest(manifest_path)
    assert revised_cases[0].annotation_status == "approved"
    revised_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    history = revised_manifest["cases"][0]["review_history"]
    assert [item["status"] for item in history] == ["approved", "rejected", "approved"]
    assert history[1]["previous_review_sha256"] == history[0]["review_sha256"]
    history[0]["notes"] = "tampered historical decision"
    manifest_path.write_text(json.dumps(revised_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Review history checksum mismatch"):
        load_manifest(manifest_path)


def _write_reviewable_case(tmp_path: Path, *, fingerprint: str = "benchmark") -> Path:
    (tmp_path / "mask.png").write_bytes(b"reviewed-mask")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "suite": "Reference contract tests",
                "cases": [
                    {
                        "id": "contract-case",
                        "media": "source.mov",
                        "source_media_fingerprint": fingerprint,
                        "frame": 0,
                        "ground_truth_mask": "mask.png",
                        "points": [{"x": 0.25, "y": 0.75, "polarity": "positive"}],
                        "bounding_region": {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6},
                        "minimum_iou": 0.85,
                        "annotation_source": "human_refined_model_seed",
                        "annotation_status": "candidate",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_human_corrected_reference_records_and_loads_contract_provenance(
    tmp_path: Path,
) -> None:
    manifest_path = _write_reviewable_case(tmp_path)
    review_dataset_case(
        manifest_path,
        "contract-case",
        status="approved",
        reviewer="QA Artist",
        notes="Model seed was fully edge-corrected by hand.",
        reference_authorship=MODEL_SEEDED_HUMAN_CORRECTED,
    )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = payload["cases"][0]
    active_review = raw["review"]
    latest_history = raw["review_history"][-1]
    assert raw["reference_authorship"] == MODEL_SEEDED_HUMAN_CORRECTED
    assert active_review["reference_authorship"] == MODEL_SEEDED_HUMAN_CORRECTED
    assert latest_history["reference_authorship"] == MODEL_SEEDED_HUMAN_CORRECTED
    assert len(raw["reference_contract_sha256"]) == 64
    assert active_review["reference_contract_sha256"] == raw["reference_contract_sha256"]
    assert latest_history["reference_contract_sha256"] == raw["reference_contract_sha256"]

    _, cases = load_manifest(manifest_path)
    assert cases[0].reference_authorship == MODEL_SEEDED_HUMAN_CORRECTED
    assert cases[0].reference_contract_sha256 == raw["reference_contract_sha256"]
    assert cases[0].review_sha256 == active_review["review_sha256"]
    assert cases[0].reference_mask_sha256 == active_review["ground_truth_sha256"]


def test_approval_requires_explicit_authorship_and_nonempty_fingerprint(tmp_path: Path) -> None:
    manifest_path = _write_reviewable_case(tmp_path)
    with pytest.raises(ValueError, match="Reference authorship is required"):
        review_dataset_case(
            manifest_path,
            "contract-case",
            status="approved",
            reviewer="QA Artist",
        )

    missing_fingerprint_path = tmp_path / "missing-fingerprint"
    missing_fingerprint_path.mkdir()
    manifest_path = _write_reviewable_case(missing_fingerprint_path, fingerprint="")
    with pytest.raises(ValueError, match="nonempty source_media_fingerprint"):
        review_dataset_case(
            manifest_path,
            "contract-case",
            status="approved",
            reviewer="QA Artist",
            reference_authorship=INDEPENDENT_HUMAN_AUTHORED,
        )


def test_review_only_reference_is_visual_reviewable_but_not_official_quality(
    tmp_path: Path,
) -> None:
    manifest_path = _write_reviewable_case(tmp_path)
    review_dataset_case(
        manifest_path,
        "contract-case",
        status="approved",
        reviewer="QA Artist",
        reference_authorship=MODEL_SEEDED_REVIEW_ONLY,
    )

    with pytest.raises(ValueError, match="review-only"):
        load_manifest(manifest_path)
    _, cases = load_manifest(manifest_path, for_visual_review=True)
    assert cases[0].reference_authorship == MODEL_SEEDED_REVIEW_ONLY

    review_index = generate_review_assets(
        cases,
        tmp_path / "review_only_assets",
        media_reader=BenchmarkMediaReader(),
        mask_loader=lambda path: np.zeros((6, 8), dtype=np.uint8),
    )
    assert "Review-only reference overlay" in review_index.read_text(encoding="utf-8")
    assert "Approved benchmark reference overlay" not in review_index.read_text(encoding="utf-8")


def test_visual_review_loads_legacy_approved_reference_without_declaring_quality(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "legacy.json"
    manifest_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "legacy-approved",
                        "media": "source.mov",
                        "frame": 0,
                        "ground_truth_mask": "mask.png",
                        "points": [{"x": 0.5, "y": 0.5, "polarity": "positive"}],
                        "annotation_status": "approved",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no reference authorship"):
        load_manifest(manifest_path)
    _, cases = load_manifest(manifest_path, for_visual_review=True)
    assert cases[0].reference_authorship is None
    assert cases[0].reference_contract_sha256 is None
    assert cases[0].review_sha256 is None


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (
            lambda case: case["points"][0].update({"x": 0.5}),
            "reference contract changed",
        ),
        (lambda case: case.update({"frame": 1}), "reference contract changed"),
        (
            lambda case: case.update({"annotation_source": "automatic_model_output"}),
            "reference contract changed",
        ),
        (
            lambda case: case.update({"reference_authorship": INDEPENDENT_HUMAN_AUTHORED}),
            "reference authorship changed",
        ),
        (
            lambda case: case.update({"reference_contract_sha256": "0" * 64}),
            "active reference contract differs",
        ),
    ],
)
def test_reference_contract_rejects_manifest_tampering(
    tmp_path: Path,
    mutate: object,
    error: str,
) -> None:
    manifest_path = _write_reviewable_case(tmp_path)
    review_dataset_case(
        manifest_path,
        "contract-case",
        status="approved",
        reviewer="QA Artist",
        reference_authorship=MODEL_SEEDED_HUMAN_CORRECTED,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered = deepcopy(payload)
    mutate(tampered["cases"][0])  # type: ignore[operator]
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_manifest(manifest_path)
