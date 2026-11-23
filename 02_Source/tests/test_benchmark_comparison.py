import json
from hashlib import sha256
from pathlib import Path

import pytest

from nova_layer.benchmark_comparison import (
    compare_benchmark_reports,
    write_comparison_report,
)


def _write_report(
    path: Path,
    results: list[tuple[str, float, float]],
    *,
    passed: bool = True,
    boundary_f1: dict[str, float] | None = None,
    boundary_tolerance_pixels: int = 2,
    reference_contract_sha256: str = "a" * 64,
    boundary_metric_version: str = "boundary_f1_square_tolerance_v1",
) -> None:
    path.write_text(
        json.dumps(
            {
                "suite": "Representative Shots",
                "summary": {"passed": passed},
                "results": [
                    {
                        "case_id": case_id,
                        "iou": iou,
                        "duration_seconds": duration,
                        "boundary_tolerance_pixels": boundary_tolerance_pixels,
                        "reference_contract_sha256": reference_contract_sha256,
                        "boundary_metric_version": boundary_metric_version,
                        **({"boundary_f1": boundary_f1[case_id]}
                           if boundary_f1 is not None and case_id in boundary_f1 else {}),
                    }
                    for case_id, iou, duration in results
                ],
            }
        ),
        encoding="utf-8",
    )


def test_benchmark_comparison_accepts_non_regressing_candidate(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.90, 10.0), ("hair", 0.85, 12.0)])
    _write_report(candidate, [("person", 0.91, 10.5), ("hair", 0.85, 12.5)])

    comparison = compare_benchmark_reports(baseline, candidate)
    assert comparison.passed
    assert comparison.shared_cases == 2
    assert comparison.mean_iou_delta > 0
    json_path, markdown_path = write_comparison_report(tmp_path / "reports", comparison)
    assert json.loads(json_path.read_text(encoding="utf-8"))["passed"]
    assert "Decision: **PASS**" in markdown_path.read_text(encoding="utf-8")


def test_benchmark_comparison_blocks_quality_latency_and_coverage_regressions(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.92, 10.0), ("hair", 0.88, 10.0)])
    _write_report(candidate, [("person", 0.85, 15.0)], passed=False)

    comparison = compare_benchmark_reports(baseline, candidate)
    assert not comparison.passed
    assert comparison.removed_cases == ("hair",)
    assert comparison.regressed_cases == ("person",)
    assert len(comparison.reasons) == 5


def test_benchmark_comparison_blocks_boundary_regression_even_when_iou_is_stable(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.9, 1.0), ("hair", 0.9, 1.0)],
                  boundary_f1={"person": 0.90, "hair": 0.80})
    _write_report(candidate, [("person", 0.9, 1.0), ("hair", 0.9, 1.0)],
                  boundary_f1={"person": 0.82, "hair": 0.80})
    comparison = compare_benchmark_reports(baseline, candidate)
    assert not comparison.passed
    assert comparison.regressed_cases == ()
    assert comparison.boundary_regressed_cases == ("person",)
    assert comparison.baseline_mean_boundary_f1 == pytest.approx(0.85)
    assert comparison.candidate_mean_boundary_f1 == pytest.approx(0.81)
    assert any("Mean boundary F1" in reason for reason in comparison.reasons)


def test_benchmark_comparison_rejects_missing_baseline_boundary_measurement(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.9, 1.0)], boundary_f1={"person": 0.8})
    _write_report(candidate, [("person", 0.9, 1.0)])
    comparison = compare_benchmark_reports(baseline, candidate)
    assert not comparison.passed
    assert comparison.missing_boundary_cases == ("person",)
    assert comparison.candidate_mean_boundary_f1 is None


def test_benchmark_comparison_rejects_different_boundary_contract_or_tolerance(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.9, 1.0)], boundary_f1={"person": 0.8})
    _write_report(
        candidate, [("person", 0.9, 1.0)], boundary_f1={"person": 0.9},
        boundary_tolerance_pixels=5,
    )
    comparison = compare_benchmark_reports(baseline, candidate)
    assert not comparison.passed
    assert comparison.incompatible_boundary_cases == ("person",)
    assert comparison.candidate_mean_boundary_f1 is None
    _write_report(
        candidate, [("person", 0.9, 1.0)], boundary_f1={"person": 0.9},
        reference_contract_sha256="b" * 64,
    )
    assert compare_benchmark_reports(
        baseline, candidate,
    ).incompatible_boundary_cases == ("person",)
    _write_report(
        candidate, [("person", 0.9, 1.0)], boundary_f1={"person": 0.9},
        boundary_metric_version="unknown_v2",
    )
    assert compare_benchmark_reports(
        baseline, candidate,
    ).incompatible_boundary_cases == ("person",)


def test_benchmark_comparison_blocks_changed_reference_for_iou_only_case(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.8, 1.0)])
    _write_report(
        candidate, [("person", 0.95, 1.0)],
        reference_contract_sha256="b" * 64,
    )

    comparison = compare_benchmark_reports(baseline, candidate)

    assert not comparison.passed
    assert comparison.incompatible_reference_cases == ("person",)
    assert comparison.incompatible_boundary_cases == ()
    assert any("Reviewed reference contract" in reason for reason in comparison.reasons)
    _, markdown = write_comparison_report(tmp_path / "reports", comparison)
    assert "Incompatible reference cases: person" in markdown.read_text(encoding="utf-8")


def test_benchmark_comparison_blocks_missing_candidate_reference_contract(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.8, 1.0)])
    _write_report(candidate, [("person", 0.95, 1.0)])
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    payload["results"][0].pop("reference_contract_sha256")
    candidate.write_text(json.dumps(payload), encoding="utf-8")

    comparison = compare_benchmark_reports(baseline, candidate)

    assert not comparison.passed
    assert comparison.incompatible_reference_cases == ("person",)


def test_benchmark_comparison_keeps_legacy_iou_only_baseline_usable(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.8, 1.0)])
    _write_report(candidate, [("person", 0.9, 1.0)])
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    payload["results"][0].pop("reference_contract_sha256")
    baseline.write_text(json.dumps(payload), encoding="utf-8")

    comparison = compare_benchmark_reports(baseline, candidate)

    assert comparison.passed
    assert comparison.incompatible_reference_cases == ()


def test_comparison_hashes_the_same_bytes_it_evaluated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write_report(baseline, [("person", 0.8, 1.0)])
    _write_report(candidate, [("person", 0.9, 1.0)])
    original_bytes = baseline.read_bytes()
    original_read_bytes = Path.read_bytes

    def replace_after_read(path: Path) -> bytes:
        data = original_read_bytes(path)
        if path == baseline:
            baseline.write_bytes(b"replaced after loading")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)

    comparison = compare_benchmark_reports(baseline, candidate)

    assert comparison.passed
    assert comparison.baseline_report_sha256 == sha256(original_bytes).hexdigest()
