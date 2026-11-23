import json
from pathlib import Path

import pytest

from nova_layer.adapters.persistence.external_write_lease import (
    ExternalWriteBusyError,
    external_write_lease_scope,
)
from nova_layer.benchmark_baseline import (
    activate_registered_baseline,
    audit_baseline_registry,
    promote_benchmark_baseline,
)
from nova_layer.benchmark_comparison import (
    compare_benchmark_reports,
    write_comparison_report,
)


def _report(path: Path, iou: float) -> None:
    path.write_text(
        json.dumps(
            {
                "suite": "Representative Shots",
                "runtime_mode": "sam2_mps",
                "summary": {"passed": True},
                "results": [{"case_id": "person", "iou": iou, "duration_seconds": 10.0}],
            }
        ),
        encoding="utf-8",
    )


def test_passing_candidate_is_promoted_as_immutable_baseline(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison = compare_benchmark_reports(baseline, candidate)
    comparison_json, _ = write_comparison_report(tmp_path / "comparison", comparison)

    promotion = promote_benchmark_baseline(
        candidate,
        comparison_json,
        tmp_path / "registry",
        label="sam2 tiny mps",
    )
    assert promotion.label == "sam2-tiny-mps"
    assert promotion.baseline_path.read_bytes() == candidate.read_bytes()
    registry = json.loads(promotion.registry_path.read_text(encoding="utf-8"))
    assert registry["active_baseline"]["report_sha256"] == promotion.report_sha256
    assert len(registry["history"]) == 1
    audit = audit_baseline_registry(tmp_path / "registry")
    assert audit.valid
    assert audit.checked_snapshots == 1
    assert (
        activate_registered_baseline(tmp_path / "registry", "sam2-tiny-mps")
        == promotion.baseline_path
    )
    activated_registry = json.loads(promotion.registry_path.read_text(encoding="utf-8"))
    assert len(activated_registry["activation_history"]) == 1

    with pytest.raises(ValueError, match="already exists"):
        promote_benchmark_baseline(
            candidate,
            comparison_json,
            tmp_path / "registry",
            label="sam2 tiny mps",
        )


def test_modified_candidate_cannot_reuse_regression_approval(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison = compare_benchmark_reports(baseline, candidate)
    comparison_json, _ = write_comparison_report(tmp_path / "comparison", comparison)
    _report(candidate, 0.70)

    with pytest.raises(ValueError, match="differs from the report approved"):
        promote_benchmark_baseline(
            candidate,
            comparison_json,
            tmp_path / "registry",
            label="tampered-candidate",
        )


def test_tampered_baseline_blocks_activation(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison = compare_benchmark_reports(baseline, candidate)
    comparison_json, _ = write_comparison_report(tmp_path / "comparison", comparison)
    promotion = promote_benchmark_baseline(
        candidate,
        comparison_json,
        tmp_path / "registry",
        label="approved-model",
    )
    promotion.baseline_path.write_text("tampered", encoding="utf-8")

    audit = audit_baseline_registry(tmp_path / "registry")
    assert not audit.valid
    assert "checksum mismatch" in audit.issues[0]
    with pytest.raises(ValueError, match="failed integrity audit"):
        activate_registered_baseline(tmp_path / "registry", "approved-model")
    with pytest.raises(ValueError, match="failed integrity audit"):
        promote_benchmark_baseline(
            candidate, comparison_json, tmp_path / "registry", label="next-model",
        )


def test_promotion_collision_preserves_foreign_baseline_and_registry(
    tmp_path: Path, monkeypatch,
) -> None:
    import nova_layer.benchmark_baseline as module

    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    original = module.publish_no_clobber
    foreign_path: list[Path] = []

    def collide(temporary: Path, destination: Path) -> None:
        destination.write_text("another writer", encoding="utf-8")
        foreign_path.append(destination)
        original(temporary, destination)

    monkeypatch.setattr(module, "publish_no_clobber", collide)
    with pytest.raises(FileExistsError):
        promote_benchmark_baseline(
            candidate, comparison_json, tmp_path / "registry", label="collision",
        )
    assert foreign_path[0].read_text(encoding="utf-8") == "another writer"
    assert not (tmp_path / "registry" / "baseline_registry.json").exists()


def test_promotion_failure_does_not_delete_baseline_replaced_by_another_writer(
    tmp_path: Path, monkeypatch,
) -> None:
    import nova_layer.benchmark_baseline as module

    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )

    def replace_foreign(_source: Path, _destination: Path) -> None:
        published = next((tmp_path / "registry" / "baselines").glob("*.json"))
        published.unlink()
        published.write_text("another writer", encoding="utf-8")
        raise OSError("registry publication failed")

    monkeypatch.setattr(module.os, "replace", replace_foreign)
    with pytest.raises(OSError, match="registry publication failed"):
        promote_benchmark_baseline(
            candidate, comparison_json, tmp_path / "registry", label="replaced",
        )
    published = next((tmp_path / "registry" / "baselines").glob("*.json"))
    assert published.read_text(encoding="utf-8") == "another writer"


def test_promotion_respects_registry_writer_lease(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    registry = tmp_path / "registry"
    registry.mkdir()
    with external_write_lease_scope(registry / "baseline_registry.json"):
        with pytest.raises(ExternalWriteBusyError):
            promote_benchmark_baseline(
                candidate, comparison_json, registry, label="busy",
            )
    assert not (registry / "baseline_registry.json").exists()


def test_promotion_rejects_changed_staging_bytes_before_publication(
    tmp_path: Path, monkeypatch,
) -> None:
    import nova_layer.benchmark_baseline as module

    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    original = module.copy2

    def corrupt_stage(source: Path, destination: Path) -> None:
        original(source, destination)
        destination.write_bytes(b"changed in transit")

    monkeypatch.setattr(module, "copy2", corrupt_stage)
    with pytest.raises(ValueError, match="changed while creating"):
        promote_benchmark_baseline(
            candidate, comparison_json, tmp_path / "registry", label="corrupt",
        )
    assert not list((tmp_path / "registry" / "baselines").glob("*.json"))
    assert not (tmp_path / "registry" / "baseline_registry.json").exists()


def test_promotion_rejects_candidate_changed_after_initial_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    original_read_bytes = Path.read_bytes

    def replace_after_read(path: Path) -> bytes:
        data = original_read_bytes(path)
        if path == candidate:
            _report(candidate, 0.70)
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)

    with pytest.raises(ValueError, match="changed while creating"):
        promote_benchmark_baseline(
            candidate, comparison_json, tmp_path / "registry", label="read-race",
        )
    assert not (tmp_path / "registry" / "baseline_registry.json").exists()


def test_postpublication_durability_error_preserves_auditable_baseline(
    tmp_path: Path, monkeypatch,
) -> None:
    import nova_layer.benchmark_baseline as module

    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    original = module.directory_durability_barrier
    calls = 0

    def fail_after_registry(directory: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("registry durability uncertain")
        original(directory)

    monkeypatch.setattr(module, "directory_durability_barrier", fail_after_registry)
    registry = tmp_path / "registry"
    with pytest.raises(OSError, match="durability uncertain"):
        promote_benchmark_baseline(candidate, comparison_json, registry, label="uncertain")
    assert audit_baseline_registry(registry).valid
    assert json.loads((registry / "baseline_registry.json").read_text())["history"]


def test_baseline_activation_respects_registry_writer_lease(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    registry = tmp_path / "registry"
    promote_benchmark_baseline(candidate, comparison_json, registry, label="safe")
    registry_path = registry / "baseline_registry.json"
    before = registry_path.read_bytes()
    with external_write_lease_scope(registry_path):
        with pytest.raises(ExternalWriteBusyError):
            activate_registered_baseline(registry, "safe")
    assert registry_path.read_bytes() == before


def test_registry_audit_rejects_snapshot_symlink_and_forged_active_entry(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _report(baseline, 0.90)
    _report(candidate, 0.91)
    comparison_json, _ = write_comparison_report(
        tmp_path / "comparison", compare_benchmark_reports(baseline, candidate),
    )
    registry = tmp_path / "registry"
    promotion = promote_benchmark_baseline(
        candidate, comparison_json, registry, label="approved",
    )
    registry_path = registry / "baseline_registry.json"
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    payload["active_baseline"] = {**payload["active_baseline"], "label": "forged"}
    registry_path.write_text(json.dumps(payload), encoding="utf-8")

    audit = audit_baseline_registry(registry)
    assert not audit.valid
    assert any("Active baseline" in issue for issue in audit.issues)
    with pytest.raises(ValueError, match="failed integrity audit"):
        activate_registered_baseline(registry, "approved")

    payload["active_baseline"] = payload["history"][0]
    registry_path.write_text(json.dumps(payload), encoding="utf-8")
    original = promotion.baseline_path.read_bytes()
    promotion.baseline_path.unlink()
    foreign = tmp_path / "foreign.json"
    foreign.write_bytes(original)
    promotion.baseline_path.symlink_to(foreign)

    audit = audit_baseline_registry(registry)
    assert not audit.valid
    assert any("symlink" in issue for issue in audit.issues)
    with pytest.raises(ValueError, match="failed integrity audit"):
        activate_registered_baseline(registry, "approved")


def test_registry_audit_rejects_snapshot_path_outside_baselines(tmp_path: Path) -> None:
    registry = tmp_path / "registry"
    registry.mkdir()
    forged = {"snapshot": "../candidate.json", "report_sha256": "a" * 64}
    (registry / "baseline_registry.json").write_text(
        json.dumps({
            "format_version": 1,
            "active_baseline": forged,
            "history": [forged],
        }),
        encoding="utf-8",
    )

    audit = audit_baseline_registry(registry)

    assert not audit.valid
    assert any("Invalid baseline snapshot path" in issue for issue in audit.issues)
