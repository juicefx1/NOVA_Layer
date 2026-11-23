from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from nova_layer.adapters.persistence.directory_lease import ACTIVE_DIRECTORY_LOCK_NAME
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.project_migrations import (
    CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION,
    OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION,
    SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS,
    ObjectWorkflowMigrationError,
    ObjectWorkflowMigrationRegistry,
    UnsupportedObjectWorkflowSchemaError,
)
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import ProjectStoreError


def _legacy_generation_manifest() -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "id": "10000000-0000-0000-0000-000000000001",
        "name": "Pre-generation Schema 2.0",
        "created_at": "2025-01-01T00:00:00Z",
        "updated_at": "2025-01-01T00:00:00Z",
        "candidate_sets": [
            {
                "id": "20000000-0000-0000-0000-000000000001",
                "created_at": "2025-01-01T00:00:01Z",
                "artist_intent_revision": 1,
                "intent_id": "30000000-0000-0000-0000-000000000001",
                "source_image_id": "40000000-0000-0000-0000-000000000001",
                "provider_id": "legacy-provider",
                "provider_version": "1.0",
                "candidates": [
                    {
                        "id": "50000000-0000-0000-0000-000000000001",
                        "confidence": 0.75,
                        "mask_relative_path": "assets/masks/candidate.png",
                        "preview_relative_path": "assets/masks/candidate-preview.png",
                    }
                ],
                "active_candidate_id": "50000000-0000-0000-0000-000000000001",
                "operation_id": "60000000-0000-0000-0000-000000000001",
            }
        ],
        "active_candidate_set_id": "20000000-0000-0000-0000-000000000001",
    }


def _write_candidate_package(package: Path, manifest: dict[str, Any]) -> bytes:
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    (package / "assets" / "masks").mkdir(parents=True)
    (package / "manifest.json").write_bytes(manifest_bytes)
    (package / "assets" / "masks" / "candidate.png").write_bytes(b"mask-bytes")
    (package / "assets" / "masks" / "candidate-preview.png").write_bytes(
        b"preview-bytes"
    )
    return manifest_bytes


def test_current_schema_migration_is_an_input_preserving_deep_copy() -> None:
    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "nested": {"values": [1, 2]},
    }
    before = deepcopy(manifest)

    result = ObjectWorkflowMigrationRegistry().migrate(manifest)
    result.manifest["nested"]["values"].append(3)

    assert CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION == "2.0"
    assert OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION == "2.0"
    assert SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS == frozenset({"2.0"})
    assert result.original_version == "2.0"
    assert result.final_version == "2.0"
    assert result.applied_steps == ()
    assert manifest == before


@pytest.mark.parametrize("version", ("0.9", "1.0", "1.1", "1.9"))
def test_phase_one_schema_has_no_implicit_object_workflow_migration(
    version: str,
) -> None:
    with pytest.raises(UnsupportedObjectWorkflowSchemaError, match="main-project"):
        ObjectWorkflowMigrationRegistry().migrate(
            {"schema_version": version, "name": "Main project"}
        )


def test_registered_transition_cannot_cross_the_phase_one_bounded_context() -> None:
    def forbidden_transition(manifest: dict[str, Any]) -> dict[str, Any]:
        manifest["schema_version"] = "2.0"
        return manifest

    with pytest.raises(ObjectWorkflowMigrationError, match="main-project"):
        ObjectWorkflowMigrationRegistry(
            transitions={"0.9": ("2.0", forbidden_transition)},
            supported_versions=frozenset({"0.9", "2.0"}),
        )


@pytest.mark.parametrize(
    ("label", "version"),
    (
        ("missing", None),
        ("null", None),
        ("integer", 2),
        ("boolean", True),
        ("list", [2, 0]),
        ("object", {"major": 2}),
        ("short", "2"),
        ("nonnumeric", "2.x"),
        ("whitespace", " 2.0 "),
    ),
)
def test_schema_version_is_never_coerced(
    label: str,
    version: object,
) -> None:
    manifest: dict[str, Any] = {"name": "Malformed"}
    if label != "missing":
        manifest["schema_version"] = version

    with pytest.raises(UnsupportedObjectWorkflowSchemaError):
        ObjectWorkflowMigrationRegistry().migrate(manifest)


def test_pathologically_long_schema_version_is_reported_as_unsupported() -> None:
    version = f"{'9' * 5000}.0"

    with pytest.raises(UnsupportedObjectWorkflowSchemaError):
        ObjectWorkflowMigrationRegistry().migrate(
            {"schema_version": version, "name": "Oversized"}
        )


@pytest.mark.parametrize("version", ("2.1", "3.0", "10.0"))
def test_future_schema_requires_a_newer_application(version: str) -> None:
    with pytest.raises(UnsupportedObjectWorkflowSchemaError, match="newer NOVA Layer"):
        ObjectWorkflowMigrationRegistry().migrate(
            {"schema_version": version, "name": "Future"}
        )


def test_registered_transition_is_ordered_and_does_not_mutate_input() -> None:
    original: dict[str, Any] = {
        "schema_version": "2.0",
        "name": "Authorized legacy fixture",
        "nested": {"values": ["keep"]},
    }
    before = deepcopy(original)

    def migrate_2_0_to_2_1(manifest: dict[str, Any]) -> dict[str, Any]:
        manifest["schema_version"] = "2.1"
        manifest["nested"]["values"].append("migrated")
        return manifest

    def migrate_2_1_to_2_2(manifest: dict[str, Any]) -> dict[str, Any]:
        manifest["schema_version"] = "2.2"
        manifest["nested"]["values"].append("migrated-again")
        return manifest

    registry = ObjectWorkflowMigrationRegistry(
        transitions={
            "2.0": ("2.1", migrate_2_0_to_2_1),
            "2.1": ("2.2", migrate_2_1_to_2_2),
        },
        current_version="2.2",
        supported_versions=frozenset({"2.0", "2.1", "2.2"}),
    )

    result = registry.migrate(original)

    assert original == before
    assert result.applied_steps == ("2.0 → 2.1", "2.1 → 2.2")
    assert result.manifest["nested"]["values"] == [
        "keep",
        "migrated",
        "migrated-again",
    ]


@pytest.mark.parametrize("produced_version", ("2.0", "2.2", None))
def test_registered_transition_must_produce_its_declared_current_version(
    produced_version: str | None,
) -> None:
    def invalid_transition(manifest: dict[str, Any]) -> dict[str, Any]:
        manifest["schema_version"] = produced_version
        return manifest

    registry = ObjectWorkflowMigrationRegistry(
        transitions={"2.0": ("2.1", invalid_transition)},
        current_version="2.1",
        supported_versions=frozenset({"2.0", "2.1"}),
    )

    with pytest.raises(ObjectWorkflowMigrationError):
        registry.migrate({"schema_version": "2.0", "name": "Invalid step"})


@pytest.mark.parametrize("next_version", ("2.0", "2.2"))
def test_registered_transition_must_move_forward_to_a_supported_version(
    next_version: str,
) -> None:
    registry = ObjectWorkflowMigrationRegistry(
        transitions={"2.0": (next_version, lambda manifest: manifest)},
        current_version="2.1",
        supported_versions=frozenset({"2.0", "2.1", "2.2"}),
    )

    with pytest.raises(ObjectWorkflowMigrationError, match="invalid.*transition"):
        registry.migrate({"schema_version": "2.0", "name": "Invalid edge"})


@pytest.mark.parametrize("source", ("canonical", "backup"))
def test_store_preserves_package_when_registered_migration_mutates_then_fails(
    tmp_path: Path,
    source: str,
) -> None:
    package = tmp_path / "migration-failure.nova"
    candidate = package if source == "canonical" else package.with_name(
        f"{package.name}.backup"
    )
    manifest = _legacy_generation_manifest()
    manifest_bytes = _write_candidate_package(candidate, manifest)

    def failing_transition(raw: dict[str, Any]) -> dict[str, Any]:
        raw["candidate_sets"][0]["provider_id"] = "mutated"
        raise RuntimeError("injected migration failure")

    store = JsonProjectStore(
        migration_registry=ObjectWorkflowMigrationRegistry(
            transitions={"2.0": ("2.1", failing_transition)},
            current_version="2.1",
            supported_versions=frozenset({"2.0", "2.1"}),
        )
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert "injected migration failure" in raised.value.message
    assert (candidate / "manifest.json").read_bytes() == manifest_bytes
    assert (candidate / "assets/masks/candidate.png").read_bytes() == b"mask-bytes"
    assert not (candidate / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    if source == "backup":
        assert not package.exists()


@pytest.mark.parametrize(
    ("label", "version"),
    (
        ("missing", None),
        ("phase-one", "1.0"),
        ("malformed", "2.x"),
        ("future", "2.1"),
        ("oversized", f"{'9' * 5000}.0"),
    ),
    ids=("missing", "phase-one", "malformed", "future", "oversized"),
)
def test_unsupported_backup_is_preserved_without_starting_recovery(
    tmp_path: Path,
    label: str,
    version: object,
) -> None:
    package = tmp_path / f"{label}.nova"
    backup = package.with_name(f"{package.name}.backup")
    backup.mkdir()
    manifest: dict[str, Any] = {"name": "Preserve unsupported backup"}
    if label != "missing":
        manifest["schema_version"] = version
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest_path = backup / "manifest.json"
    manifest_path.write_bytes(manifest_bytes)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "UNSUPPORTED_SCHEMA"
    assert not os.path.lexists(package)
    assert manifest_path.read_bytes() == manifest_bytes
    assert not (backup / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


@pytest.mark.parametrize(
    ("scope", "field"),
    (
        ("project", "id"),
        ("project", "created_at"),
        ("project", "updated_at"),
        ("candidate_set", "id"),
        ("candidate_set", "created_at"),
        ("candidate", "id"),
    ),
)
def test_store_keeps_documented_optional_defaults_loadable(
    tmp_path: Path,
    scope: str,
    field: str,
) -> None:
    manifest = _legacy_generation_manifest()
    if scope == "project":
        manifest.pop(field)
    elif scope == "candidate_set":
        manifest["candidate_sets"][0].pop(field)
    else:
        manifest["candidate_sets"][0]["candidates"][0].pop(field)
        manifest["candidate_sets"][0]["active_candidate_id"] = None
    package = tmp_path / f"missing-{scope}-{field}.nova"
    _write_candidate_package(package, manifest)

    project, assets = JsonProjectStore().load(package)

    assert project.schema_version == "2.0"
    assert len(project.generation_records) == 1
    assert assets["assets/masks/candidate.png"] == b"mask-bytes"


def test_minimal_schema_2_0_document_keeps_model_defaults_loadable(
    tmp_path: Path,
) -> None:
    package = tmp_path / "minimal.nova"
    package.mkdir()
    (package / "manifest.json").write_text(
        json.dumps({"schema_version": "2.0", "name": "Minimal"}),
        encoding="utf-8",
    )

    project, assets = JsonProjectStore().load(package)

    assert project.name == "Minimal"
    assert project.schema_version == "2.0"
    assert project.generation_records == []
    assert assets == {}


def test_missing_legacy_candidate_anchors_produce_stable_generation_history(
    tmp_path: Path,
) -> None:
    package = tmp_path / "defaulted-legacy-generation.nova"
    manifest = _legacy_generation_manifest()
    manifest.pop("id")
    manifest.pop("created_at")
    manifest.pop("updated_at")
    candidate_set = manifest["candidate_sets"][0]
    candidate_set.pop("id")
    candidate_set.pop("created_at")
    candidate_set["candidates"][0].pop("id")
    candidate_set["active_candidate_id"] = None
    manifest["active_candidate_set_id"] = None
    _write_candidate_package(package, manifest)

    first, _first_assets = JsonProjectStore().load(package)
    second, _second_assets = JsonProjectStore().load(package)

    assert first.candidate_sets[0].id == second.candidate_sets[0].id
    assert (
        first.generation_records[0].model_dump(mode="json")
        == second.generation_records[0].model_dump(mode="json")
    )
    assert first.generation_records[0].created_at.isoformat() == (
        "1970-01-01T00:00:00+00:00"
    )


def test_writer_schema_matches_registry_write_version(tmp_path: Path) -> None:
    package = tmp_path / "writer-version.nova"

    JsonProjectStore().save(Project(name="Writer version"), package, {})

    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION


def test_generation_reconstruction_conflict_is_reported_as_load_failed(
    tmp_path: Path,
) -> None:
    manifest = _legacy_generation_manifest()
    first_set = manifest["candidate_sets"][0]
    first_set["generation_id"] = "70000000-0000-0000-0000-000000000001"
    second_set = deepcopy(first_set)
    second_set["id"] = "20000000-0000-0000-0000-000000000002"
    second_set["operation_id"] = "60000000-0000-0000-0000-000000000002"
    second_set["candidates"][0]["id"] = "50000000-0000-0000-0000-000000000002"
    second_set["active_candidate_id"] = "50000000-0000-0000-0000-000000000002"
    manifest["candidate_sets"].append(second_set)
    package = tmp_path / "conflicting-generation.nova"
    _write_candidate_package(package, manifest)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert "different operations reuse one generation ID" in raised.value.message


def test_legacy_generation_shape_is_deterministic_across_backup_recovery_and_reload(
    tmp_path: Path,
) -> None:
    package = tmp_path / "legacy-generation.nova"
    backup = package.with_name(f"{package.name}.backup")
    mask_path = "assets/masks/candidate.png"
    preview_path = "assets/masks/candidate-preview.png"
    manifest = _legacy_generation_manifest()
    manifest_bytes = _write_candidate_package(backup, manifest)

    first, first_assets = JsonProjectStore().load(package)
    second, second_assets = JsonProjectStore().load(package)

    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    generation = first.generation_records[0]
    assert str(generation.generation_id) == "221ff28d-7188-5388-927b-25e3c0e482f6"
    assert str(generation.id) == "069e7688-1050-5f54-9983-2e5cee743ba0"
    assert generation.created_at.isoformat() == "2025-01-01T00:00:01+00:00"
    assert first_assets == second_assets == {
        mask_path: b"mask-bytes",
        preview_path: b"preview-bytes",
    }
    assert (package / "manifest.json").read_bytes() == manifest_bytes
    assert not backup.exists()
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
