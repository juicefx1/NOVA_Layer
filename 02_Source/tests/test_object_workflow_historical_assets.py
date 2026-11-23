from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest

import nova_layer.object_workflow.adapters.json_project_store as json_store_module
from nova_layer.adapters.persistence.directory_lease import ACTIVE_DIRECTORY_LOCK_NAME
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageBusyError,
    ProjectPackageLease,
)
from nova_layer.object_workflow.adapters.image_codec import write_rgba_png
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.adapters.project_migrations import (
    ObjectWorkflowMigrationRegistry,
)
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import Project, SourceImage, WorkflowState
from nova_layer.object_workflow.ports.project_store import (
    ProjectStoreError,
    ProjectStoreSession,
)


class _CorruptingLoadStore:
    def __init__(
        self,
        delegate: JsonProjectStore,
        *,
        target: Path,
        relative_path: str,
    ) -> None:
        self._delegate = delegate
        self._target = target.resolve(strict=False)
        self._relative_path = relative_path

    def acquire_session(self, package_path: Path) -> ProjectStoreSession:
        return self._delegate.acquire_session(package_path)

    def save(
        self,
        project: Project,
        package_path: Path,
        assets: dict[str, bytes],
        *,
        session: ProjectStoreSession | None = None,
    ) -> None:
        self._delegate.save(project, package_path, assets, session=session)

    def load(
        self,
        package_path: Path,
        *,
        session: ProjectStoreSession | None = None,
    ) -> tuple[Project, dict[str, bytes]]:
        project, assets = self._delegate.load(package_path, session=session)
        if Path(package_path).resolve(strict=False) == self._target:
            changed = bytearray(assets[self._relative_path])
            changed[-1] ^= 0x01
            assets[self._relative_path] = bytes(changed)
        return project, assets


def _source_png(tmp_path: Path, name: str, color: tuple[int, int, int, int]) -> bytes:
    path = tmp_path / name
    write_rgba_png(path, 2, 2, bytes(color) * 4)
    return path.read_bytes()


def _source(
    *,
    name: str,
    relative_path: str,
    payload: bytes,
) -> SourceImage:
    return SourceImage(
        original_filename=name,
        relative_asset_path=relative_path,
        media_type="image/png",
        width=2,
        height=2,
        byte_size=len(payload),
        content_fingerprint=hashlib.sha256(payload).hexdigest(),
    )


def _seed_history_package(tmp_path: Path, package: Path) -> tuple[str, bytes]:
    historical_path = "assets/source/historical.png"
    active_path = "assets/source/active.png"
    historical_bytes = _source_png(
        tmp_path,
        "historical-source.png",
        (10, 20, 30, 255),
    )
    active_bytes = _source_png(
        tmp_path,
        "active-source.png",
        (40, 50, 60, 255),
    )
    historical = _source(
        name="historical-source.png",
        relative_path=historical_path,
        payload=historical_bytes,
    )
    active = _source(
        name="active-source.png",
        relative_path=active_path,
        payload=active_bytes,
    )
    project = Project(
        name="Source history",
        workflow_state=WorkflowState.SOURCE_READY,
        source_images=[historical, active],
        active_source_image_id=active.id,
    )
    JsonProjectStore().save(
        project,
        package,
        {
            historical_path: historical_bytes,
            active_path: active_bytes,
        },
    )
    return historical_path, historical_bytes


def _tamper_source(path: Path, payload: bytes, tamper_kind: str) -> None:
    if tamper_kind == "size":
        path.write_bytes(payload + b"tampered")
        return
    changed = bytearray(payload)
    changed[-1] ^= 0x01
    path.write_bytes(changed)


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("tamper_kind", "message_fragment"),
    (
        ("size", "source asset byte size"),
        ("fingerprint", "source asset fingerprint"),
    ),
)
def test_tampered_historical_source_rejects_load_without_replacing_active_session(
    tmp_path: Path,
    tamper_kind: str,
    message_fragment: str,
) -> None:
    prior_package = tmp_path / "prior.nova"
    candidate_package = tmp_path / f"tampered-{tamper_kind}.nova"
    JsonProjectStore().save(Project(name="Prior"), prior_package, {})
    historical_path, historical_bytes = _seed_history_package(
        tmp_path,
        candidate_package,
    )
    historical_file = candidate_package.joinpath(*historical_path.split("/"))
    _tamper_source(historical_file, historical_bytes, tamper_kind)

    service = ObjectWorkflowService(
        store=JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
    )
    try:
        prior = service.load_project(prior_package)

        with pytest.raises(ApplicationError) as raised:
            service.load_project(candidate_package)

        assert raised.value.code == "LOAD_FAILED"
        assert message_fragment in raised.value.message
        assert service.project is prior
        assert service.active_package_path == prior_package.resolve(strict=False)

        candidate_lease = ProjectPackageLease.acquire(candidate_package)
        assert candidate_lease.release()
        try:
            unexpected_prior_lease = ProjectPackageLease.acquire(prior_package)
        except ProjectPackageBusyError:
            pass
        else:
            unexpected_prior_lease.release()
            pytest.fail("prior package session was released after rejected load")
    finally:
        service.shutdown()


def test_valid_historical_source_metadata_loads_normally(tmp_path: Path) -> None:
    package = tmp_path / "valid-history.nova"
    _seed_history_package(tmp_path, package)
    service = ObjectWorkflowService(
        store=JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
    )
    try:
        loaded = service.load_project(package)

        assert loaded.name == "Source history"
        assert len(loaded.source_images) == 2
        assert service.active_package_path == package.resolve(strict=False)
    finally:
        service.shutdown()


def test_backslash_source_reference_is_canonicalized_for_runtime_lookup(
    tmp_path: Path,
) -> None:
    package = tmp_path / "backslash-source.nova"
    payload = _source_png(tmp_path, "backslash-source.png", (70, 80, 90, 255))
    stored_path = "assets\\source\\backslash.png"
    canonical_path = "assets/source/backslash.png"
    source = _source(
        name="backslash-source.png",
        relative_path=stored_path,
        payload=payload,
    )
    project = Project(
        name="Backslash source",
        workflow_state=WorkflowState.SOURCE_READY,
        source_images=[source],
        active_source_image_id=source.id,
    )
    JsonProjectStore().save(project, package, {stored_path: payload})

    assert source.relative_asset_path == stored_path
    manifest_path = package / "manifest.json"
    persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert persisted["source_images"][0]["relative_asset_path"] == canonical_path
    # Preserve compatibility evidence for hand-authored/older 2.0 manifests that
    # used the accepted backslash spelling before the writer canonicalized it.
    persisted["source_images"][0]["relative_asset_path"] = stored_path
    manifest_path.write_text(json.dumps(persisted), encoding="utf-8")

    service = ObjectWorkflowService(
        store=JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
    )
    try:
        loaded = service.load_project(package)

        assert loaded.source_images[0].relative_asset_path == canonical_path
        assert service.get_asset_bytes(canonical_path) == payload
    finally:
        service.shutdown()


@pytest.mark.parametrize(
    ("tamper_kind", "message_fragment"),
    (
        ("size", "source asset byte size"),
        ("fingerprint", "source asset fingerprint"),
    ),
)
def test_store_rejects_tampered_historical_source_without_mutating_package(
    tmp_path: Path,
    tamper_kind: str,
    message_fragment: str,
) -> None:
    package = tmp_path / f"store-tampered-{tamper_kind}.nova"
    historical_path, historical_bytes = _seed_history_package(tmp_path, package)
    historical_file = package.joinpath(*historical_path.split("/"))
    _tamper_source(historical_file, historical_bytes, tamper_kind)
    before = _tree_snapshot(package)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert message_fragment in raised.value.message
    assert _tree_snapshot(package) == before
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


@pytest.mark.parametrize("tamper_kind", ("size", "fingerprint"))
def test_tampered_backup_is_not_published_as_canonical(
    tmp_path: Path,
    tamper_kind: str,
) -> None:
    package = tmp_path / f"backup-tampered-{tamper_kind}.nova"
    backup = package.with_name(f"{package.name}.backup")
    historical_path, historical_bytes = _seed_history_package(tmp_path, package)
    package.rename(backup)
    historical_file = backup.joinpath(*historical_path.split("/"))
    _tamper_source(historical_file, historical_bytes, tamper_kind)
    before = _tree_snapshot(backup)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert not package.exists()
    assert _tree_snapshot(backup) == before
    assert not (backup / ACTIVE_DIRECTORY_LOCK_NAME).exists()


@pytest.mark.parametrize("tamper_kind", ("size", "fingerprint"))
def test_save_rejects_tampered_stale_backup_without_retiring_either_tree(
    tmp_path: Path,
    tamper_kind: str,
) -> None:
    package = tmp_path / f"stale-backup-{tamper_kind}.nova"
    backup_source = tmp_path / f"stale-backup-source-{tamper_kind}.nova"
    backup = package.with_name(f"{package.name}.backup")
    JsonProjectStore().save(Project(name="Canonical"), package, {})
    historical_path, historical_bytes = _seed_history_package(
        tmp_path,
        backup_source,
    )
    backup_source.rename(backup)
    _tamper_source(
        backup.joinpath(*historical_path.split("/")),
        historical_bytes,
        tamper_kind,
    )
    canonical_before = _tree_snapshot(package)
    backup_before = _tree_snapshot(backup)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().save(Project(name="Replacement"), package, {})

    assert raised.value.code == "LOAD_FAILED"
    assert _tree_snapshot(package) == canonical_before
    assert _tree_snapshot(backup) == backup_before
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


@pytest.mark.parametrize("source_role", ("historical", "active"))
@pytest.mark.parametrize("tamper_kind", ("size", "fingerprint"))
def test_direct_save_rejects_invalid_source_snapshot_before_swap(
    tmp_path: Path,
    source_role: str,
    tamper_kind: str,
) -> None:
    source_package = tmp_path / f"snapshot-source-{source_role}-{tamper_kind}.nova"
    target = tmp_path / f"snapshot-target-{source_role}-{tamper_kind}.nova"
    store = JsonProjectStore()
    _seed_history_package(tmp_path, source_package)
    project, assets = store.load(source_package)
    JsonProjectStore().save(Project(name="Committed"), target, {})
    before = _tree_snapshot(target)
    source = project.source_images[0 if source_role == "historical" else 1]
    if tamper_kind == "size":
        source.byte_size += 1
    else:
        source.content_fingerprint = "0" * 64

    with pytest.raises(ProjectStoreError) as raised:
        store.save(project, target, assets)

    assert raised.value.code == "SAVE_FAILED"
    assert _tree_snapshot(target) == before
    assert not target.with_name(f"{target.name}.backup").exists()
    assert not list(tmp_path.glob(f"{target.name}.*.tmp"))


def test_internal_manifest_validation_still_reads_assets_when_not_returning_them(
    tmp_path: Path,
) -> None:
    package = tmp_path / "validation-only.nova"
    historical_path, historical_bytes = _seed_history_package(tmp_path, package)

    project, returned_assets, _identity = json_store_module._read_project_package(
        package,
        manifest_name=JsonProjectStore.manifest_name,
        migration_registry=ObjectWorkflowMigrationRegistry(),
        load_assets=False,
    )

    assert project.name == "Source history"
    assert returned_assets == {}

    historical_file = package.joinpath(*historical_path.split("/"))
    _tamper_source(historical_file, historical_bytes, "fingerprint")
    with pytest.raises(ProjectStoreError) as raised:
        json_store_module._read_project_package(
            package,
            manifest_name=JsonProjectStore.manifest_name,
            migration_registry=ObjectWorkflowMigrationRegistry(),
            load_assets=False,
        )

    assert raised.value.code == "LOAD_FAILED"


def test_shared_source_path_with_conflicting_metadata_is_rejected(tmp_path: Path) -> None:
    package = tmp_path / "conflicting-source-reference.nova"
    _seed_history_package(tmp_path, package)
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    duplicate = dict(manifest["source_images"][0])
    duplicate["id"] = str(uuid4())
    duplicate["relative_asset_path"] = duplicate["relative_asset_path"].replace(
        "/",
        "\\",
    )
    duplicate["content_fingerprint"] = "0" * 64
    manifest["source_images"].append(duplicate)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = _tree_snapshot(package)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert "source asset fingerprint" in raised.value.message
    assert _tree_snapshot(package) == before


def test_invalid_canonical_keeps_precedence_over_valid_backup(tmp_path: Path) -> None:
    package = tmp_path / "canonical-precedence.nova"
    backup_source = tmp_path / "canonical-precedence-backup-source.nova"
    backup = package.with_name(f"{package.name}.backup")
    historical_path, historical_bytes = _seed_history_package(tmp_path, package)
    _seed_history_package(tmp_path, backup_source)
    backup_source.rename(backup)
    _tamper_source(
        package.joinpath(*historical_path.split("/")),
        historical_bytes,
        "fingerprint",
    )
    canonical_before = _tree_snapshot(package)
    backup_before = _tree_snapshot(backup)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert _tree_snapshot(package) == canonical_before
    assert _tree_snapshot(backup) == backup_before
    assert not (backup / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_service_boundary_rechecks_historical_source_for_alternate_stores(
    tmp_path: Path,
) -> None:
    package = tmp_path / "service-defense.nova"
    historical_path, historical_bytes = _seed_history_package(tmp_path, package)
    project, assets = JsonProjectStore().load(package)
    changed = bytearray(historical_bytes)
    changed[-1] ^= 0x01
    assets[historical_path] = bytes(changed)

    with pytest.raises(ApplicationError) as raised:
        ObjectWorkflowService._validate_loaded_runtime_assets(project, assets)

    assert raised.value.code == "PROJECT_ASSET_INVALID"
    assert "historical source fingerprint" in raised.value.message


def test_alternate_store_integrity_failure_preserves_previous_project_and_session(
    tmp_path: Path,
) -> None:
    prior_package = tmp_path / "alternate-prior.nova"
    candidate_package = tmp_path / "alternate-candidate.nova"
    delegate = JsonProjectStore()
    delegate.save(Project(name="Prior"), prior_package, {})
    historical_path, _historical_bytes = _seed_history_package(
        tmp_path,
        candidate_package,
    )
    store = _CorruptingLoadStore(
        delegate,
        target=candidate_package,
        relative_path=historical_path,
    )
    service = ObjectWorkflowService(
        store=store,
        inference=MockCoreInferenceEngine(),
    )
    try:
        prior = service.load_project(prior_package)

        with pytest.raises(ApplicationError) as raised:
            service.load_project(candidate_package)

        assert raised.value.code == "PROJECT_ASSET_INVALID"
        assert "historical source fingerprint" in raised.value.message
        assert service.project is prior
        assert service.active_package_path == prior_package.resolve(strict=False)

        candidate_lease = ProjectPackageLease.acquire(candidate_package)
        assert candidate_lease.release()
        try:
            unexpected_prior_lease = ProjectPackageLease.acquire(prior_package)
        except ProjectPackageBusyError:
            pass
        else:
            unexpected_prior_lease.release()
            pytest.fail("prior package session was released after alternate-store failure")
    finally:
        service.shutdown()
