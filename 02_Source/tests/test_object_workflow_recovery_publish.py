from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

import nova_layer.object_workflow.adapters.json_project_store as json_store_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import ProjectStoreError


def _seed_interrupted_save(tmp_path: Path) -> tuple[Path, Path]:
    package = tmp_path / "object-workflow.nova"
    JsonProjectStore().save(Project(name="Committed backup"), package, {})
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    return package, backup


def _invoke_recovery(store: JsonProjectStore, package: Path, operation: str) -> None:
    if operation == "load":
        store.load(package)
        return
    store.save(Project(name="Uncommitted replacement"), package, {})


def _service(store: JsonProjectStore | None = None) -> ObjectWorkflowService:
    return ObjectWorkflowService(
        store=store or JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
    )


@pytest.mark.parametrize("operation", ("load", "save"))
def test_recovery_publish_barrier_failure_is_reported_as_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    store = JsonProjectStore()
    real_restore = json_store_module._rename_directory_no_replace
    restore_visible = False

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal restore_visible
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            restore_visible = True

    def fail_publish_barrier(_descriptor: int, display_path: Path) -> None:
        if restore_visible and Path(display_path) == package.parent:
            raise OSError("simulated recovery publish barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_publish_barrier,
    )

    with pytest.raises(ProjectStoreError) as raised:
        _invoke_recovery(store, package, operation)

    assert raised.value.code == "RECOVERY_PUBLISH_UNKNOWN"
    assert restore_visible
    assert package.is_dir()
    assert not os.path.lexists(backup)
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    assert "Uncommitted replacement" not in (package / "manifest.json").read_text(encoding="utf-8")
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)


def test_recovery_rename_failure_before_visibility_remains_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)

    def fail_before_restore(
        _source: str | os.PathLike[str],
        _destination: str | os.PathLike[str],
        **_kwargs: int | None,
    ) -> None:
        raise OSError("simulated recovery rename failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        fail_before_restore,
    )

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "RECOVERY_FAILED"
    assert not os.path.lexists(package)
    assert backup.is_dir()
    assert (backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(backup)
    assert claim is not None
    claim.release(remove_marker=False)

    monkeypatch.undo()
    restored, assets = JsonProjectStore().load(package)
    assert restored.name == "Committed backup"
    assert assets == {}
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_recovery_does_not_clobber_directory_appearing_at_publish_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    real_restore = json_store_module._rename_directory_no_replace
    appeared_identity: tuple[int, int] | None = None

    def appear_then_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal appeared_identity
        package.mkdir()
        appeared = package.lstat()
        appeared_identity = (appeared.st_dev, appeared.st_ino)
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        appear_then_restore,
    )

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    current = package.lstat()
    assert raised.value.code == "RECOVERY_FAILED"
    assert appeared_identity == (current.st_dev, current.st_ino)
    assert list(package.iterdir()) == []
    assert (backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(backup)
    assert claim is not None
    claim.release(remove_marker=False)


def test_recovery_rename_error_after_visible_move_is_reported_as_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    real_restore = json_store_module._rename_directory_no_replace

    def move_then_report_error(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            raise OSError("simulated post-effect rename error")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        move_then_report_error,
    )

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "RECOVERY_PUBLISH_UNKNOWN"
    assert package.is_dir()
    assert not os.path.lexists(backup)
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)


def test_recovery_rename_interrupt_releases_claim_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    real_restore = json_store_module._rename_directory_no_replace

    def move_then_interrupt(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            raise KeyboardInterrupt

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        move_then_interrupt,
    )

    with pytest.raises(KeyboardInterrupt):
        JsonProjectStore().load(package)

    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        real_restore,
    )
    project, assets = JsonProjectStore().load(package)
    assert project.name == "Committed backup"
    assert assets == {}
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_recovery_publish_identity_swap_is_failed_not_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    displaced = tmp_path / "displaced-recovery.nova"
    replacement_payload = package / "replacement.txt"

    def replace_during_publish_barrier(
        _descriptor: int,
        display_path: Path,
    ) -> None:
        if Path(display_path) != package.parent or not package.is_dir():
            return
        os.replace(package, displaced)
        package.mkdir()
        replacement_payload.write_text("preserve replacement", encoding="utf-8")
        raise OSError("simulated canonical identity swap")

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        replace_during_publish_barrier,
    )

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "RECOVERY_FAILED"
    assert replacement_payload.read_text(encoding="utf-8") == "preserve replacement"
    assert (displaced / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(displaced)
    assert claim is not None
    claim.release(remove_marker=False)


def test_recovery_publish_rejects_parent_aba_with_same_marked_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package, backup = _seed_interrupted_save(workspace)
    displaced_workspace = tmp_path / "displaced-workspace"
    original_parent = workspace.lstat()
    original_parent_identity = (original_parent.st_dev, original_parent.st_ino)
    real_restore = json_store_module._rename_directory_no_replace
    real_barrier = json_store_module.directory_descriptor_durability_barrier
    real_detach = ActiveDirectoryLease.detach_marker_at
    rename_parent_descriptor: int | None = None
    published_identity: tuple[int, int] | None = None
    barrier_descriptor_identity: tuple[int, int] | None = None
    detach_calls: list[Path] = []

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal published_identity, rename_parent_descriptor
        assert source_dir_fd is not None
        assert source_dir_fd == destination_dir_fd
        rename_parent_descriptor = source_dir_fd
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        published = package.lstat()
        published_identity = (published.st_dev, published.st_ino)

    def replace_parent_during_publish_barrier(
        descriptor: int,
        display_path: Path,
    ) -> None:
        nonlocal barrier_descriptor_identity
        if Path(display_path) != workspace:
            real_barrier(descriptor, display_path)
            return
        assert descriptor == rename_parent_descriptor
        opened_parent = os.fstat(descriptor)
        barrier_descriptor_identity = (opened_parent.st_dev, opened_parent.st_ino)
        workspace.rename(displaced_workspace)
        workspace.mkdir()
        os.replace(displaced_workspace / package.name, package)
        real_barrier(descriptor, display_path)

    def record_detach(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        detach_calls.append(self.directory)
        return real_detach(
            self,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        replace_parent_during_publish_barrier,
    )
    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker_at", record_detach)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    reinserted = package.lstat()
    displaced_parent = displaced_workspace.lstat()
    assert raised.value.code == "RECOVERY_FAILED"
    assert barrier_descriptor_identity == original_parent_identity
    assert (displaced_parent.st_dev, displaced_parent.st_ino) == original_parent_identity
    assert published_identity == (reinserted.st_dev, reinserted.st_ino)
    assert detach_calls == []
    assert not os.path.lexists(backup)
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)


def test_marked_recovery_confirmation_rejects_parent_aba_with_same_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package = workspace / "marked-recovery.nova"
    displaced_workspace = tmp_path / "displaced-workspace"
    JsonProjectStore().save(Project(name="Marked recovered commit"), package, {})
    marker = ActiveDirectoryLease.attach_existing(
        package,
        purpose=json_store_module._OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
    )
    marker.release(remove_marker=False)
    original_parent = workspace.lstat()
    original_parent_identity = (original_parent.st_dev, original_parent.st_ino)
    package_before = package.lstat()
    package_identity = (package_before.st_dev, package_before.st_ino)
    real_barrier = json_store_module.directory_descriptor_durability_barrier
    real_detach = ActiveDirectoryLease.detach_marker_at
    barrier_descriptor_identity: tuple[int, int] | None = None
    detach_calls: list[Path] = []

    def replace_parent_during_retry_barrier(
        descriptor: int,
        display_path: Path,
    ) -> None:
        nonlocal barrier_descriptor_identity
        assert Path(display_path) == workspace
        opened_parent = os.fstat(descriptor)
        barrier_descriptor_identity = (opened_parent.st_dev, opened_parent.st_ino)
        workspace.rename(displaced_workspace)
        workspace.mkdir()
        os.replace(displaced_workspace / package.name, package)
        real_barrier(descriptor, display_path)

    def record_detach(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        detach_calls.append(self.directory)
        return real_detach(
            self,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        replace_parent_during_retry_barrier,
    )
    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker_at", record_detach)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    reinserted = package.lstat()
    displaced_parent = displaced_workspace.lstat()
    assert raised.value.code == "RECOVERY_FAILED"
    assert barrier_descriptor_identity == original_parent_identity
    assert (displaced_parent.st_dev, displaced_parent.st_ino) == original_parent_identity
    assert (reinserted.st_dev, reinserted.st_ino) == package_identity
    assert detach_calls == []
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)


def test_backup_marker_attach_parent_aba_does_not_mark_foreign_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package, backup = _seed_interrupted_save(workspace)
    displaced_workspace = tmp_path / "displaced-workspace"
    displaced_backup = displaced_workspace / backup.name
    foreign_backup = workspace / backup.name
    foreign_sentinel = foreign_backup / "foreign.txt"
    real_attach = ActiveDirectoryLease.attach_existing_at
    injected = False

    def replace_parent_then_attach(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        nonlocal injected
        assert Path(directory) == backup
        workspace.rename(displaced_workspace)
        workspace.mkdir()
        foreign_backup.mkdir()
        foreign_sentinel.write_text("preserve foreign tree", encoding="utf-8")
        injected = True
        return real_attach(
            directory,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
            purpose=purpose,
        )

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "attach_existing_at",
        classmethod(replace_parent_then_attach),
    )

    error_code: str | None = None
    try:
        JsonProjectStore().load(package)
    except ProjectStoreError as exc:
        error_code = exc.code

    foreign_marker = foreign_backup / ACTIVE_DIRECTORY_LOCK_NAME
    foreign_claim = ActiveDirectoryLease.try_claim_existing(foreign_backup)
    foreign_claimable = foreign_claim is not None
    if foreign_claim is not None:
        foreign_claim.release(remove_marker=False)

    assert injected
    assert foreign_sentinel.read_text(encoding="utf-8") == "preserve foreign tree"
    displaced_marker = displaced_backup / ACTIVE_DIRECTORY_LOCK_NAME
    displaced_claim = ActiveDirectoryLease.try_claim_existing(displaced_backup)
    displaced_claimable = displaced_claim is not None
    if displaced_claim is not None:
        displaced_claim.release(remove_marker=False)
    assert displaced_marker.is_file()
    assert displaced_claimable
    assert (
        error_code,
        foreign_marker.exists(),
        foreign_claimable,
    ) == ("RECOVERY_FAILED", False, False)


def test_confirmed_marker_detach_parent_aba_preserves_foreign_marker_and_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package = workspace / "marked-recovery.nova"
    displaced_workspace = tmp_path / "displaced-workspace"
    displaced_package = displaced_workspace / package.name
    JsonProjectStore().save(Project(name="Pinned recovery commit"), package, {})
    marker = ActiveDirectoryLease.attach_existing(
        package,
        purpose=json_store_module._OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
    )
    marker.release(remove_marker=False)
    marker_path = package / ACTIVE_DIRECTORY_LOCK_NAME
    marker_before = marker_path.lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    real_detach = ActiveDirectoryLease.detach_marker_at
    injected = False

    def replace_parent_then_detach(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        nonlocal injected
        assert self.directory == package
        workspace.rename(displaced_workspace)
        workspace.mkdir()
        shutil.copytree(displaced_package, package)
        marker_path.unlink()
        os.replace(
            displaced_package / ACTIVE_DIRECTORY_LOCK_NAME,
            marker_path,
        )
        injected = True
        return real_detach(
            self,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "detach_marker_at",
        replace_parent_then_detach,
    )

    error_code: str | None = None
    loaded_name: str | None = None
    try:
        loaded, _assets = JsonProjectStore().load(package)
        loaded_name = loaded.name
    except ProjectStoreError as exc:
        error_code = exc.code

    marker_retained = marker_path.is_file()
    retained_identity: tuple[int, int] | None = None
    if marker_retained:
        retained = marker_path.lstat()
        retained_identity = (retained.st_dev, retained.st_ino)
    foreign_claim = ActiveDirectoryLease.try_claim_existing(package)
    foreign_claimable = foreign_claim is not None
    if foreign_claim is not None:
        foreign_claim.release(remove_marker=False)

    assert injected
    assert (
        error_code,
        loaded_name,
        marker_retained,
        retained_identity,
        foreign_claimable,
    ) == ("RECOVERY_FAILED", None, True, marker_identity, True)


def test_new_store_retry_confirms_parent_barrier_before_detaching_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    real_restore = json_store_module._rename_directory_no_replace
    moved = False

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal moved
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            moved = True

    def fail_once(_descriptor: int, display_path: Path) -> None:
        if moved and Path(display_path) == package.parent:
            raise OSError("simulated first recovery barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_once,
    )
    with pytest.raises(ProjectStoreError, match="first recovery barrier failure"):
        JsonProjectStore().load(package)

    events: list[tuple[str, Path]] = []
    real_detach = ActiveDirectoryLease.detach_marker_at

    def record_barrier(_descriptor: int, display_path: Path) -> None:
        events.append(("parent-barrier", Path(display_path)))

    def record_detach(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        events.append(("marker-detach", self.directory))
        return real_detach(
            self,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        record_barrier,
    )
    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker_at", record_detach)

    project, assets = JsonProjectStore().load(package)

    assert project.name == "Committed backup"
    assert assets == {}
    assert events.index(("parent-barrier", package.parent)) < events.index(
        ("marker-detach", package)
    )
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_retry_barrier_failure_preserves_recovery_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    real_restore = json_store_module._rename_directory_no_replace
    moved = False

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal moved
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            moved = True

    def fail_barrier(_descriptor: int, display_path: Path) -> None:
        if moved and Path(display_path) == package.parent:
            raise OSError("simulated repeated recovery barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_barrier,
    )
    with pytest.raises(ProjectStoreError):
        JsonProjectStore().load(package)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "RECOVERY_PUBLISH_UNKNOWN"
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)


@pytest.mark.parametrize("barrier_raises", (False, True))
def test_marked_retry_identity_swap_is_failed_not_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    barrier_raises: bool,
) -> None:
    package = tmp_path / "marked-recovery.nova"
    external = tmp_path / "external.nova"
    displaced = tmp_path / "displaced-marked-recovery.nova"
    JsonProjectStore().save(Project(name="Expected recovered commit"), package, {})
    JsonProjectStore().save(Project(name="External replacement"), external, {})
    recovery_marker = ActiveDirectoryLease.attach_existing(
        package,
        purpose=json_store_module._OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
    )
    recovery_marker.release(remove_marker=False)
    external_identity = (external.lstat().st_dev, external.lstat().st_ino)
    real_barrier = json_store_module.directory_descriptor_durability_barrier

    def swap_during_retry_barrier(_descriptor: int, display_path: Path) -> None:
        assert Path(display_path) == package.parent
        os.replace(package, displaced)
        os.replace(external, package)
        if barrier_raises:
            raise OSError("simulated retry barrier identity swap")

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        swap_during_retry_barrier,
    )

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    current = package.lstat()
    assert raised.value.code == "RECOVERY_FAILED"
    assert (current.st_dev, current.st_ino) == external_identity
    assert (displaced / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(displaced)
    assert claim is not None
    claim.release(remove_marker=False)

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        real_barrier,
    )
    project, assets = JsonProjectStore().load(package)
    assert project.name == "External replacement"
    assert assets == {}


def test_retry_detach_interrupt_releases_claim_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup = _seed_interrupted_save(tmp_path)
    real_barrier = json_store_module.directory_descriptor_durability_barrier
    real_restore = json_store_module._rename_directory_no_replace
    moved = False

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal moved
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            moved = True

    def fail_once(descriptor: int, display_path: Path) -> None:
        if moved and Path(display_path) == package.parent:
            raise OSError("simulated initial recovery barrier failure")
        real_barrier(descriptor, display_path)

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_once,
    )
    with pytest.raises(ProjectStoreError):
        JsonProjectStore().load(package)

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        real_barrier,
    )
    real_detach = ActiveDirectoryLease.detach_marker_at

    def interrupt_detach(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        del self, directory_descriptor, expected_identity
        raise KeyboardInterrupt

    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker_at", interrupt_detach)
    with pytest.raises(KeyboardInterrupt):
        JsonProjectStore().load(package)

    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)

    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker_at", real_detach)
    project, assets = JsonProjectStore().load(package)
    assert project.name == "Committed backup"
    assert assets == {}
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_active_recovery_marker_fails_closed_without_reading_package(
    tmp_path: Path,
) -> None:
    package = tmp_path / "object-workflow.nova"
    JsonProjectStore().save(Project(name="Committed package"), package, {})
    active = ActiveDirectoryLease.attach_existing(
        package,
        purpose=json_store_module._OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
    )
    try:
        with pytest.raises(ProjectStoreError) as raised:
            JsonProjectStore().load(package)

        assert raised.value.code == "RECOVERY_FAILED"
        assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    finally:
        active.release(marker_directory=package)


@pytest.mark.parametrize(
    "purpose",
    (None, json_store_module._OBJECT_WORKFLOW_BACKUP_DELETION_LEASE_PURPOSE),
    ids=("untyped", "wrong-purpose"),
)
def test_canonical_marker_without_publication_purpose_fails_closed_unchanged(
    tmp_path: Path,
    purpose: str | None,
) -> None:
    package = tmp_path / "object-workflow.nova"
    JsonProjectStore().save(Project(name="Committed package"), package, {})
    marker = ActiveDirectoryLease.attach_existing(package, purpose=purpose)
    marker.release(remove_marker=False)
    marker_path = package / ACTIVE_DIRECTORY_LOCK_NAME
    package_before = package.lstat()
    marker_before = marker_path.lstat()
    manifest_before = (package / "manifest.json").read_bytes()
    marker_payload_before = marker_path.read_bytes()

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    package_after = package.lstat()
    marker_after = marker_path.lstat()
    assert raised.value.code == "RECOVERY_FAILED"
    assert (package_after.st_dev, package_after.st_ino) == (
        package_before.st_dev,
        package_before.st_ino,
    )
    assert (marker_after.st_dev, marker_after.st_ino) == (
        marker_before.st_dev,
        marker_before.st_ino,
    )
    assert marker_path.read_bytes() == marker_payload_before
    assert (package / "manifest.json").read_bytes() == manifest_before


@pytest.mark.parametrize("operation", ("load", "save"))
def test_recovery_publish_unknown_preserves_source_binding_and_releases_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    source = tmp_path / "source.nova"
    target = tmp_path / "interrupted-target.nova"
    JsonProjectStore().save(Project(name="Source project"), source, {})
    JsonProjectStore().save(Project(name="Target backup"), target, {})
    backup = target.with_name(f"{target.name}.backup")
    os.replace(target, backup)
    store = JsonProjectStore()
    service = _service(store)
    observer = _service()
    current = service.load_project(source)
    real_barrier = json_store_module.directory_descriptor_durability_barrier
    injected = False

    def fail_once_after_restore(descriptor: int, display_path: Path) -> None:
        nonlocal injected
        if (
            not injected
            and Path(display_path) == target.parent
            and target.is_dir()
            and not os.path.lexists(backup)
        ):
            injected = True
            raise OSError("simulated service recovery publish failure")
        real_barrier(descriptor, display_path)

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_once_after_restore,
    )

    try:
        with pytest.raises(ApplicationError) as raised:
            if operation == "load":
                service.load_project(target)
            else:
                service.save_project(target)

        assert raised.value.code == "RECOVERY_PUBLISH_UNKNOWN"
        assert injected
        assert service.project is current
        assert service.active_package_path == source.resolve(strict=False)
        assert (target / ACTIVE_DIRECTORY_LOCK_NAME).is_file()

        # The failed candidate was not rebound or leaked. A separate service can
        # acquire it, confirm the marker's parent barrier, and load the old commit.
        recovered = observer.load_project(target)
        assert recovered.name == "Target backup"
        assert not (target / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    finally:
        service.shutdown()
        observer.shutdown()
