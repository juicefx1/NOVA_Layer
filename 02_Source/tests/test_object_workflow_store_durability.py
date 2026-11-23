from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path

import pytest

import nova_layer.object_workflow.adapters.json_project_store as json_store_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.domain.models import Project, SourceImage
from nova_layer.object_workflow.ports.project_store import ProjectStoreError


def _project_name(package: Path) -> str:
    document = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    name = document["name"]
    assert isinstance(name, str)
    return name


def _is_backup_tombstone(package: Path, candidate: Path) -> bool:
    return (
        candidate.parent == package.parent
        and re.fullmatch(
            rf"{re.escape(package.name)}\.backup\.[0-9a-f]{{32}}\.tombstone",
            candidate.name,
        )
        is not None
    )


def _backup_tombstones(package: Path) -> list[Path]:
    return [
        candidate
        for candidate in package.parent.iterdir()
        if _is_backup_tombstone(package, candidate)
    ]


def _plain_tree_snapshot(root: Path) -> dict[str, tuple[int, bytes | None]]:
    entries = [root, *root.rglob("*")]
    snapshot: dict[str, tuple[int, bytes | None]] = {}
    for entry in sorted(entries, key=lambda item: str(item.relative_to(root))):
        relative = "." if entry == root else entry.relative_to(root).as_posix()
        entry_stat = entry.lstat()
        contents = entry.read_bytes() if stat.S_ISREG(entry_stat.st_mode) else None
        snapshot[relative] = (stat.S_IFMT(entry_stat.st_mode), contents)
    return snapshot


def _seed_package(tmp_path: Path, *, name: str = "Committed") -> tuple[JsonProjectStore, Path]:
    store = JsonProjectStore()
    package = tmp_path / "object-workflow.nova"
    store.save(Project(name=name), package, {})
    return store, package


@pytest.mark.parametrize(
    ("purpose", "removed"),
    (
        (json_store_module._OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSE, True),
        (None, False),
        ("render_publish", False),
    ),
)
def test_orphaned_temporary_cleanup_requires_save_publish_purpose(
    tmp_path: Path,
    purpose: str | None,
    removed: bool,
) -> None:
    _store, package = _seed_package(tmp_path)
    temporary = package.with_name(f"{package.name}.{'a' * 32}.tmp")
    if purpose is None:
        lease = ActiveDirectoryLease.create(temporary)
    else:
        lease = ActiveDirectoryLease.create(temporary, purpose=purpose)
    payload = temporary / "payload.bin"
    payload.write_bytes(b"preserve unless Object Workflow owns this temporary")
    lease.release(remove_marker=False)

    project, assets = JsonProjectStore(orphan_grace_seconds=0).load(package)

    assert project.name == "Committed"
    assert assets == {}
    assert temporary.exists() is not removed
    if not removed:
        assert payload.read_bytes() == b"preserve unless Object Workflow owns this temporary"
        claim = ActiveDirectoryLease.try_claim_existing(temporary)
        assert claim is not None
        claim.release(remove_marker=False)


@pytest.mark.parametrize("candidate_kind", ("temporary", "backup-tombstone"))
def test_load_cleanup_never_follows_a_replaced_parent_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate_kind: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _seed_store, package = _seed_package(workspace)
    store = JsonProjectStore(orphan_grace_seconds=0)
    token = "b" * 32
    if candidate_kind == "temporary":
        candidate_name = f"{package.name}.{token}.tmp"
        purpose = json_store_module._OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSE
    else:
        candidate_name = f"{package.name}.backup.{token}.tombstone"
        purpose = json_store_module._OBJECT_WORKFLOW_BACKUP_DELETION_LEASE_PURPOSE

    candidate = workspace / candidate_name
    candidate_lease = ActiveDirectoryLease.create(candidate, purpose=purpose)
    (candidate / "original-sentinel.txt").write_text("original", encoding="utf-8")
    candidate_lease.release(remove_marker=False)

    foreign_workspace = tmp_path / "foreign-workspace"
    foreign_workspace.mkdir()
    shutil.copytree(package, foreign_workspace / package.name)
    foreign_candidate = foreign_workspace / candidate_name
    foreign_lease = ActiveDirectoryLease.create(foreign_candidate, purpose=purpose)
    foreign_sentinel = foreign_candidate / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve foreign tree", encoding="utf-8")
    foreign_lease.release(remove_marker=False)

    displaced_workspace = tmp_path / "displaced-workspace"
    real_remove = json_store_module.remove_inactive_leased_directory
    parent_replaced = False

    def replace_parent_before_candidate_removal(
        directory: Path,
        *,
        minimum_age_seconds: float = 0,
        required_purposes: frozenset[str] | None = None,
        expected_identity: tuple[int, int] | None = None,
    ) -> bool:
        nonlocal parent_replaced
        if Path(directory).name == candidate_name and not parent_replaced:
            os.replace(workspace, displaced_workspace)
            os.replace(foreign_workspace, workspace)
            parent_replaced = True
        return real_remove(
            directory,
            minimum_age_seconds=minimum_age_seconds,
            required_purposes=required_purposes,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        json_store_module,
        "remove_inactive_leased_directory",
        replace_parent_before_candidate_removal,
    )

    with pytest.raises(ProjectStoreError, match="parent changed during load") as raised:
        store.load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert parent_replaced
    assert (workspace / candidate_name / foreign_sentinel.name).read_text(
        encoding="utf-8"
    ) == "preserve foreign tree"
    assert (displaced_workspace / candidate_name / "original-sentinel.txt").read_text(
        encoding="utf-8"
    ) == "original"


def test_package_publish_rename_never_follows_a_replaced_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")

    foreign_workspace = tmp_path / "foreign-workspace"
    foreign_workspace.mkdir()
    foreign_package = foreign_workspace / package.name
    shutil.copytree(package, foreign_package)
    foreign_sentinel = foreign_package / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve foreign canonical", encoding="utf-8")
    displaced_workspace = tmp_path / "displaced-workspace"
    real_rename = json_store_module.rename_no_replace
    parent_replaced = False

    def replace_parent_during_backup_publish(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal parent_replaced
        if (
            Path(source).name == package.name
            and Path(destination).name == backup.name
            and not parent_replaced
        ):
            os.replace(workspace, displaced_workspace)
            os.replace(foreign_workspace, workspace)
            parent_replaced = True
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_parent_during_backup_publish,
    )

    with pytest.raises(ProjectStoreError):
        store.save(Project(name="Must not move a foreign canonical"), package, {})

    assert parent_replaced
    assert (workspace / package.name / foreign_sentinel.name).read_text(
        encoding="utf-8"
    ) == "preserve foreign canonical"
    assert not (workspace / backup.name).exists()


def test_final_publish_rename_never_follows_a_replaced_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace, name="Old commit")
    foreign_workspace = tmp_path / "foreign-workspace"
    foreign_workspace.mkdir()
    displaced_workspace = tmp_path / "displaced-workspace"
    real_rename = json_store_module.rename_no_replace
    foreign_temporary_name: str | None = None

    def replace_parent_during_final_publish(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal foreign_temporary_name
        source_name = Path(source).name
        if (
            source_name.endswith(".tmp")
            and Path(destination).name == package.name
            and foreign_temporary_name is None
        ):
            foreign_temporary_name = source_name
            foreign_temporary = foreign_workspace / source_name
            foreign_temporary.mkdir()
            (foreign_temporary / "foreign-sentinel.txt").write_text(
                "preserve foreign temporary name",
                encoding="utf-8",
            )
            os.replace(workspace, displaced_workspace)
            os.replace(foreign_workspace, workspace)
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_parent_during_final_publish,
    )

    with pytest.raises(ProjectStoreError):
        store.save(Project(name="Must not publish a foreign temporary"), package, {})

    assert foreign_temporary_name is not None
    assert (workspace / foreign_temporary_name / "foreign-sentinel.txt").read_text(
        encoding="utf-8"
    ) == "preserve foreign temporary name"
    assert not (workspace / package.name).exists()


def _leave_unconfirmed_visible_save_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, ProjectStoreError]:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    real_forward_rename = json_store_module.rename_no_replace
    real_restore = json_store_module._rename_directory_no_replace
    rollback_visible = False

    def fail_final_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.name.endswith(".tmp") and destination_path.name == package.name:
            raise PermissionError("simulated final rename failure")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def move_rollback(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal rollback_visible
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == backup.name and Path(destination).name == package.name:
            rollback_visible = True

    def fail_rollback_publish_barrier(
        _descriptor: int,
        display_path: Path,
    ) -> None:
        if rollback_visible and Path(display_path) == package.parent:
            raise OSError("simulated rollback publish barrier failure")

    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_final_rename)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        move_rollback,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_rollback_publish_barrier,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Uncommitted"), package, {})

    assert rollback_visible
    return package, backup, raised.value


@pytest.mark.parametrize("operation", ("save", "load"))
def test_store_rejects_operation_while_package_lease_is_held_without_mutation(
    tmp_path: Path,
    operation: str,
) -> None:
    store, package = _seed_package(tmp_path, name="Committed")
    before = _plain_tree_snapshot(package)
    blocker = ProjectPackageLease.acquire(package)
    try:
        with pytest.raises(ProjectStoreError) as raised:
            if operation == "save":
                store.save(Project(name="Must not commit"), package, {})
            else:
                store.load(package)
    finally:
        blocker.release()

    assert raised.value.code == "PACKAGE_BUSY"
    assert _plain_tree_snapshot(package) == before


@pytest.mark.parametrize("operation", ("save", "load"))
def test_one_shot_store_operation_releases_package_lease(
    tmp_path: Path,
    operation: str,
) -> None:
    store, package = _seed_package(tmp_path)

    if operation == "save":
        store.save(Project(name="Updated"), package, {})
    else:
        store.load(package)

    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_save_serializes_one_snapshot_before_transaction_filesystem_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "object-workflow.nova"
    project = Project(name="Mutable input")
    original_model_dump = Project.model_dump
    dump_calls = 0

    def changing_model_dump(
        self: Project,
        *args: object,
        **kwargs: object,
    ) -> dict[str, object]:
        nonlocal dump_calls
        dump_calls += 1
        assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
        dumped = original_model_dump(self, *args, **kwargs)
        dumped["name"] = f"snapshot-{dump_calls}"
        return dumped

    monkeypatch.setattr(Project, "model_dump", changing_model_dump)

    store.save(project, package, {})

    assert dump_calls == 1
    assert _project_name(package) == "snapshot-1"


def test_save_syncs_temporary_tree_and_orders_parent_barriers_around_swaps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    events: list[tuple[str, Path]] = []
    real_forward_rename = json_store_module.rename_no_replace

    def record_tree(path: Path) -> None:
        events.append(("tree-sync", Path(path)))

    def record_barrier(path: Path) -> None:
        events.append(("parent-barrier", Path(path)))

    def record_forward_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.name == package.name and destination_path.name == backup.name:
            events.append(("package-to-backup", backup))
        elif destination_path.name == package.name:
            events.append(("temporary-to-package", package.parent / source_path.name))
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree, raising=False)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        record_barrier,
        raising=False,
    )
    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        record_forward_rename,
    )

    store.save(Project(name="Updated"), package, {})

    labels = [event for event, _path in events]
    old_rename = labels.index("package-to-backup")
    new_rename = labels.index("temporary-to-package")
    tree_sync = labels.index("tree-sync")
    assert tree_sync < old_rename
    assert labels[old_rename - 1] == "parent-barrier"
    assert labels[old_rename + 1] == "parent-barrier"
    assert labels[new_rename + 1] == "parent-barrier"
    assert events[tree_sync][1].parent == package.parent
    assert events[tree_sync][1].name.endswith(".tmp")
    assert all(
        path in {package.parent, backup} for event, path in events if event == "parent-barrier"
    )


def test_final_rename_failure_restores_backup_then_barriers_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    events: list[str] = []
    real_forward_rename = json_store_module.rename_no_replace
    real_restore = json_store_module._rename_directory_no_replace

    def fail_final_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.name == package.name and destination_path.name == backup.name:
            events.append("package-to-backup")
        elif destination_path.name == package.name:
            events.append("temporary-to-package-failed")
            raise PermissionError("simulated final rename failure")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        events.append("restore-backup")
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_barrier(path: Path) -> None:
        barrier_path = Path(path)
        if barrier_path == package.parent:
            events.append("parent-barrier")
        elif barrier_path == backup:
            events.append("backup-marker-barrier")
        elif barrier_path == package:
            events.append("marker-cleanup-barrier")
        else:
            pytest.fail(f"unexpected barrier: {path}")

    def record_descriptor_barrier(_descriptor: int, display_path: Path) -> None:
        record_barrier(display_path)

    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None, raising=False)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        record_barrier,
        raising=False,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        record_descriptor_barrier,
    )
    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_final_rename)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )

    with pytest.raises(ProjectStoreError, match="simulated final rename failure"):
        store.save(Project(name="Uncommitted"), package, {})

    assert _project_name(package) == "Old commit"
    assert not backup.exists()
    assert events[:7] == [
        "parent-barrier",
        "package-to-backup",
        "parent-barrier",
        "temporary-to-package-failed",
        "backup-marker-barrier",
        "restore-backup",
        "parent-barrier",
    ]
    if "marker-cleanup-barrier" in events:
        assert events.index("parent-barrier", 4) < events.index("marker-cleanup-barrier")
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_failed_save_rollback_does_not_trust_replacement_parent_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    displaced_workspace = tmp_path / "displaced-workspace"
    displaced_backup = displaced_workspace / backup.name
    foreign_package = workspace / package.name
    foreign_sentinel = foreign_package / "foreign.txt"
    real_barrier = json_store_module.directory_durability_barrier
    real_rename = json_store_module.rename_no_replace
    swapped = False

    def replace_parent_after_backup_barrier(path: Path) -> None:
        nonlocal swapped
        real_barrier(path)
        if not swapped and Path(path) == workspace and backup.is_dir() and not package.exists():
            workspace.rename(displaced_workspace)
            workspace.mkdir()
            foreign_package.mkdir()
            foreign_sentinel.write_text("preserve foreign namespace", encoding="utf-8")
            swapped = True

    def fail_final_rename_after_parent_replacement(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if (
            swapped
            and Path(source).name.endswith(".tmp")
            and Path(destination).name == package.name
        ):
            raise PermissionError("simulated final rename failure after parent replacement")
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        replace_parent_after_backup_barrier,
    )
    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_final_rename_after_parent_replacement,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must not commit"), package, {})

    assert raised.value.code == "SAVE_FAILED"
    assert "could not restore its committed backup" in str(raised.value)
    assert "project package parent changed before recovery" in str(raised.value)
    assert swapped
    assert foreign_sentinel.read_text(encoding="utf-8") == "preserve foreign namespace"
    assert _project_name(displaced_backup) == "Old commit"
    assert not (displaced_workspace / package.name).exists()


def test_visible_rollback_barrier_failure_keeps_marker_for_fresh_load_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup, save_error = _leave_unconfirmed_visible_save_rollback(
        tmp_path,
        monkeypatch,
    )

    assert save_error.code == "SAVE_FAILED"
    assert "simulated final rename failure" in save_error.message
    assert _project_name(package) == "Old commit"
    assert not os.path.lexists(backup)
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)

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

    assert project.name == "Old commit"
    assert assets == {}
    assert events.index(("parent-barrier", package.parent)) < events.index(
        ("marker-detach", package)
    )
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_visible_rollback_retry_barrier_failure_retains_claimable_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, backup, save_error = _leave_unconfirmed_visible_save_rollback(
        tmp_path,
        monkeypatch,
    )

    assert save_error.code == "SAVE_FAILED"
    assert "simulated final rename failure" in save_error.message
    assert _project_name(package) == "Old commit"
    assert not os.path.lexists(backup)
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()

    def fail_retry_barrier(_descriptor: int, display_path: Path) -> None:
        assert Path(display_path) == package.parent
        raise OSError("simulated rollback retry barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_retry_barrier,
    )

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert raised.value.code == "RECOVERY_PUBLISH_UNKNOWN"
    assert _project_name(package) == "Old commit"
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(package)
    assert claim is not None
    claim.release(remove_marker=False)


def test_failed_save_restore_does_not_clobber_appearing_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    real_forward_rename = json_store_module.rename_no_replace
    real_restore = json_store_module._rename_directory_no_replace
    appeared_identity: tuple[int, int] | None = None

    def fail_final_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(destination).name == package.name and Path(source).name.endswith(".tmp"):
            raise PermissionError("simulated final rename failure")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def appear_before_restore(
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

    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_final_rename)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        appear_before_restore,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Uncommitted"), package, {})

    current = package.lstat()
    assert raised.value.code == "SAVE_FAILED"
    assert "could not restore its committed backup" in raised.value.message
    assert appeared_identity == (current.st_dev, current.st_ino)
    assert list(package.iterdir()) == []
    assert _project_name(backup) == "Old commit"
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


@pytest.mark.parametrize("boundary", ("backup", "canonical"))
def test_forward_save_rename_does_not_clobber_appearing_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace
    appeared_path: Path | None = None
    appeared_identity: tuple[int, int] | None = None

    def appear_at_boundary(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal appeared_path, appeared_identity
        source_path = Path(source)
        destination_path = Path(destination)
        is_target = (
            boundary == "backup"
            and source_path.name == package.name
            and destination_path.name == backup.name
        ) or (
            boundary == "canonical"
            and source_path.name.endswith(".tmp")
            and destination_path.name == package.name
        )
        if is_target:
            target = backup if boundary == "backup" else package
            target.mkdir()
            appeared = target.lstat()
            appeared_path = target
            appeared_identity = appeared.st_dev, appeared.st_ino
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        appear_at_boundary,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must not clobber"), package, {})

    assert raised.value.code == "SAVE_FAILED"
    assert appeared_path is not None
    current = appeared_path.lstat()
    assert appeared_identity == (current.st_dev, current.st_ino)
    assert list(appeared_path.iterdir()) == []
    if boundary == "backup":
        assert _project_name(package) == "Old commit"
    else:
        assert _project_name(backup) == "Old commit"
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_load_restores_interrupted_backup_then_barriers_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Recover me")
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    events: list[tuple[str, Path]] = []
    real_restore = json_store_module._rename_directory_no_replace

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        destination_path = package.parent / Path(destination).name
        events.append(("restore-backup", destination_path))
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_descriptor_barrier(_descriptor: int, display_path: Path) -> None:
        events.append(("parent-barrier", Path(display_path)))

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        record_descriptor_barrier,
    )

    restored, assets = store.load(package)

    assert restored.name == "Recover me"
    assert assets == {}
    assert events[:3] == [
        ("parent-barrier", backup),
        ("restore-backup", package),
        ("parent-barrier", package.parent),
    ]
    assert not backup.exists()


def test_save_rejects_package_directory_symlink_without_replacing_target(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    external = tmp_path / "external.nova"
    store.save(Project(name="External commit"), external, {})
    package = tmp_path / "alias.nova"
    try:
        package.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(ProjectStoreError):
        store.save(Project(name="Must be rejected"), package, {})

    assert package.is_symlink()
    assert _project_name(external) == "External commit"


def test_load_rejects_asset_symlink_without_reading_external_file(tmp_path: Path) -> None:
    store = JsonProjectStore()
    package = tmp_path / "object-workflow.nova"
    relative_path = "assets/source/source.png"
    project = Project(
        name="Linked asset",
        source_images=[
            SourceImage(
                original_filename="source.png",
                relative_asset_path=relative_path,
                media_type="image/png",
                width=1,
                height=1,
                byte_size=8,
                content_fingerprint=hashlib.sha256(b"original").hexdigest(),
            )
        ],
    )
    store.save(project, package, {relative_path: b"original"})
    asset = package / relative_path
    external = tmp_path / "external.png"
    external.write_bytes(b"external")
    asset.unlink()
    try:
        asset.symlink_to(external)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(ProjectStoreError):
        store.load(package)

    assert asset.is_symlink()
    assert external.read_bytes() == b"external"


@pytest.mark.parametrize("entry_kind", ("symlink", "fifo"))
def test_save_rejects_unsafe_interrupted_backup_without_moving_it(
    tmp_path: Path,
    entry_kind: str,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "object-workflow.nova"
    backup = package.with_name(f"{package.name}.backup")
    external = tmp_path / "external"
    external.mkdir()
    sentinel = external / "valuable.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    if entry_kind == "symlink":
        try:
            backup.symlink_to(external, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks are unavailable")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFOs are unavailable")
        os.mkfifo(backup)

    with pytest.raises(ProjectStoreError):
        store.save(Project(name="Must be rejected"), package, {})

    assert not package.exists()
    assert os.path.lexists(backup)
    if entry_kind == "symlink":
        assert backup.is_symlink()
    else:
        assert stat.S_ISFIFO(backup.lstat().st_mode)
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_backup_cleanup_failure_after_commit_does_not_report_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    real_remove_directory = ActiveDirectoryLease.remove_directory

    def fail_backup_cleanup(
        self: ActiveDirectoryLease,
        directory: Path | None = None,
    ) -> bool:
        target = self.directory if directory is None else Path(directory)
        if _is_backup_tombstone(package, target):
            raise OSError("simulated post-commit backup cleanup failure")
        return real_remove_directory(self, directory)

    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", fail_backup_cleanup)
    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None, raising=False)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        lambda _path: None,
        raising=False,
    )

    result = store.save(Project(name="New commit"), package, {})

    assert result is None
    assert _project_name(package) == "New commit"
    assert not backup.exists()
    assert len(_backup_tombstones(package)) == 1


def test_cleanup_barrier_failure_after_commit_does_not_report_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    real_remove_directory = ActiveDirectoryLease.remove_directory
    cleanup_finished = False
    cleanup_barriers = 0

    def record_backup_cleanup(
        self: ActiveDirectoryLease,
        directory: Path | None = None,
    ) -> bool:
        nonlocal cleanup_finished
        target = self.directory if directory is None else Path(directory)
        removed = real_remove_directory(self, directory)
        if _is_backup_tombstone(package, target) and removed:
            cleanup_finished = True
        return removed

    def fail_cleanup_barrier(_path: Path) -> None:
        nonlocal cleanup_barriers
        if cleanup_finished:
            cleanup_barriers += 1
            raise OSError("simulated post-commit cleanup barrier failure")

    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", record_backup_cleanup)
    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None, raising=False)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_cleanup_barrier,
        raising=False,
    )

    result = store.save(Project(name="New commit"), package, {})

    assert result is None
    assert cleanup_barriers >= 1
    assert _project_name(package) == "New commit"


@pytest.mark.parametrize("target_name", ("not-a-package", "ordinary-directory"))
def test_save_rejects_non_nova_target_without_mutating_parent(
    tmp_path: Path,
    target_name: str,
) -> None:
    store = JsonProjectStore()
    target = tmp_path / target_name
    if target_name == "ordinary-directory":
        target.mkdir()
        (target / "valuable.bin").write_bytes(b"preserve")
    before = _plain_tree_snapshot(tmp_path)

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must be rejected"), target, {})

    assert raised.value.code == "INVALID_PACKAGE_PATH"
    assert _plain_tree_snapshot(tmp_path) == before


def test_save_rejects_dot_target_without_mutating_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    sentinel = tmp_path / "valuable.bin"
    sentinel.write_bytes(b"preserve")
    before = _plain_tree_snapshot(tmp_path)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must be rejected"), Path("."), {})

    assert raised.value.code == "INVALID_PACKAGE_PATH"
    assert _plain_tree_snapshot(tmp_path) == before


def test_save_rejects_ordinary_nova_directory_without_mutating_its_tree(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "ordinary-directory.nova"
    package.mkdir()
    (package / "valuable.bin").write_bytes(b"preserve")
    before = _plain_tree_snapshot(package)

    with pytest.raises(ProjectStoreError):
        store.save(Project(name="Must be rejected"), package, {})

    assert _plain_tree_snapshot(package) == before
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_save_rejects_main_schema_package_without_mutating_original_tree(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "main-project.nova"
    media = package / "media"
    media.mkdir(parents=True)
    manifest_bytes = b'{"schema_version":"1.0","name":"Main project"}\n'
    (package / "manifest.json").write_bytes(manifest_bytes)
    (media / "valuable.bin").write_bytes(b"main-project-payload")
    before = _plain_tree_snapshot(package)

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Object Workflow overwrite"), package, {})

    assert raised.value.code == "UNSUPPORTED_SCHEMA"
    assert _plain_tree_snapshot(package) == before
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_save_rejects_missing_referenced_asset_before_temp_or_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    before = _plain_tree_snapshot(package)
    relative_path = "assets/source/missing.png"
    project = Project(
        name="Incomplete snapshot",
        source_images=[
            SourceImage(
                original_filename="missing.png",
                relative_asset_path=relative_path,
                media_type="image/png",
                width=1,
                height=1,
                byte_size=7,
                content_fingerprint="sha256:missing",
            )
        ],
    )
    monkeypatch.setattr(
        json_store_module.ActiveDirectoryLease,
        "create",
        lambda _path: pytest.fail("temporary lease was created before validation"),
    )
    monkeypatch.setattr(
        json_store_module.os,
        "replace",
        lambda _source, _destination: pytest.fail("namespace swap happened before validation"),
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(project, package, {})

    assert raised.value.code == "MISSING_ASSET"
    assert _plain_tree_snapshot(package) == before
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_save_rejects_normalized_asset_alias_collision_before_temp_or_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    before = _plain_tree_snapshot(package)
    monkeypatch.setattr(
        json_store_module.ActiveDirectoryLease,
        "create",
        lambda _path: pytest.fail("temporary lease was created before validation"),
    )
    monkeypatch.setattr(
        json_store_module.os,
        "replace",
        lambda _source, _destination: pytest.fail("namespace swap happened before validation"),
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(
            Project(name="Aliased assets"),
            package,
            {
                "assets/source/collision.png": b"first",
                "assets\\source\\collision.png": b"second",
            },
        )

    assert raised.value.code == "INVALID_ASSET_PATH"
    assert _plain_tree_snapshot(package) == before
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


@pytest.mark.parametrize("entry_kind", ("symlink", "fifo"))
def test_load_rejects_unsafe_manifest_without_reading_or_replacing_it(
    tmp_path: Path,
    entry_kind: str,
) -> None:
    store, package = _seed_package(tmp_path)
    manifest = package / "manifest.json"
    manifest.unlink()
    external = tmp_path / "external-manifest.json"
    external.write_bytes(b"external data must not be read")
    if entry_kind == "symlink":
        try:
            manifest.symlink_to(external)
        except OSError:
            pytest.skip("symlinks are unavailable")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFOs are unavailable")
        os.mkfifo(manifest)

    with pytest.raises(ProjectStoreError) as raised:
        store.load(package)

    assert raised.value.code == "LOAD_FAILED"
    assert os.path.lexists(manifest)
    if entry_kind == "symlink":
        assert manifest.is_symlink()
        assert os.readlink(manifest) == str(external)
    else:
        assert stat.S_ISFIFO(manifest.lstat().st_mode)
    assert external.read_bytes() == b"external data must not be read"


def test_final_rename_barrier_failure_preserves_new_package_and_old_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    real_forward_rename = json_store_module.rename_no_replace
    final_rename_visible = False

    def record_forward_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal final_rename_visible
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        source_path = Path(source)
        if Path(destination).name == package.name and source_path.name.endswith(".tmp"):
            final_rename_visible = True

    def fail_final_rename_barrier(path: Path) -> None:
        if final_rename_visible and Path(path) == package.parent:
            raise OSError("simulated final rename parent barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        record_forward_rename,
    )
    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_final_rename_barrier,
    )

    with pytest.raises(ProjectStoreError, match="final rename parent barrier failure") as raised:
        store.save(Project(name="New commit"), package, {})

    assert raised.value.code == "SAVE_COMMIT_UNKNOWN"
    assert _project_name(package) == "New commit"
    assert _project_name(backup) == "Old commit"


def test_final_rename_error_after_visible_move_is_commit_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def move_then_report_error(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(destination).name == package.name and Path(source).name.endswith(".tmp"):
            raise OSError("simulated error after visible final rename")

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        move_then_report_error,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Visible uncertain commit"), package, {})

    assert raised.value.code == "SAVE_COMMIT_UNKNOWN"
    assert _project_name(package) == "Visible uncertain commit"
    assert _project_name(backup) == "Old commit"
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_temporary_tree_sync_interrupt_cleans_lease_and_preserves_old_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    created_leases: list[ActiveDirectoryLease] = []
    real_create = ActiveDirectoryLease.create
    interruption = KeyboardInterrupt("simulated temporary tree sync cancellation")

    def record_create(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        lease = real_create(directory, purpose=purpose)
        created_leases.append(lease)
        return lease

    def interrupt_temporary_sync(_path: Path) -> None:
        raise interruption

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "create",
        classmethod(record_create),
    )
    monkeypatch.setattr(json_store_module, "sync_directory_tree", interrupt_temporary_sync)

    with pytest.raises(KeyboardInterrupt) as raised:
        store.save(Project(name="Cancelled before namespace swap"), package, {})

    assert raised.value is interruption
    assert len(created_leases) == 1
    assert not created_leases[0].active
    assert _project_name(package) == "Old commit"
    assert not backup.exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_final_rename_interrupt_after_visible_move_unlocks_new_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    created_leases: list[ActiveDirectoryLease] = []
    real_create = ActiveDirectoryLease.create
    real_rename = json_store_module.rename_no_replace
    interruption = KeyboardInterrupt("simulated cancellation after visible final rename")

    def record_create(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        lease = real_create(directory, purpose=purpose)
        created_leases.append(lease)
        return lease

    def move_then_interrupt(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(destination).name == package.name and Path(source).name.endswith(".tmp"):
            raise interruption

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "create",
        classmethod(record_create),
    )
    monkeypatch.setattr(json_store_module, "rename_no_replace", move_then_interrupt)

    with pytest.raises(KeyboardInterrupt) as raised:
        store.save(Project(name="Visible cancelled commit"), package, {})

    assert raised.value is interruption
    assert len(created_leases) == 1
    assert not created_leases[0].active
    assert _project_name(package) == "Visible cancelled commit"
    assert _project_name(backup) == "Old commit"
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_final_marker_detach_gap_never_reports_foreign_canonical_as_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    foreign = tmp_path / "foreign-during-final-detach.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve final foreign package", encoding="utf-8")
    displaced_new = tmp_path / "displaced-new-during-detach.nova"
    real_detach = ActiveDirectoryLease.detach_marker_at
    replacement_installed = False

    def replace_before_final_detach(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        nonlocal replacement_installed
        if self.directory.name.endswith(".tmp") and not replacement_installed:
            os.replace(package, displaced_new)
            os.replace(foreign, package)
            replacement_installed = True
        return real_detach(
            self,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "detach_marker_at",
        replace_before_final_detach,
    )

    with pytest.raises(ProjectStoreError, match="commit finalization") as raised:
        store.save(Project(name="Must not report foreign canonical success"), package, {})

    assert raised.value.code == "SAVE_COMMIT_UNKNOWN"
    assert replacement_installed
    assert (package / foreign_sentinel.name).read_text(encoding="utf-8") == (
        "preserve final foreign package"
    )
    assert _project_name(package) == "Old commit"
    assert _project_name(displaced_new) == "Must not report foreign canonical success"
    assert backup.is_dir()


def test_final_release_gap_never_reports_foreign_canonical_as_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    foreign = tmp_path / "foreign-during-final-release.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve release-gap replacement", encoding="utf-8")
    displaced_new = tmp_path / "displaced-new-during-release.nova"
    real_release = ActiveDirectoryLease.release
    replacement_installed = False

    def replace_during_final_release(
        self: ActiveDirectoryLease,
        *,
        marker_directory: Path | None = None,
        remove_marker: bool = True,
    ) -> None:
        nonlocal replacement_installed
        if (
            self.directory.name.endswith(".tmp")
            and not remove_marker
            and self.active
            and not replacement_installed
        ):
            os.replace(package, displaced_new)
            os.replace(foreign, package)
            replacement_installed = True
        real_release(
            self,
            marker_directory=marker_directory,
            remove_marker=remove_marker,
        )

    monkeypatch.setattr(ActiveDirectoryLease, "release", replace_during_final_release)

    with pytest.raises(ProjectStoreError, match="releasing commit lease") as raised:
        store.save(Project(name="Must not report release-gap success"), package, {})

    assert raised.value.code == "SAVE_COMMIT_UNKNOWN"
    assert replacement_installed
    assert (package / foreign_sentinel.name).read_text(encoding="utf-8") == (
        "preserve release-gap replacement"
    )
    assert _project_name(package) == "Old commit"
    assert _project_name(displaced_new) == "Must not report release-gap success"
    assert backup.is_dir()


def test_commit_release_interrupt_is_settled_inside_transaction_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    created_leases: list[ActiveDirectoryLease] = []
    real_create = ActiveDirectoryLease.create
    real_release = ActiveDirectoryLease.release
    interruption = KeyboardInterrupt("simulated cancellation before commit lease release")
    interrupted = False

    def record_create(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        lease = real_create(directory, purpose=purpose)
        created_leases.append(lease)
        return lease

    def interrupt_commit_release(
        self: ActiveDirectoryLease,
        *,
        marker_directory: Path | None = None,
        remove_marker: bool = True,
    ) -> None:
        nonlocal interrupted
        if not interrupted and not remove_marker and self.active:
            interrupted = True
            raise interruption
        real_release(
            self,
            marker_directory=marker_directory,
            remove_marker=remove_marker,
        )

    monkeypatch.setattr(ActiveDirectoryLease, "create", classmethod(record_create))
    monkeypatch.setattr(ActiveDirectoryLease, "release", interrupt_commit_release)

    with pytest.raises(KeyboardInterrupt) as raised:
        store.save(Project(name="Committed before release cancellation"), package, {})

    assert raised.value is interruption
    assert len(created_leases) == 1
    assert not created_leases[0].active
    assert _project_name(package) == "Committed before release cancellation"
    assert _project_name(backup) == "Old commit"
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active

    restored, assets = JsonProjectStore().load(package)
    assert restored.name == "Committed before release cancellation"
    assert assets == {}
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_next_save_confirms_canonical_before_deleting_commit_unknown_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Visible commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    events: list[tuple[str, Path]] = []
    real_rename = json_store_module.rename_no_replace

    def record_tree_sync(path: Path) -> None:
        events.append(("tree-sync", Path(path)))

    def record_barrier(path: Path) -> None:
        events.append(("parent-barrier", Path(path)))

    def record_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path == backup and _is_backup_tombstone(package, destination_path):
            events.append(("backup-retire", destination_path))
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree_sync)
    monkeypatch.setattr(json_store_module, "directory_durability_barrier", record_barrier)
    monkeypatch.setattr(json_store_module, "rename_no_replace", record_rename)

    store.save(Project(name="Following commit"), package, {})

    first_retirement = next(
        index for index, (event, _path) in enumerate(events) if event == "backup-retire"
    )
    canonical_sync = events.index(("tree-sync", package))
    assert canonical_sync < first_retirement
    assert ("parent-barrier", package.parent) in events[canonical_sync + 1 : first_retirement]
    assert _project_name(package) == "Following commit"
