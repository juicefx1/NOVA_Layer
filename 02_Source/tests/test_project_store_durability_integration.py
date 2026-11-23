from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from test_domain import make_project

import nova_layer.adapters.persistence.json_store as json_store_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.adapters.persistence.json_store import (
    JsonProjectStore,
    ProjectStoreError,
    RecoveryJournalPolicy,
    RecoveryPublicationState,
)
from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease

_SAVE_PUBLISH_PURPOSE = "project_save_publish"
_RECOVERY_PUBLISH_PURPOSE = "project_recovery_publish"
_SAVE_PUBLISH_PURPOSES = frozenset({_SAVE_PUBLISH_PURPOSE})
_RECOVERY_PUBLISH_PURPOSES = frozenset({_RECOVERY_PUBLISH_PURPOSE})


def _project_name(package: Path) -> str:
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(manifest, dict)
    name = manifest["name"]
    assert isinstance(name, str)
    return name


def _seed_package(tmp_path: Path) -> tuple[JsonProjectStore, Path]:
    store = JsonProjectStore()
    project = make_project()
    package = tmp_path / project.package_name
    store.save(project, package)
    return store, package


def test_success_cleanup_preserves_replacement_recovery_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    updated = make_project()
    updated.name = "Committed while recovery changes"
    recovery = store.recovery_path(package)
    recovery.write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    owned_identity = (recovery.stat().st_dev, recovery.stat().st_ino)
    foreign_payload = b'{"owner":"external-cleanup"}\n'
    foreign = recovery.with_name(f".{recovery.name}.foreign")
    foreign.write_bytes(foreign_payload)
    foreign_identity = (foreign.stat().st_dev, foreign.stat().st_ino)
    real_retire = store._retire_backup_for_cleanup
    replacement_installed = False

    def retire_then_replace_recovery(
        package_path: Path,
        backup_path: Path,
        *,
        expected_identity: tuple[int, int],
    ) -> None:
        nonlocal replacement_installed
        real_retire(
            package_path,
            backup_path,
            expected_identity=expected_identity,
        )
        if not replacement_installed:
            os.replace(foreign, recovery)
            replacement_installed = True

    monkeypatch.setattr(store, "_retire_backup_for_cleanup", retire_then_replace_recovery)

    assert (
        store.save(
            updated,
            package,
            recovery_policy=RecoveryJournalPolicy.REUSE_MATCHING,
        )
        == package
    )

    assert replacement_installed
    assert _project_name(package) == updated.name
    assert recovery.read_bytes() == foreign_payload
    assert (recovery.stat().st_dev, recovery.stat().st_ino) == foreign_identity
    assert foreign_identity != owned_identity
    assert not tuple(package.parent.glob(f".{recovery.name}.*.cleanup-quarantine"))


def test_success_cleanup_preserves_both_recoveries_when_foreign_claim_cannot_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    updated = make_project()
    updated.name = "Committed with competing cleanup writers"
    recovery = store.recovery_path(package)
    recovery.write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    first_foreign_payload = b'{"owner":"first-foreign"}\n'
    second_foreign_payload = b'{"owner":"second-foreign"}\n'
    first_foreign = recovery.with_name(f".{recovery.name}.first-foreign")
    second_foreign = recovery.with_name(f".{recovery.name}.second-foreign")
    first_foreign.write_bytes(first_foreign_payload)
    second_foreign.write_bytes(second_foreign_payload)
    real_rename = json_store_module._rename_recovery_cleanup_no_replace
    claim_started = False

    def replace_around_cleanup_claim(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal claim_started
        if not claim_started:
            claim_started = True
            os.replace(first_foreign, recovery)
            real_rename(
                source,
                destination,
                source_dir_fd=source_dir_fd,
                destination_dir_fd=destination_dir_fd,
            )
            os.replace(second_foreign, recovery)
            return
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_cleanup_no_replace",
        replace_around_cleanup_claim,
    )

    assert (
        store.save(
            updated,
            package,
            recovery_policy=RecoveryJournalPolicy.REUSE_MATCHING,
        )
        == package
    )

    quarantines = tuple(package.parent.glob(f".{recovery.name}.*.cleanup-quarantine"))
    assert claim_started
    assert _project_name(package) == updated.name
    assert recovery.read_bytes() == second_foreign_payload
    assert len(quarantines) == 1
    assert quarantines[0].read_bytes() == first_foreign_payload


def test_success_cleanup_removes_exact_reused_recovery_via_quarantine(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    updated = make_project()
    updated.name = "Committed exact recovery"
    recovery = store.recovery_path(package)
    recovery.write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    assert (
        store.save(
            updated,
            package,
            recovery_policy=RecoveryJournalPolicy.REUSE_MATCHING,
        )
        == package
    )

    assert _project_name(package) == updated.name
    assert not recovery.exists()
    assert not tuple(package.parent.glob(f".{recovery.name}.*.cleanup-quarantine"))


def test_default_pre_recovery_sync_uses_full_package_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    synced_trees: list[Path] = []

    def record_tree(path: Path) -> None:
        synced_trees.append(path)

    def unexpected_incremental_sync(_root: Path, _paths: tuple[str, ...]) -> None:
        pytest.fail("the default save contract must use the conservative full fallback")

    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree)
    monkeypatch.setattr(
        json_store_module,
        "sync_package_paths",
        unexpected_incremental_sync,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        lambda _path: None,
    )
    updated = make_project()
    updated.name = "Default full fallback"

    assert store.save(updated, package) == package

    assert synced_trees[0] == package
    assert len(synced_trees) == 2
    assert synced_trees[1].parent == package.parent
    assert synced_trees[1].name.endswith(".tmp")


def test_empty_pre_recovery_sync_paths_skips_source_package_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    synced_trees: list[Path] = []
    incremental_calls: list[tuple[Path, tuple[str, ...]]] = []

    monkeypatch.setattr(
        json_store_module,
        "sync_directory_tree",
        synced_trees.append,
    )
    monkeypatch.setattr(
        json_store_module,
        "sync_package_paths",
        lambda root, paths: incremental_calls.append((root, tuple(paths))),
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        lambda _path: None,
    )
    updated = make_project()
    updated.name = "Manifest-only edit"

    assert store.save(updated, package, pre_recovery_sync_paths=()) == package

    assert incremental_calls == []
    assert package not in synced_trees
    assert len(synced_trees) == 1
    assert synced_trees[0].parent == package.parent
    assert synced_trees[0].name.endswith(".tmp")


def test_nonempty_pre_recovery_sync_paths_run_incrementally_before_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    relative_paths = ("masks/new-mask.png", "renders/v0002")
    recovery = store.recovery_path(package)
    events: list[tuple[str, object]] = []
    real_replace = os.replace

    def record_incremental(root: Path, paths: tuple[str, ...]) -> None:
        events.append(("incremental", (root, tuple(paths))))

    def record_tree(path: Path) -> None:
        events.append(("tree", path))

    def record_barrier(path: Path) -> None:
        events.append(("barrier", path))

    def record_replace(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        if Path(destination) == recovery or (
            dst_dir_fd is not None and Path(destination).name == recovery.name
        ):
            events.append(("recovery-rename", recovery))
        real_replace(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "sync_package_paths", record_incremental)
    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        record_barrier,
    )
    monkeypatch.setattr(json_store_module.os, "replace", record_replace)
    updated = make_project()
    updated.name = "Incremental asset edit"

    assert (
        store.save(
            updated,
            package,
            pre_recovery_sync_paths=relative_paths,
        )
        == package
    )

    assert events[:3] == [
        ("incremental", (package, relative_paths)),
        ("barrier", package.parent),
        ("recovery-rename", recovery),
    ]
    assert ("tree", package) not in events


def test_incremental_pre_recovery_sync_failure_keeps_old_commit_and_no_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    recovery = store.recovery_path(package)
    backup = package.with_name(f"{package.name}.backup")

    def fail_incremental_sync(_root: Path, _paths: tuple[str, ...]) -> None:
        raise OSError("simulated incremental asset sync failure")

    monkeypatch.setattr(
        json_store_module,
        "sync_package_paths",
        fail_incremental_sync,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        lambda _path: None,
    )
    updated = make_project()
    updated.name = "Must not reach recovery"

    with pytest.raises(ProjectStoreError, match="incremental asset sync failure") as caught:
        store.save(
            updated,
            package,
            pre_recovery_sync_paths=("masks/new-mask.png",),
        )

    assert not caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.NONE
    assert _project_name(package) == old_name
    assert not recovery.exists()
    assert not backup.exists()


def test_save_orders_durability_barriers_around_directory_swaps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
    events: list[str] = []
    real_replace = os.replace
    real_forward_rename = json_store_module.rename_no_replace

    def record_replace(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        destination_path = Path(destination)
        if destination_path == recovery or (
            dst_dir_fd is not None and destination_path.name == recovery.name
        ):
            events.append("recovery-rename")
        real_replace(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )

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
            events.append("package-to-backup")
        elif destination_path.name == package.name:
            events.append("temporary-to-package")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_tree(path: Path) -> None:
        if path == package:
            events.append("current-tree-sync")
            return
        assert path.parent == package.parent
        assert path.name.startswith(f"{package.name}.")
        assert path.name.endswith(".tmp")
        events.append("temporary-tree-sync")

    def record_barrier(path: Path) -> None:
        assert path == package.parent
        events.append("parent-barrier")

    monkeypatch.setattr(json_store_module.os, "replace", record_replace)
    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        record_forward_rename,
    )
    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        record_barrier,
    )
    updated = make_project()
    updated.name = "Durably ordered"
    assert store.save(updated, package) == package

    assert events[:10] == [
        "current-tree-sync",
        "parent-barrier",
        "recovery-rename",
        "parent-barrier",
        "temporary-tree-sync",
        "parent-barrier",
        "package-to-backup",
        "parent-barrier",
        "temporary-to-package",
        "parent-barrier",
    ]


def test_tree_sync_failure_preserves_old_package_and_commits_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)

    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        lambda _path: None,
    )

    def fail_tree_sync(path: Path) -> None:
        if path != package:
            raise OSError("simulated temporary tree sync failure")

    monkeypatch.setattr(json_store_module, "sync_directory_tree", fail_tree_sync)
    updated = make_project()
    updated.name = "Recovery-only edit"

    with pytest.raises(ProjectStoreError, match="tree sync failure") as caught:
        store.save(updated, package)

    assert caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
    assert _project_name(package) == old_name
    assert not backup.exists()
    assert recovery.is_file()
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name


def test_recovery_barrier_failure_does_not_start_package_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
    barrier_calls = 0

    def fail_recovery_barrier(_path: Path) -> None:
        nonlocal barrier_calls
        barrier_calls += 1
        if barrier_calls == 2:
            raise OSError("simulated recovery barrier failure")

    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_recovery_barrier,
    )
    updated = make_project()
    updated.name = "Published recovery only"

    with pytest.raises(ProjectStoreError, match="recovery barrier failure") as caught:
        store.save(updated, package)

    assert caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.NAMESPACE_PUBLISHED
    assert barrier_calls == 2
    assert _project_name(package) == old_name
    assert not backup.exists()
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name


def test_recovery_rename_error_after_visibility_retains_exact_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    recovery = store.recovery_path(package)
    real_replace = json_store_module.os.replace

    def publish_then_fail(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        real_replace(
            source,
            destination,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )
        if Path(destination) == recovery or (
            dst_dir_fd is not None and Path(destination).name == recovery.name
        ):
            raise OSError("simulated post-publication recovery rename failure")

    monkeypatch.setattr(json_store_module.os, "replace", publish_then_fail)
    updated = make_project()
    updated.name = "Visible recovery rename"

    with pytest.raises(ProjectStoreError, match="post-publication") as caught:
        store.save(updated, package)

    assert caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.NAMESPACE_PUBLISHED
    assert _project_name(package) == old_name
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name
    assert not list(package.parent.glob(f".{recovery.name}.*.tmp"))


def test_final_directory_rename_failure_restores_backup_then_barriers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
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
            raise PermissionError("simulated final package rename failure")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        **kwargs: int | None,
    ) -> None:
        events.append("restore-backup")
        real_restore(source, destination, **kwargs)

    def record_barrier(path: Path) -> None:
        if path == package.parent:
            events.append("parent-barrier")
            return
        if path == package:
            events.append("package-cleanup-barrier")
            return
        pytest.fail(f"unexpected barrier: {path}")

    def record_descriptor_barrier(descriptor: int, display_path: Path) -> None:
        del descriptor
        if display_path == backup:
            events.append("backup-marker-barrier")
            return
        if display_path == package.parent:
            events.append("parent-descriptor-barrier")
            return
        pytest.fail(f"unexpected descriptor barrier: {display_path}")

    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_final_rename)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        record_barrier,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        record_descriptor_barrier,
    )
    updated = make_project()
    updated.name = "Rename must not commit"

    with pytest.raises(ProjectStoreError, match="final package rename failure") as caught:
        store.save(updated, package)

    assert caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
    assert _project_name(package) == old_name
    assert not backup.exists()
    rollback_start = events.index("temporary-to-package-failed") + 1
    assert events[rollback_start : rollback_start + 3] == [
        "backup-marker-barrier",
        "restore-backup",
        "parent-descriptor-barrier",
    ]


def test_failed_save_restore_does_not_clobber_appearing_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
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
            raise PermissionError("simulated final package rename failure")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def appear_before_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        **kwargs: int | None,
    ) -> None:
        nonlocal appeared_identity
        package.mkdir()
        appeared = package.lstat()
        appeared_identity = appeared.st_dev, appeared.st_ino
        real_restore(source, destination, **kwargs)

    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_final_rename)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        appear_before_restore,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(make_project(), package)

    current = package.lstat()
    assert "could not restore its committed backup" in str(raised.value)
    assert appeared_identity == (current.st_dev, current.st_ino)
    assert list(package.iterdir()) == []
    assert _project_name(backup) == old_name
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


@pytest.mark.parametrize("boundary", ("backup", "canonical"))
def test_forward_save_rename_does_not_clobber_appearing_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    target = backup if boundary == "backup" else package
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

    updated = make_project()
    updated.name = "Must not clobber"
    with pytest.raises(ProjectStoreError, match="could not save project"):
        store.save(updated, package)

    assert appeared_path is not None
    current = appeared_path.lstat()
    assert appeared_identity == (current.st_dev, current.st_ino)
    assert list(appeared_path.iterdir()) == []
    if boundary == "backup":
        assert _project_name(package) == old_name
    else:
        assert _project_name(backup) == old_name
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_final_commit_barrier_failure_preserves_new_package_backup_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
    barrier_calls = 0

    def fail_final_commit_barrier(path: Path) -> None:
        nonlocal barrier_calls
        assert path == package.parent
        barrier_calls += 1
        if barrier_calls == 5:
            raise OSError("simulated final commit barrier failure")

    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_final_commit_barrier,
    )
    updated = make_project()
    updated.name = "Visible but uncertain commit"

    with pytest.raises(ProjectStoreError, match="final commit barrier failure") as caught:
        store.save(updated, package)

    assert caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
    assert barrier_calls == 5
    assert _project_name(package) == updated.name
    assert _project_name(backup) == old_name
    assert recovery.is_file()
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name


def test_final_rename_error_after_visible_move_is_commit_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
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
    updated = make_project()
    updated.name = "Visible uncertain commit"

    with pytest.raises(ProjectStoreError, match="visible.*durability") as caught:
        store.save(updated, package)

    assert caught.value.recovery_committed
    assert caught.value.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
    assert _project_name(package) == updated.name
    assert _project_name(backup) == old_name
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))


def test_temporary_tree_sync_interrupt_cleans_lease_and_preserves_old_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
    created_leases: list[ActiveDirectoryLease] = []
    real_create = ActiveDirectoryLease.create
    interruption = KeyboardInterrupt("simulated temporary tree sync cancellation")

    def record_create(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        assert purpose == _SAVE_PUBLISH_PURPOSE
        lease = real_create(directory, purpose=purpose)
        created_leases.append(lease)
        return lease

    def interrupt_temporary_sync(path: Path) -> None:
        if Path(path) != package:
            raise interruption

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "create",
        classmethod(record_create),
    )
    monkeypatch.setattr(json_store_module, "sync_directory_tree", interrupt_temporary_sync)
    updated = make_project()
    updated.name = "Cancelled before namespace swap"

    with pytest.raises(KeyboardInterrupt) as raised:
        store.save(updated, package)

    assert raised.value is interruption
    assert len(created_leases) == 1
    assert not created_leases[0].active
    assert _project_name(package) == old_name
    assert not backup.exists()
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_final_rename_interrupt_after_visible_move_unlocks_new_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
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
        assert purpose == _SAVE_PUBLISH_PURPOSE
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
    updated = make_project()
    updated.name = "Visible cancelled commit"

    with pytest.raises(KeyboardInterrupt) as raised:
        store.save(updated, package)

    assert raised.value is interruption
    assert len(created_leases) == 1
    assert not created_leases[0].active
    assert _project_name(package) == updated.name
    assert _project_name(backup) == old_name
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_commit_release_interrupt_is_settled_inside_transaction_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    old_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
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
        assert purpose == _SAVE_PUBLISH_PURPOSE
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
    updated = make_project()
    updated.name = "Committed before release cancellation"

    with pytest.raises(KeyboardInterrupt) as raised:
        store.save(updated, package)

    assert raised.value is interruption
    assert len(created_leases) == 1
    assert not created_leases[0].active
    assert _project_name(package) == updated.name
    assert _project_name(backup) == old_name
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert not list(tmp_path.glob(f"{package.name}.*.tmp"))
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active
    assert JsonProjectStore().load(package).name == updated.name
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_save_serializes_one_snapshot_for_recovery_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    recovery = store.recovery_path(package)
    updated = make_project()
    updated.name = "Mutable input"
    project_type = type(updated)
    original_model_dump = project_type.model_dump
    dump_calls = 0
    barrier_calls = 0

    def changing_model_dump(self: object, *args: object, **kwargs: object) -> dict[str, object]:
        nonlocal dump_calls
        dump_calls += 1
        dumped = original_model_dump(self, *args, **kwargs)
        dumped["name"] = f"snapshot-{dump_calls}"
        return dumped

    def fail_final_commit_barrier(_path: Path) -> None:
        nonlocal barrier_calls
        barrier_calls += 1
        if barrier_calls == 5:
            raise OSError("retain both serialized documents")

    monkeypatch.setattr(project_type, "model_dump", changing_model_dump)
    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_final_commit_barrier,
    )

    with pytest.raises(ProjectStoreError, match="retain both"):
        store.save(updated, package)

    recovery_document = json.loads(recovery.read_text(encoding="utf-8"))
    manifest_document = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert dump_calls == 1
    assert recovery_document == manifest_document
    assert manifest_document["name"] == "snapshot-1"


def test_interrupted_backup_restore_is_followed_by_parent_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    expected_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    events: list[str] = []
    real_restore = json_store_module._rename_directory_no_replace
    descriptors: list[tuple[int | None, int | None]] = []

    def record_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        events.append("restore-backup")
        descriptors.append((source_dir_fd, destination_dir_fd))
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    barrier_descriptors: list[tuple[int, Path]] = []

    def record_barrier(descriptor: int, display_path: Path) -> None:
        barrier_descriptors.append((descriptor, display_path))
        if display_path == backup:
            events.append("backup-marker-barrier")
            return
        if display_path == package.parent:
            events.append("parent-barrier")
            return
        pytest.fail(f"unexpected descriptor barrier: {display_path}")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        record_barrier,
    )

    restored = store.load(package)

    assert restored.name == expected_name
    assert events[:3] == [
        "backup-marker-barrier",
        "restore-backup",
        "parent-barrier",
    ]
    assert len(descriptors) == 1
    assert descriptors[0][0] is not None
    assert descriptors[0][0] == descriptors[0][1]
    assert len(barrier_descriptors) == 2
    assert barrier_descriptors[0][1] == backup
    assert barrier_descriptors[1] == (descriptors[0][0], package.parent)
    assert not backup.exists()


def test_interrupted_restore_rejects_replaced_parent_after_pinned_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace)
    expected_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    displaced_workspace = tmp_path / "displaced-workspace"
    real_restore = json_store_module._rename_directory_no_replace

    def replace_parent_after_restore(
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
        workspace.rename(displaced_workspace)
        workspace.mkdir()

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        replace_parent_after_restore,
    )

    with pytest.raises(
        ProjectStoreError,
        match="changed before confirmation|parent changed during backup restore",
    ):
        store.load(package)

    restored = displaced_workspace / package.name
    assert _project_name(restored) == expected_name
    assert not (displaced_workspace / backup.name).exists()
    assert list(workspace.iterdir()) == []


def test_interrupted_backup_restore_does_not_clobber_appearing_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    expected_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    real_restore = json_store_module._rename_directory_no_replace
    appeared_identity: tuple[int, int] | None = None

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
        appeared_identity = appeared.st_dev, appeared.st_ino
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        appear_before_restore,
    )

    with pytest.raises(ProjectStoreError, match="could not restore interrupted save backup"):
        store.load(package)

    current = package.lstat()
    assert appeared_identity == (current.st_dev, current.st_ino)
    assert list(package.iterdir()) == []
    assert _project_name(backup) == expected_name


def test_interrupted_backup_symlink_is_rejected_without_following_target(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    external = tmp_path / "external.nova"
    os.replace(package, external)
    backup = package.with_name(f"{package.name}.backup")
    try:
        backup.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(ProjectStoreError, match="not a real directory"):
        store.load(package)

    assert backup.is_symlink()
    assert external.is_dir()
    assert not package.exists()


def test_cleanup_barrier_failure_after_commit_does_not_report_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    barrier_calls = 0

    def fail_cleanup_barriers(_path: Path) -> None:
        nonlocal barrier_calls
        barrier_calls += 1
        if barrier_calls > 5:
            raise OSError("simulated post-commit cleanup barrier failure")

    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_cleanup_barriers,
    )
    updated = make_project()
    updated.name = "Committed before cleanup"

    assert store.save(updated, package) == package
    assert barrier_calls > 5
    assert _project_name(package) == updated.name


def test_interrupted_backup_publish_barrier_failure_leaves_retry_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    committed_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    real_restore = json_store_module._rename_directory_no_replace
    restore_visible = False

    def record_visible_restore(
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

    def fail_parent_confirmation(descriptor: int, display_path: Path) -> None:
        del descriptor
        if restore_visible and Path(display_path) == package.parent:
            raise OSError("simulated interrupted-backup publish barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_visible_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_parent_confirmation,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.load(package)

    assert str(raised.value).startswith("RECOVERY_PUBLISH_UNKNOWN: ")
    assert restore_visible
    assert _project_name(package) == committed_name
    assert not backup.exists()
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(
        package,
        required_purposes=_RECOVERY_PUBLISH_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)


def test_fresh_store_retries_marked_backup_publish_before_detaching_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    committed_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    real_restore = json_store_module._rename_directory_no_replace
    restore_visible = False

    def record_visible_restore(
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

    def fail_first_confirmation(descriptor: int, display_path: Path) -> None:
        del descriptor
        if restore_visible and Path(display_path) == package.parent:
            raise OSError("simulated first interrupted-backup barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_visible_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_first_confirmation,
    )
    with pytest.raises(ProjectStoreError):
        store.load(package)

    events: list[tuple[str, Path]] = []
    real_detach_at = ActiveDirectoryLease.detach_marker_at

    def record_retry_confirmation(descriptor: int, display_path: Path) -> None:
        del descriptor
        events.append(("parent-barrier", Path(display_path)))

    def record_marker_detach_at(
        self: ActiveDirectoryLease,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        events.append(("marker-detach", package))
        return real_detach_at(
            self,
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        record_retry_confirmation,
    )
    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker_at", record_marker_detach_at)

    restored = JsonProjectStore().load(package)

    assert restored.name == committed_name
    assert events.index(("parent-barrier", package.parent)) < events.index(
        ("marker-detach", package)
    )
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_marked_backup_retry_barrier_failure_preserves_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    real_restore = json_store_module._rename_directory_no_replace
    restore_visible = False

    def record_visible_restore(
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

    def fail_every_confirmation(descriptor: int, display_path: Path) -> None:
        del descriptor
        if restore_visible and Path(display_path) == package.parent:
            raise OSError("simulated repeated interrupted-backup barrier failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_visible_restore,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_every_confirmation,
    )
    with pytest.raises(ProjectStoreError):
        store.load(package)

    with pytest.raises(ProjectStoreError) as raised:
        JsonProjectStore().load(package)

    assert str(raised.value).startswith("RECOVERY_PUBLISH_UNKNOWN: ")
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(
        package,
        required_purposes=_RECOVERY_PUBLISH_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)


def test_interrupted_backup_rename_error_after_visible_move_is_publication_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    committed_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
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
            raise OSError("simulated error after visible interrupted-backup rename")

    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        move_then_report_error,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.load(package)

    assert str(raised.value).startswith("RECOVERY_PUBLISH_UNKNOWN: ")
    assert _project_name(package) == committed_name
    assert not backup.exists()
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(
        package,
        required_purposes=_RECOVERY_PUBLISH_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)


def test_save_rollback_uses_marked_publish_and_preserves_recovery_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    committed_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    recovery = store.recovery_path(package)
    real_forward_rename = json_store_module.rename_no_replace
    real_restore = json_store_module._rename_directory_no_replace
    rollback_visible = False

    def fail_new_package_publish(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(source).name.endswith(".tmp") and Path(destination).name == package.name:
            raise PermissionError("simulated final package rename failure")
        real_forward_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_visible_rollback(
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

    def fail_rollback_confirmation(descriptor: int, display_path: Path) -> None:
        del descriptor
        if rollback_visible and Path(display_path) == package.parent:
            raise OSError("simulated rollback publication barrier failure")

    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_new_package_publish)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_visible_rollback,
    )
    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_rollback_confirmation,
    )
    updated = make_project()
    updated.name = "Recovery journal survives rollback"

    with pytest.raises(ProjectStoreError) as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert raised.value.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
    assert "simulated final package rename failure" in str(raised.value)
    assert rollback_visible
    assert _project_name(package) == committed_name
    assert not backup.exists()
    assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    assert json.loads(recovery.read_text(encoding="utf-8"))["name"] == updated.name
    claim = ActiveDirectoryLease.try_claim_existing(
        package,
        required_purposes=_RECOVERY_PUBLISH_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        lambda _descriptor, _display_path: None,
    )
    restored = JsonProjectStore().load(package)

    assert restored.name == committed_name
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert JsonProjectStore().load_recovery(package).name == updated.name


def test_active_canonical_recovery_marker_fails_closed(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    expected_name = _project_name(package)
    active = ActiveDirectoryLease.attach_existing(
        package,
        purpose=_RECOVERY_PUBLISH_PURPOSE,
    )
    try:
        with pytest.raises(ProjectStoreError, match="marker is not claimable"):
            JsonProjectStore().load(package)

        assert active.active
        assert (package / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    finally:
        active.release(marker_directory=package)

    assert store.load(package).name == expected_name
