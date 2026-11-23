from __future__ import annotations

import os
import shutil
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
    RecoveryPublicationState,
)

_SAVE_PUBLISH_PURPOSE = "project_save_publish"
_RECOVERY_PUBLISH_PURPOSE = "project_recovery_publish"
_BACKUP_DELETION_PURPOSE = "project_backup_deletion"
_BACKUP_RETIREMENT_PURPOSES = frozenset({_RECOVERY_PUBLISH_PURPOSE, _BACKUP_DELETION_PURPOSE})


def _seed_package(tmp_path: Path) -> tuple[JsonProjectStore, Path]:
    store = JsonProjectStore(orphan_grace_seconds=0)
    project = make_project()
    package = tmp_path / project.package_name
    store.save(project, package)
    return store, package


def _project_name(package: Path) -> str:
    return JsonProjectStore().load(package).name


def _backup_tombstones(package: Path) -> list[Path]:
    return sorted(package.parent.glob(f"{package.name}.backup.*.tombstone"))


def _release_inactive_marker(directory: Path) -> None:
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(marker_directory=directory)


def test_orphaned_package_temporary_cleanup_requires_save_publish_purpose(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    purposes = {
        "1" * 32: _SAVE_PUBLISH_PURPOSE,
        "2" * 32: None,
        "3" * 32: _RECOVERY_PUBLISH_PURPOSE,
        "4" * 32: "foreign_workflow",
    }
    candidates: dict[str | None, Path] = {}
    for token, purpose in purposes.items():
        candidate = package.with_name(f"{package.name}.{token}.tmp")
        lease = ActiveDirectoryLease.create(candidate, purpose=purpose)
        (candidate / "sentinel.txt").write_text("preserve unless authorized", encoding="utf-8")
        lease.release(remove_marker=False)
        candidates[purpose] = candidate

    assert store.load(package).name == make_project().name

    assert not candidates[_SAVE_PUBLISH_PURPOSE].exists()
    for purpose in (None, _RECOVERY_PUBLISH_PURPOSE, "foreign_workflow"):
        candidate = candidates[purpose]
        assert candidate.is_dir()
        assert (candidate / "sentinel.txt").read_text(encoding="utf-8") == (
            "preserve unless authorized"
        )


@pytest.mark.parametrize(
    ("purpose", "keep_active"),
    [
        (_RECOVERY_PUBLISH_PURPOSE, True),
        ("foreign_workflow", False),
        (None, False),
    ],
)
def test_stale_backup_without_retirement_authority_is_preserved(
    tmp_path: Path,
    purpose: str | None,
    keep_active: bool,
) -> None:
    store, package = _seed_package(tmp_path)
    committed_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    sentinel = backup / "valuable.bin"
    sentinel.write_bytes(b"preserve foreign payload")
    lease = ActiveDirectoryLease.attach_existing(backup, purpose=purpose)
    if not keep_active:
        lease.release(remove_marker=False)
    package_identity = (package.lstat().st_dev, package.lstat().st_ino)
    backup_identity = (backup.lstat().st_dev, backup.lstat().st_ino)
    updated = make_project()
    updated.name = "Must not commit"

    try:
        with pytest.raises(
            ProjectStoreError,
            match="backup cleanup marker is not claimable",
        ) as raised:
            store.save(updated, package)

        assert raised.value.recovery_committed
        assert (
            raised.value.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
        )
        assert (package.lstat().st_dev, package.lstat().st_ino) == package_identity
        assert (backup.lstat().st_dev, backup.lstat().st_ino) == backup_identity
        assert _project_name(package) == committed_name
        assert sentinel.read_bytes() == b"preserve foreign payload"
        assert store.has_recovery(package)
        assert not _backup_tombstones(package)
        assert (backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    finally:
        if keep_active:
            lease.release(marker_directory=backup)
        else:
            _release_inactive_marker(backup)


@pytest.mark.parametrize("purpose", [_BACKUP_DELETION_PURPOSE, None])
def test_interrupted_backup_without_recovery_purpose_is_not_published(
    tmp_path: Path,
    purpose: str | None,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    sentinel = backup / "valuable.bin"
    sentinel.write_bytes(b"preserve committed backup")
    lease = ActiveDirectoryLease.attach_existing(backup, purpose=purpose)
    lease.release(remove_marker=False)
    backup_identity = (backup.lstat().st_dev, backup.lstat().st_ino)
    marker_identity = (
        (backup / ACTIVE_DIRECTORY_LOCK_NAME).lstat().st_dev,
        (backup / ACTIVE_DIRECTORY_LOCK_NAME).lstat().st_ino,
    )

    try:
        with pytest.raises(ProjectStoreError, match="backup marker is not claimable"):
            store.load(package)

        assert not package.exists()
        assert (backup.lstat().st_dev, backup.lstat().st_ino) == backup_identity
        marker_now = (backup / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
        assert (marker_now.st_dev, marker_now.st_ino) == marker_identity
        assert sentinel.read_bytes() == b"preserve committed backup"
    finally:
        _release_inactive_marker(backup)


def test_canonical_marker_without_publication_purpose_is_not_detached(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    package_identity = (package.lstat().st_dev, package.lstat().st_ino)
    manifest = (package / "manifest.json").read_bytes()
    lease = ActiveDirectoryLease.attach_existing(
        package,
        purpose=_BACKUP_DELETION_PURPOSE,
    )
    lease.release(remove_marker=False)
    marker = package / ACTIVE_DIRECTORY_LOCK_NAME
    marker_identity = (marker.lstat().st_dev, marker.lstat().st_ino)

    try:
        with pytest.raises(ProjectStoreError, match="recovery marker is not claimable"):
            store.load(package)

        assert (package.lstat().st_dev, package.lstat().st_ino) == package_identity
        assert (package / "manifest.json").read_bytes() == manifest
        marker_now = marker.lstat()
        assert (marker_now.st_dev, marker_now.st_ino) == marker_identity
    finally:
        _release_inactive_marker(package)


def test_orphaned_backup_tombstone_cleanup_requires_retirement_purpose(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    purposes = {
        "1" * 32: _RECOVERY_PUBLISH_PURPOSE,
        "2" * 32: _BACKUP_DELETION_PURPOSE,
        "3" * 32: _SAVE_PUBLISH_PURPOSE,
        "4" * 32: None,
        "5" * 32: "foreign_workflow",
    }
    candidates: dict[str | None, Path] = {}
    for token, purpose in purposes.items():
        candidate = package.with_name(f"{package.name}.backup.{token}.tombstone")
        lease = ActiveDirectoryLease.create(candidate, purpose=purpose)
        shutil.copytree(package, candidate, dirs_exist_ok=True)
        (candidate / "sentinel.txt").write_text("owned payload", encoding="utf-8")
        lease.release(remove_marker=False)
        candidates[purpose] = candidate

    store.load(package)

    for purpose in _BACKUP_RETIREMENT_PURPOSES:
        assert not candidates[purpose].exists()
    for purpose in (_SAVE_PUBLISH_PURPOSE, None, "foreign_workflow"):
        candidate = candidates[purpose]
        assert candidate.is_dir()
        assert (candidate / "sentinel.txt").read_text(encoding="utf-8") == "owned payload"


def test_invalid_stale_backup_is_preserved_before_recovery_publication(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path)
    committed_name = _project_name(package)
    backup = package.with_name(f"{package.name}.backup")
    backup.mkdir()
    (backup / "manifest.json").write_text("not json", encoding="utf-8")
    sentinel = backup / "valuable.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    updated = make_project()
    updated.name = "Must not commit"

    with pytest.raises(ProjectStoreError, match="previous project backup") as raised:
        store.save(updated, package)

    assert not raised.value.recovery_committed
    assert raised.value.recovery_publication_state is RecoveryPublicationState.NONE
    assert _project_name(package) == committed_name
    assert (backup / "manifest.json").read_text(encoding="utf-8") == "not json"
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    assert not store.has_recovery(package)
    assert not _backup_tombstones(package)


@pytest.mark.parametrize(
    "purpose",
    [_RECOVERY_PUBLISH_PURPOSE, _BACKUP_DELETION_PURPOSE],
)
def test_inactive_authorized_backup_marker_can_be_retired(
    tmp_path: Path,
    purpose: str,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    lease = ActiveDirectoryLease.attach_existing(backup, purpose=purpose)
    lease.release(remove_marker=False)
    updated = make_project()
    updated.name = f"Committed after {purpose}"

    assert store.save(updated, package) == package

    assert _project_name(package) == updated.name
    assert not backup.exists()
    assert not _backup_tombstones(package)


def test_canonical_replacement_after_sync_preserves_stale_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    original = tmp_path / "original-canonical.nova"
    swapped = False
    real_sync = json_store_module.sync_directory_tree

    def replace_canonical_after_sync(path: Path) -> None:
        nonlocal swapped
        real_sync(path)
        if Path(path) == package and not swapped:
            swapped = True
            os.replace(package, original)
            shutil.copytree(original, package)

    monkeypatch.setattr(
        json_store_module,
        "sync_directory_tree",
        replace_canonical_after_sync,
    )
    updated = make_project()
    updated.name = "Must not commit"

    with pytest.raises(ProjectStoreError, match="changed before backup retirement") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert swapped
    assert package.is_dir()
    assert original.is_dir()
    assert backup.is_dir()
    assert not _backup_tombstones(package)


def test_backup_replacement_after_publish_is_never_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    foreign = tmp_path / "foreign-valid-package.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("do not publish or delete", encoding="utf-8")
    displaced_commit = tmp_path / "displaced-committed-package.nova"
    real_rename = json_store_module.rename_no_replace
    replacement_installed = False

    def replace_backup_after_publish(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal replacement_installed
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if Path(source).name == package.name and Path(destination).name == backup.name:
            os.replace(backup, displaced_commit)
            os.replace(foreign, backup)
            replacement_installed = True

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_backup_after_publish,
    )
    updated = make_project()
    updated.name = "Must not commit"

    with pytest.raises(
        ProjectStoreError,
        match="does not match the failed transaction",
    ) as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert not package.exists()
    assert backup.is_dir()
    assert (backup / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "do not publish or delete"
    )
    assert displaced_commit.is_dir()
    assert not _backup_tombstones(package)


def test_existing_canonical_replacement_before_publish_is_never_retired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    foreign = tmp_path / "foreign-canonical.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve replacement", encoding="utf-8")
    displaced_commit = tmp_path / "displaced-original.nova"
    real_sync = json_store_module.sync_directory_tree
    replacement_installed = False

    def replace_during_temporary_sync(path: Path) -> None:
        nonlocal replacement_installed
        real_sync(path)
        candidate = Path(path)
        if candidate != package and candidate.name.endswith(".tmp"):
            os.replace(package, displaced_commit)
            os.replace(foreign, package)
            replacement_installed = True

    monkeypatch.setattr(
        json_store_module,
        "sync_directory_tree",
        replace_during_temporary_sync,
    )
    updated = make_project()
    updated.name = "Must not commit"

    with pytest.raises(ProjectStoreError, match="changed before publication") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (package / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "preserve replacement"
    )
    assert displaced_commit.is_dir()
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not _backup_tombstones(package)


def test_canonical_replacement_after_stale_backup_retirement_is_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    foreign = tmp_path / "foreign-after-retirement.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve after retirement", encoding="utf-8")
    displaced_commit = tmp_path / "displaced-after-retirement.nova"
    real_retire = store._retire_backup_for_cleanup
    replacement_installed = False

    def replace_after_retirement(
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
            os.replace(package, displaced_commit)
            os.replace(foreign, package)
            replacement_installed = True

    monkeypatch.setattr(store, "_retire_backup_for_cleanup", replace_after_retirement)
    updated = make_project()
    updated.name = "Must not commit"

    with pytest.raises(ProjectStoreError, match="changed before publication") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (package / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "preserve after retirement"
    )
    assert displaced_commit.is_dir()
    assert not backup.exists()


def test_new_save_never_retires_a_late_canonical_arrival(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore(orphan_grace_seconds=0)
    project = make_project()
    package = tmp_path / project.package_name
    real_sync = json_store_module.sync_directory_tree
    arrival_installed = False

    def install_canonical_during_temporary_sync(path: Path) -> None:
        nonlocal arrival_installed
        real_sync(path)
        candidate = Path(path)
        if candidate != package and candidate.name.endswith(".tmp"):
            package.mkdir()
            (package / "foreign-sentinel.txt").write_text(
                "preserve late arrival",
                encoding="utf-8",
            )
            arrival_installed = True

    monkeypatch.setattr(
        json_store_module,
        "sync_directory_tree",
        install_canonical_during_temporary_sync,
    )

    with pytest.raises(ProjectStoreError, match="appeared during save") as raised:
        store.save(project, package)

    assert raised.value.recovery_committed
    assert arrival_installed
    assert (package / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "preserve late arrival"
    )
    assert not package.with_name(f"{package.name}.backup").exists()
    assert not _backup_tombstones(package)


def test_final_publication_replacement_never_reports_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    foreign = tmp_path / "foreign-final-package.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("preserve final replacement", encoding="utf-8")
    displaced_new = tmp_path / "displaced-new-commit.nova"
    real_rename = json_store_module.rename_no_replace
    replacement_installed = False

    def replace_final_publication(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal replacement_installed
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path.name.endswith(".tmp") and destination_path.name == package.name:
            os.replace(package, displaced_new)
            os.replace(foreign, package)
            replacement_installed = True

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_final_publication,
    )
    updated = make_project()
    updated.name = "Must not report success"

    with pytest.raises(ProjectStoreError, match="changed during publication") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (package / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "preserve final replacement"
    )
    assert backup.is_dir()
    assert displaced_new.is_dir()
    assert (displaced_new / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    assert store.has_recovery(package)


def test_load_cleanup_never_follows_a_replaced_parent_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace)
    token = "a" * 32
    candidate = package.with_name(f"{package.name}.{token}.tmp")
    candidate_lease = ActiveDirectoryLease.create(
        candidate,
        purpose=_SAVE_PUBLISH_PURPOSE,
    )
    (candidate / "original-sentinel.txt").write_text("original", encoding="utf-8")
    candidate_lease.release(remove_marker=False)

    foreign_workspace = tmp_path / "foreign-workspace"
    foreign_workspace.mkdir()
    foreign_package = foreign_workspace / package.name
    shutil.copytree(package, foreign_package)
    foreign_candidate = foreign_workspace / candidate.name
    foreign_lease = ActiveDirectoryLease.create(
        foreign_candidate,
        purpose=_SAVE_PUBLISH_PURPOSE,
    )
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
        if Path(directory).name == candidate.name and not parent_replaced:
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

    with pytest.raises(ProjectStoreError, match="parent changed during load"):
        store.load(package)

    assert parent_replaced
    assert (workspace / candidate.name / foreign_sentinel.name).read_text(
        encoding="utf-8"
    ) == "preserve foreign tree"
    assert (displaced_workspace / candidate.name / "original-sentinel.txt").read_text(
        encoding="utf-8"
    ) == "original"


def test_final_marker_detach_gap_never_reports_foreign_canonical_as_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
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
    updated = make_project()
    updated.name = "Must not report foreign canonical success"

    with pytest.raises(ProjectStoreError, match="commit finalization") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (package / foreign_sentinel.name).read_text(encoding="utf-8") == (
        "preserve final foreign package"
    )
    assert displaced_new.is_dir()
    assert backup.is_dir()
    assert store.has_recovery(package)


def test_backup_retirement_restores_wrong_inode_moved_to_tombstone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    foreign = tmp_path / "foreign-backup-replacement.nova"
    shutil.copytree(package, foreign)
    foreign_sentinel = foreign / "foreign-sentinel.txt"
    foreign_sentinel.write_text("restore this namespace", encoding="utf-8")
    displaced_backup = tmp_path / "displaced-authorized-backup.nova"
    real_rename = json_store_module.rename_no_replace
    replacement_installed = False

    def replace_backup_before_retirement_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal replacement_installed
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            source_path == backup
            and destination_path.name.startswith(f"{package.name}.backup.")
            and destination_path.name.endswith(".tombstone")
            and not replacement_installed
        ):
            os.replace(backup, displaced_backup)
            os.replace(foreign, backup)
            replacement_installed = True
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_backup_before_retirement_rename,
    )
    updated = make_project()
    updated.name = "Must not commit after backup replacement"

    with pytest.raises(ProjectStoreError, match="changed during tombstone retirement") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (backup / foreign_sentinel.name).read_text(encoding="utf-8") == (
        "restore this namespace"
    )
    assert backup.is_dir()
    assert displaced_backup.is_dir()
    assert not _backup_tombstones(package)


def test_recovery_temp_cleanup_stays_on_pinned_parent_after_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace)
    token = "b" * 32
    recovery_temp_name = f".{package.name}.recovery.json.{token}.tmp"
    original_temp = workspace / recovery_temp_name
    original_temp.write_text("original temporary", encoding="utf-8")

    foreign_workspace = tmp_path / "foreign-workspace"
    foreign_workspace.mkdir()
    shutil.copytree(package, foreign_workspace / package.name)
    foreign_temp = foreign_workspace / recovery_temp_name
    foreign_temp.write_text("preserve foreign temporary", encoding="utf-8")
    displaced_workspace = tmp_path / "displaced-workspace"
    real_unlink = json_store_module.os.unlink
    parent_replaced = False

    def replace_parent_before_unlink(
        path: str | os.PathLike[str],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal parent_replaced
        if Path(path).name == recovery_temp_name and not parent_replaced:
            assert dir_fd is not None
            os.replace(workspace, displaced_workspace)
            os.replace(foreign_workspace, workspace)
            parent_replaced = True
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(json_store_module.os, "unlink", replace_parent_before_unlink)

    with pytest.raises(ProjectStoreError, match="parent changed during load"):
        store.load(package)

    assert parent_replaced
    assert (workspace / recovery_temp_name).read_text(encoding="utf-8") == (
        "preserve foreign temporary"
    )
    assert not (displaced_workspace / recovery_temp_name).exists()


def test_final_release_gap_never_reports_foreign_canonical_as_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    foreign = tmp_path / "foreign-during-final-release.nova"
    shutil.copytree(package, foreign)
    (foreign / "foreign-sentinel.txt").write_text(
        "preserve release-gap replacement",
        encoding="utf-8",
    )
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
    updated = make_project()
    updated.name = "Must not report release-gap success"

    with pytest.raises(ProjectStoreError, match="releasing commit lease") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (package / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "preserve release-gap replacement"
    )
    assert displaced_new.is_dir()
    assert backup.is_dir()
    assert store.has_recovery(package)


def test_backup_wrong_inode_is_restored_after_visible_rename_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path)
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    foreign = tmp_path / "foreign-backup-after-visible-error.nova"
    shutil.copytree(package, foreign)
    (foreign / "foreign-sentinel.txt").write_text(
        "restore after reported rename error",
        encoding="utf-8",
    )
    displaced_backup = tmp_path / "displaced-backup-after-visible-error.nova"
    real_rename = json_store_module.rename_no_replace
    replacement_installed = False

    def replace_move_and_report_error(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal replacement_installed
        source_path = Path(source)
        destination_path = Path(destination)
        injected = (
            source_path == backup
            and destination_path.name.startswith(f"{package.name}.backup.")
            and destination_path.name.endswith(".tombstone")
            and not replacement_installed
        )
        if injected:
            os.replace(backup, displaced_backup)
            os.replace(foreign, backup)
            replacement_installed = True
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if injected:
            raise OSError("simulated error after wrong-inode rename became visible")

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_move_and_report_error,
    )
    updated = make_project()
    updated.name = "Must not commit after visible wrong-inode rename"

    with pytest.raises(ProjectStoreError, match="wrong-inode rename became visible") as raised:
        store.save(updated, package)

    assert raised.value.recovery_committed
    assert replacement_installed
    assert (backup / "foreign-sentinel.txt").read_text(encoding="utf-8") == (
        "restore after reported rename error"
    )
    assert displaced_backup.is_dir()
    assert not _backup_tombstones(package)


def test_package_publish_rename_never_follows_a_replaced_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace)
    backup = package.with_name(f"{package.name}.backup")

    foreign_workspace = tmp_path / "foreign-workspace"
    foreign_workspace.mkdir()
    foreign_package = foreign_workspace / package.name
    shutil.copytree(package, foreign_package)
    (foreign_package / "foreign-sentinel.txt").write_text(
        "preserve foreign canonical",
        encoding="utf-8",
    )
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
    updated = make_project()
    updated.name = "Must not move a foreign canonical"

    with pytest.raises(ProjectStoreError):
        store.save(updated, package)

    assert parent_replaced
    assert (workspace / package.name / "foreign-sentinel.txt").read_text(
        encoding="utf-8"
    ) == "preserve foreign canonical"
    assert not (workspace / backup.name).exists()


def test_final_publish_rename_never_follows_a_replaced_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store, package = _seed_package(workspace)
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
    updated = make_project()
    updated.name = "Must not publish a foreign temporary"

    with pytest.raises(ProjectStoreError):
        store.save(updated, package)

    assert foreign_temporary_name is not None
    assert (workspace / foreign_temporary_name / "foreign-sentinel.txt").read_text(
        encoding="utf-8"
    ) == "preserve foreign temporary name"
    assert not (workspace / package.name).exists()
