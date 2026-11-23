from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from uuid import UUID

import pytest

import nova_layer.adapters.persistence.directory_lease as directory_lease_module
import nova_layer.object_workflow.adapters.json_project_store as json_store_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import ProjectStoreError

_SAVE_PUBLISH_PURPOSE = "object_workflow_save_publish"
_RECOVERY_PUBLISH_PURPOSE = "object_workflow_recovery_publish"
_BACKUP_DELETION_PURPOSE = "object_workflow_backup_deletion"
_BACKUP_RETIREMENT_PURPOSES = frozenset({_RECOVERY_PUBLISH_PURPOSE, _BACKUP_DELETION_PURPOSE})


def _project_name(package: Path) -> str:
    document = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    name = document["name"]
    assert isinstance(name, str)
    return name


def _seed_package(tmp_path: Path, *, name: str = "Committed") -> tuple[JsonProjectStore, Path]:
    store = JsonProjectStore(orphan_grace_seconds=0)
    package = tmp_path / "object-workflow.nova"
    store.save(Project(name=name), package, {})
    return store, package


def _is_exact_tombstone(package: Path, candidate: Path) -> bool:
    pattern = re.compile(rf"{re.escape(package.name)}\.backup\.[0-9a-f]{{32}}\.tombstone")
    return candidate.parent == package.parent and pattern.fullmatch(candidate.name) is not None


def _tombstones(package: Path) -> list[Path]:
    return sorted(
        (
            candidate
            for candidate in package.parent.iterdir()
            if _is_exact_tombstone(package, candidate)
        ),
        key=lambda candidate: candidate.name,
    )


def _make_inactive_tombstone(
    package: Path,
    token: str,
    *,
    purpose: str | None = _BACKUP_DELETION_PURPOSE,
) -> Path:
    tombstone = package.with_name(f"{package.name}.backup.{token}.tombstone")
    lease = ActiveDirectoryLease.create(tombstone, purpose=purpose)
    try:
        shutil.copytree(package, tombstone, dirs_exist_ok=True)
    finally:
        # Emulate a process dying after the backup was marked and renamed. The
        # surviving marker is the ownership proof that makes collection safe.
        lease.release(remove_marker=False)
    return tombstone


def test_stale_and_committed_backups_are_retired_before_handle_relative_removal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Visible commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    events: list[tuple[str, Path]] = []
    real_rename = json_store_module.rename_no_replace
    real_remove_directory = ActiveDirectoryLease.remove_directory
    uuid_values = iter(range(1, 16))

    def record_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path == backup and _is_exact_tombstone(package, destination_path):
            events.append(("backup-to-tombstone", destination_path))
        elif source_path.name == package.name and destination_path.name == backup.name:
            events.append(("package-to-backup", backup))
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_tree_sync(path: Path) -> None:
        if Path(path) == package:
            events.append(("canonical-tree-sync", package))

    def record_barrier(path: Path) -> None:
        events.append(("parent-barrier", Path(path)))

    def record_remove_directory(
        self: ActiveDirectoryLease,
        directory: Path | None = None,
    ) -> bool:
        target = self.directory if directory is None else Path(directory)
        if _is_exact_tombstone(package, target):
            events.append(("handle-remove", target))
        return real_remove_directory(self, directory)

    monkeypatch.setattr(json_store_module, "uuid4", lambda: UUID(int=next(uuid_values)))
    monkeypatch.setattr(json_store_module, "rename_no_replace", record_rename)
    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree_sync)
    monkeypatch.setattr(json_store_module, "directory_durability_barrier", record_barrier)
    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", record_remove_directory)

    store.save(Project(name="Following commit"), package, {})

    retirements = [
        (index, path)
        for index, (event, path) in enumerate(events)
        if event == "backup-to-tombstone"
    ]
    assert len(retirements) == 2
    assert len({path for _index, path in retirements}) == 2
    assert all(_is_exact_tombstone(package, path) for _index, path in retirements)

    first_retirement, first_tombstone = retirements[0]
    canonical_sync = events.index(("canonical-tree-sync", package))
    assert canonical_sync < first_retirement
    assert ("parent-barrier", package.parent) in events[canonical_sync + 1 : first_retirement]

    slot_reuse = events.index(("package-to-backup", backup))
    first_removal = events.index(("handle-remove", first_tombstone))
    assert first_retirement < first_removal
    assert ("parent-barrier", package.parent) in events[first_retirement + 1 : first_removal]
    assert ("parent-barrier", package.parent) in events[first_retirement + 1 : slot_reuse]
    assert _project_name(package) == "Following commit"
    assert not os.path.lexists(backup)


@pytest.mark.parametrize(
    "failure_mode",
    ("reported-false", "raised-error", "partial-unlink"),
)
def test_cleanup_failure_leaves_backup_slot_free_and_does_not_block_next_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    store, package = _seed_package(tmp_path, name="Old commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    backup_manifest = (backup / "manifest.json").lstat()
    backup_manifest_identity = (backup_manifest.st_dev, backup_manifest.st_ino)
    cleanup_failures: list[Path] = []
    real_remove_directory = ActiveDirectoryLease.remove_directory
    real_unlink = directory_lease_module.os.unlink

    monkeypatch.setattr(json_store_module, "sync_directory_tree", lambda _path: None)
    monkeypatch.setattr(json_store_module, "directory_durability_barrier", lambda _path: None)

    if failure_mode == "reported-false":

        def refuse_tombstone_removal(
            self: ActiveDirectoryLease,
            directory: Path | None = None,
        ) -> bool:
            target = self.directory if directory is None else Path(directory)
            if _is_exact_tombstone(package, target):
                cleanup_failures.append(target)
                self.release(remove_marker=False)
                return False
            return real_remove_directory(self, directory)

        monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", refuse_tombstone_removal)
    elif failure_mode == "raised-error":

        def raise_during_tombstone_removal(
            self: ActiveDirectoryLease,
            directory: Path | None = None,
        ) -> bool:
            target = self.directory if directory is None else Path(directory)
            if _is_exact_tombstone(package, target):
                cleanup_failures.append(target)
                raise OSError("simulated unexpected cleanup error")
            return real_remove_directory(self, directory)

        monkeypatch.setattr(
            ActiveDirectoryLease,
            "remove_directory",
            raise_during_tombstone_removal,
        )
    else:

        def fail_manifest_unlink(
            path: str | bytes | os.PathLike[str],
            *,
            dir_fd: int | None = None,
        ) -> None:
            if dir_fd is not None:
                current = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == backup_manifest_identity:
                    cleanup_failures.append(package.parent)
                    raise PermissionError("simulated handle-relative partial cleanup failure")
            real_unlink(path, dir_fd=dir_fd)

        monkeypatch.setattr(directory_lease_module.os, "unlink", fail_manifest_unlink)

    result = store.save(Project(name="Committed despite cleanup failure"), package, {})

    assert result is None
    assert cleanup_failures
    assert _project_name(package) == "Committed despite cleanup failure"
    assert not os.path.lexists(backup)
    leftovers = _tombstones(package)
    assert leftovers
    assert all((candidate / ACTIVE_DIRECTORY_LOCK_NAME).is_file() for candidate in leftovers)

    # A subsequent save must reuse the exact reserved backup slot. A failure
    # after destructive cleanup began is conflict-marked and intentionally not
    # auto-collected; ordinary pre-cleanup failures remain retryable.
    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", real_remove_directory)
    monkeypatch.setattr(directory_lease_module.os, "unlink", real_unlink)

    store.save(Project(name="Next commit"), package, {})

    assert _project_name(package) == "Next commit"
    assert not os.path.lexists(backup)
    remaining_tombstones = _tombstones(package)
    if failure_mode == "partial-unlink":
        assert remaining_tombstones
        assert all(
            (candidate / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME).is_file()
            for candidate in remaining_tombstones
        )
    else:
        assert not remaining_tombstones


def test_collector_removes_only_exact_owned_inactive_tombstones(
    tmp_path: Path,
) -> None:
    if directory_lease_module.fcntl is None:
        pytest.skip("POSIX advisory file locking is unavailable")

    store, package = _seed_package(tmp_path, name="Canonical commit")
    owned = _make_inactive_tombstone(package, "1" * 32)
    untyped = _make_inactive_tombstone(package, "8" * 32, purpose=None)
    wrong_purpose = _make_inactive_tombstone(
        package,
        "9" * 32,
        purpose=_SAVE_PUBLISH_PURPOSE,
    )
    unmarked = package.with_name(f"{package.name}.backup.{'2' * 32}.tombstone")
    shutil.copytree(package, unmarked)

    outside = tmp_path / "outside-owned-tree"
    outside_lease = ActiveDirectoryLease.create(outside)
    sentinel = outside / "valuable.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    outside_lease.release(remove_marker=False)
    linked = package.with_name(f"{package.name}.backup.{'3' * 32}.tombstone")
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    exact_file = package.with_name(f"{package.name}.backup.{'4' * 32}.tombstone")
    exact_file.write_text("not a directory", encoding="utf-8")
    malformed = [
        package.with_name(f"{package.name}.backup.{'5' * 31}.tombstone"),
        package.with_name(f"{package.name}.backup.{'A' * 32}.tombstone"),
        package.with_name(f"{package.name}.backup.{'6' * 32}.tombstones"),
        package.with_name(f"{package.name}.backup.{'7' * 32}.tombstone.extra"),
    ]
    for candidate in malformed:
        candidate.mkdir()
        (candidate / "valuable.txt").write_text("preserve", encoding="utf-8")

    loaded, assets = store.load(package)

    assert loaded.name == "Canonical commit"
    assert assets == {}
    assert not owned.exists()
    assert untyped.is_dir()
    assert wrong_purpose.is_dir()
    assert unmarked.is_dir()
    assert linked.is_symlink()
    assert exact_file.is_file()
    assert all(candidate.is_dir() for candidate in malformed)
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_collector_failure_isolated_from_load_and_other_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Canonical commit")
    failing = _make_inactive_tombstone(package, "8" * 32)
    removable = _make_inactive_tombstone(package, "9" * 32)
    real_remove = json_store_module.remove_inactive_leased_directory

    def fail_one_candidate(
        directory: Path,
        *,
        minimum_age_seconds: float,
        required_purposes: frozenset[str] | None = None,
        expected_identity: tuple[int, int] | None = None,
    ) -> bool:
        if Path(directory) == failing:
            raise OSError("simulated collector failure")
        return real_remove(
            directory,
            minimum_age_seconds=minimum_age_seconds,
            required_purposes=required_purposes,
            expected_identity=expected_identity,
        )

    monkeypatch.setattr(
        json_store_module,
        "remove_inactive_leased_directory",
        fail_one_candidate,
    )

    loaded, assets = store.load(package)

    assert loaded.name == "Canonical commit"
    assert assets == {}
    assert failing.is_dir()
    assert not removable.exists()


def test_invalid_reserved_backup_is_rejected_without_tombstoning(
    tmp_path: Path,
) -> None:
    store, package = _seed_package(tmp_path, name="Canonical commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    (backup / "manifest.json").unlink()
    sentinel = backup / "valuable.txt"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must not commit"), package, {})

    assert raised.value.code == "LOAD_FAILED"
    assert _project_name(package) == "Canonical commit"
    assert backup.is_dir()
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    assert not _tombstones(package)


def test_direct_save_restores_the_only_valid_backup_before_retiring_any_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Only committed copy")
    backup = package.with_name(f"{package.name}.backup")
    os.replace(package, backup)
    backup_moves: list[Path] = []
    real_rename = json_store_module.rename_no_replace
    real_restore = json_store_module._rename_directory_no_replace

    def record_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if source_path == backup:
            backup_moves.append(destination_path)
        real_rename(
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
        backup_moves.append(package.parent / Path(destination).name)
        real_restore(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "rename_no_replace", record_rename)
    monkeypatch.setattr(
        json_store_module,
        "_rename_directory_no_replace",
        record_restore,
    )

    store.save(Project(name="New commit"), package, {})

    assert backup_moves
    assert backup_moves[0] == package
    assert _project_name(package) == "New commit"
    assert not os.path.lexists(backup)


def test_canonical_replacement_after_baseline_barrier_preserves_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Prior commit")
    backup = package.with_name(f"{package.name}.backup")
    moved = tmp_path / "original-canonical"
    shutil.copytree(package, backup)
    canonical_synced = False
    swapped = False

    def record_tree_sync(path: Path) -> None:
        nonlocal canonical_synced
        if Path(path) == package:
            canonical_synced = True

    def swap_after_baseline_sync(path: Path) -> None:
        nonlocal swapped
        if canonical_synced and not swapped and Path(path) == package.parent:
            swapped = True
            package.rename(moved)
            shutil.copytree(moved, package)

    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree_sync)
    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        swap_after_baseline_sync,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must not commit"), package, {})

    assert raised.value.code == "SAVE_FAILED"
    assert swapped
    assert _project_name(package) == "Prior commit"
    assert _project_name(backup) == "Prior commit"
    assert _project_name(moved) == "Prior commit"
    assert not _tombstones(package)


@pytest.mark.parametrize(
    ("error_after_visible", "expected_message"),
    (
        (False, "changed during tombstone retirement"),
        (True, "error after wrong-inode rename became visible"),
    ),
)
def test_backup_retirement_restores_wrong_inode_moved_to_tombstone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_after_visible: bool,
    expected_message: str,
) -> None:
    store, package = _seed_package(tmp_path, name="Prior commit")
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
        injected = (
            source_path == backup
            and _is_exact_tombstone(package, destination_path)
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
        if injected and error_after_visible:
            raise OSError("simulated error after wrong-inode rename became visible")

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        replace_backup_before_retirement_rename,
    )

    with pytest.raises(ProjectStoreError, match=expected_message) as raised:
        store.save(Project(name="Must not commit after backup replacement"), package, {})

    assert raised.value.code == "SAVE_FAILED"
    assert replacement_installed
    assert (backup / foreign_sentinel.name).read_text(encoding="utf-8") == (
        "restore this namespace"
    )
    assert backup.is_dir()
    assert displaced_backup.is_dir()
    assert not _tombstones(package)


@pytest.mark.parametrize(
    "marker_purpose",
    (_BACKUP_DELETION_PURPOSE, _RECOVERY_PUBLISH_PURPOSE),
)
def test_inactive_marker_on_valid_backup_is_claimed_and_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker_purpose: str,
) -> None:
    if directory_lease_module.fcntl is None:
        pytest.skip("POSIX advisory file locking is unavailable")

    store, package = _seed_package(tmp_path, name="Prior commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    inactive = ActiveDirectoryLease.attach_existing(backup, purpose=marker_purpose)
    inactive.release(remove_marker=False)
    original_backup = (backup.lstat().st_dev, backup.lstat().st_ino)
    original_marker = (backup / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    claimed_backups: list[Path] = []
    attached_backup_identities: list[tuple[int, int]] = []
    real_claim = ActiveDirectoryLease.try_claim_existing
    real_attach = ActiveDirectoryLease.attach_existing

    def record_claim(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        required_purposes: frozenset[str] | None = None,
    ) -> ActiveDirectoryLease | None:
        candidate = Path(directory)
        claim = real_claim(candidate, required_purposes=required_purposes)
        if candidate == backup:
            claimed_backups.append(candidate)
            assert required_purposes == _BACKUP_RETIREMENT_PURPOSES
            assert claim is not None
            assert claim._marker_identity == (
                original_marker.st_dev,
                original_marker.st_ino,
            )
        return claim

    def record_attach(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        candidate = Path(directory)
        if candidate == backup:
            current = candidate.lstat()
            attached_backup_identities.append((current.st_dev, current.st_ino))
        return real_attach(candidate, purpose=purpose)

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "try_claim_existing",
        classmethod(record_claim),
    )
    monkeypatch.setattr(
        ActiveDirectoryLease,
        "attach_existing",
        classmethod(record_attach),
    )

    store.save(Project(name="Following commit"), package, {})

    assert claimed_backups == [backup]
    assert original_backup not in attached_backup_identities
    assert _project_name(package) == "Following commit"
    assert not os.path.lexists(backup)
    assert not _tombstones(package)


def test_active_marker_on_valid_backup_blocks_retirement_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if directory_lease_module.fcntl is None:
        pytest.skip("POSIX advisory file locking is unavailable")

    store, package = _seed_package(tmp_path, name="Prior commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    active = ActiveDirectoryLease.attach_existing(
        backup,
        purpose=_BACKUP_DELETION_PURPOSE,
    )
    package_identity = (package.lstat().st_dev, package.lstat().st_ino)
    backup_identity = (backup.lstat().st_dev, backup.lstat().st_ino)
    package_manifest = (package / "manifest.json").read_bytes()
    backup_manifest = (backup / "manifest.json").read_bytes()
    replacements: list[tuple[Path, Path]] = []
    real_rename = json_store_module.rename_no_replace

    def record_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        replacements.append((Path(source), Path(destination)))
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "rename_no_replace", record_rename)
    try:
        with pytest.raises(ProjectStoreError) as raised:
            store.save(Project(name="Must not commit"), package, {})

        assert raised.value.code == "SAVE_FAILED"
        assert replacements == []
        assert (package.lstat().st_dev, package.lstat().st_ino) == package_identity
        assert (backup.lstat().st_dev, backup.lstat().st_ino) == backup_identity
        assert (package / "manifest.json").read_bytes() == package_manifest
        assert (backup / "manifest.json").read_bytes() == backup_manifest
        assert (backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
        assert not _tombstones(package)
    finally:
        active.release(marker_directory=backup)

    store.save(Project(name="Following commit"), package, {})

    assert _project_name(package) == "Following commit"
    assert not os.path.lexists(backup)


def test_parent_barrier_failure_after_tombstone_rename_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Prior commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    real_barrier = json_store_module.directory_durability_barrier
    real_remove_directory = ActiveDirectoryLease.remove_directory
    remove_attempts: list[Path] = []
    injected = False

    def fail_after_tombstone_rename(path: Path) -> None:
        nonlocal injected
        candidate = Path(path)
        if not injected and candidate == package.parent and _tombstones(package):
            injected = True
            raise OSError("simulated tombstone namespace barrier failure")
        real_barrier(candidate)

    def record_remove_directory(
        self: ActiveDirectoryLease,
        directory: Path | None = None,
    ) -> bool:
        target = self.directory if directory is None else Path(directory)
        remove_attempts.append(target)
        return real_remove_directory(self, directory)

    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        fail_after_tombstone_rename,
    )
    monkeypatch.setattr(
        ActiveDirectoryLease,
        "remove_directory",
        record_remove_directory,
    )

    with pytest.raises(ProjectStoreError) as raised:
        store.save(Project(name="Must not commit"), package, {})

    assert raised.value.code == "SAVE_FAILED"
    assert injected
    assert remove_attempts == []
    assert _project_name(package) == "Prior commit"
    assert not os.path.lexists(backup)
    leftovers = _tombstones(package)
    assert len(leftovers) == 1
    retired_backup = leftovers[0]
    assert _project_name(retired_backup) == "Prior commit"
    assert (retired_backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()

    monkeypatch.setattr(
        json_store_module,
        "directory_durability_barrier",
        real_barrier,
    )
    store.save(Project(name="Following commit"), package, {})

    assert retired_backup in remove_attempts
    assert not retired_backup.exists()
    assert _project_name(package) == "Following commit"
    assert not os.path.lexists(backup)
    assert not _tombstones(package)


def test_interrupt_after_tombstone_rename_releases_lease_and_preserves_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Prior commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    real_rename = json_store_module.rename_no_replace

    def interrupt_after_backup_retirement(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if source_path == backup and _is_exact_tombstone(package, destination_path):
            raise KeyboardInterrupt

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        interrupt_after_backup_retirement,
    )

    with pytest.raises(KeyboardInterrupt):
        store.save(Project(name="Must not commit"), package, {})

    assert _project_name(package) == "Prior commit"
    assert not os.path.lexists(backup)
    leftovers = _tombstones(package)
    assert len(leftovers) == 1
    retired_backup = leftovers[0]
    assert (retired_backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(
        retired_backup,
        required_purposes=_BACKUP_RETIREMENT_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)


def test_retirement_ownership_interrupt_never_leaks_marker_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, package = _seed_package(tmp_path, name="Prior commit")
    backup = package.with_name(f"{package.name}.backup")
    shutil.copytree(package, backup)
    real_attach = ActiveDirectoryLease.attach_existing
    attached: list[ActiveDirectoryLease] = []

    def record_attach(
        _lease_type: type[ActiveDirectoryLease],
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        lease = real_attach(directory, purpose=purpose)
        attached.append(lease)
        return lease

    def interrupt_ownership(
        self: ActiveDirectoryLease,
        directory: Path | None = None,
    ) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "attach_existing",
        classmethod(record_attach),
    )
    monkeypatch.setattr(ActiveDirectoryLease, "owns_directory", interrupt_ownership)

    with pytest.raises(KeyboardInterrupt):
        store.save(Project(name="Must not commit"), package, {})

    assert len(attached) == 1
    assert not attached[0].active
    assert (backup / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(
        backup,
        required_purposes=_BACKUP_RETIREMENT_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)
