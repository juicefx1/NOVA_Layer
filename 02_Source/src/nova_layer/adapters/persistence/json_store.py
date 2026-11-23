from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from time import time_ns
from uuid import uuid4

from nova_layer.adapters.persistence.atomic_rename import rename_no_replace
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    DEFAULT_ORPHAN_GRACE_SECONDS,
    REMOVAL_TOMBSTONE_SUFFIX,
    ActiveDirectoryLease,
    inspect_directory_retirement,
    remove_inactive_leased_directory,
    settle_failed_directory_publish,
)
from nova_layer.adapters.persistence.durability import (
    directory_descriptor_durability_barrier,
    directory_durability_barrier,
    sync_directory_tree,
    sync_package_paths,
)
from nova_layer.adapters.persistence.migrations import MigrationError, MigrationRegistry
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageLease,
    ProjectPackageLeaseError,
    package_lease_scope,
)
from nova_layer.domain.models import Project

logger = logging.getLogger(__name__)

_PROJECT_SAVE_PUBLISH_LEASE_PURPOSE = "project_save_publish"
_PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSE = "project_recovery_publish"
_PROJECT_BACKUP_DELETION_LEASE_PURPOSE = "project_backup_deletion"
_PROJECT_PACKAGE_PUBLICATION_LEASE_PURPOSES = frozenset(
    {
        _PROJECT_SAVE_PUBLISH_LEASE_PURPOSE,
        _PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSE,
    }
)
_PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSES = frozenset({_PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSE})
_PROJECT_SAVE_PUBLISH_LEASE_PURPOSES = frozenset({_PROJECT_SAVE_PUBLISH_LEASE_PURPOSE})
_PROJECT_BACKUP_RETIREMENT_LEASE_PURPOSES = frozenset(
    {
        _PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSE,
        _PROJECT_BACKUP_DELETION_LEASE_PURPOSE,
    }
)

# Keep recovery fault injection separate from forward commit injection. Both
# names still resolve to the same shared atomic primitive in production.
_rename_directory_no_replace = rename_no_replace
_rename_recovery_no_replace = rename_no_replace
_rename_recovery_cleanup_no_replace = rename_no_replace


def _entry_exists(path: Path) -> bool:
    """Return whether the exact directory entry exists, including symlinks."""
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _identity(value: os.stat_result) -> tuple[int, int]:
    return value.st_dev, value.st_ino


def _path_matches_identity(
    path: Path,
    expected_identity: tuple[int, int],
    *,
    expect_directory: bool,
) -> bool:
    try:
        current = path.lstat()
    except OSError:
        return False
    return (not expect_directory or stat.S_ISDIR(current.st_mode)) and _identity(
        current
    ) == expected_identity


def _directory_candidates(
    parent_path: Path,
    parent_descriptor: int | None,
) -> list[tuple[Path, tuple[int, int] | None]]:
    if parent_descriptor is None:
        return [(candidate, None) for candidate in parent_path.iterdir()]

    candidates: list[tuple[Path, tuple[int, int] | None]] = []
    with os.scandir(parent_descriptor) as entries:
        for entry in entries:
            try:
                entry_stat = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            candidates.append((parent_path / entry.name, _identity(entry_stat)))
    return candidates


def _directory_slot_matches(
    path: Path,
    *,
    parent_descriptor: int,
    parent_identity: tuple[int, int],
    directory_identity: tuple[int, int],
) -> bool:
    try:
        parent_now = path.parent.lstat()
        linked_now = os.stat(
            path.name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        path_now = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISDIR(parent_now.st_mode)
        and _identity(parent_now) == parent_identity
        and stat.S_ISDIR(linked_now.st_mode)
        and _identity(linked_now) == directory_identity
        and stat.S_ISDIR(path_now.st_mode)
        and _identity(path_now) == directory_identity
    )


def _parent_path_matches_descriptor(path: Path, parent_descriptor: int) -> bool:
    try:
        parent_opened = os.fstat(parent_descriptor)
        parent_now = path.parent.lstat()
    except OSError:
        return False
    return (
        stat.S_ISDIR(parent_opened.st_mode)
        and stat.S_ISDIR(parent_now.st_mode)
        and _identity(parent_now) == _identity(parent_opened)
    )


def _close_descriptor(descriptor: int | None) -> None:
    if descriptor is None:
        return
    try:
        os.close(descriptor)
    except OSError:
        pass


def _read_descriptor_text(descriptor: int) -> str:
    chunks: list[bytes] = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            return b"".join(chunks).decode("utf-8")
        chunks.append(chunk)


def _write_exclusive_text(
    path: Path,
    text: str,
    *,
    parent_descriptor: int | None = None,
) -> None:
    """Create and durably write a new file without following an existing link."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    open_path: str | Path = path if parent_descriptor is None else path.name
    descriptor = os.open(open_path, flags, 0o600, dir_fd=parent_descriptor)
    try:
        remaining = memoryview(text.encode("utf-8"))
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("could not complete temporary recovery journal write")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _remove_old_regular_file(
    path: Path,
    minimum_age_seconds: float,
    *,
    expected_identity: tuple[int, int] | None = None,
    parent_descriptor: int | None = None,
) -> bool:
    """Unlink an old exact file only after no-follow fd identity validation."""
    if minimum_age_seconds < 0:
        return False
    cutoff_ns = time_ns() - int(float(minimum_age_seconds) * 1_000_000_000)
    descriptor: int | None = None
    entry: str | Path = path if parent_descriptor is None else path.name
    try:
        before = os.stat(
            entry,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_mtime_ns > cutoff_ns
            or (expected_identity is not None and _identity(before) != expected_identity)
        ):
            return False
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(entry, flags, dir_fd=parent_descriptor)
        opened = os.fstat(descriptor)
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            return False
        if opened.st_mtime_ns > cutoff_ns:
            return False
        after = os.stat(
            entry,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino):
            return False
        os.unlink(entry, dir_fd=parent_descriptor)
        return True
    except OSError:
        return False
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _retire_owned_recovery_file(
    path: Path,
    *,
    expected_identity: tuple[int, int],
    parent_descriptor: int,
) -> bool:
    """Claim and remove only the exact recovery inode owned by this save.

    The canonical name is first moved without replacement to an unguessable,
    non-collectable quarantine name.  A non-cooperating writer can therefore
    replace the canonical slot immediately before the move without having its
    file unlinked.  If the moved inode is not ours, restore it without replacing
    a newer canonical entry; a conflict preserves both files for manual review.
    """
    quarantine = path.with_name(f".{path.name}.{uuid4().hex}.cleanup-quarantine")
    rename_error: BaseException | None = None
    try:
        _rename_recovery_cleanup_no_replace(
            path.name,
            quarantine.name,
            source_dir_fd=parent_descriptor,
            destination_dir_fd=parent_descriptor,
        )
    except BaseException as exc:
        # Settle wrappers that raise after the namespace move became visible.
        rename_error = exc

    try:
        moved = os.stat(
            quarantine.name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        if rename_error is not None and not isinstance(rename_error, Exception):
            raise rename_error from None
        return False

    moved_identity = _identity(moved)
    if stat.S_ISREG(moved.st_mode) and moved_identity == expected_identity:
        removed = _remove_old_regular_file(
            quarantine,
            0.0,
            expected_identity=expected_identity,
            parent_descriptor=parent_descriptor,
        )
        if rename_error is not None and not isinstance(rename_error, Exception):
            raise rename_error
        return removed

    restore_error: BaseException | None = None
    try:
        _rename_recovery_cleanup_no_replace(
            quarantine.name,
            path.name,
            source_dir_fd=parent_descriptor,
            destination_dir_fd=parent_descriptor,
        )
    except BaseException as exc:
        restore_error = exc

    try:
        restored = os.stat(
            path.name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        restored = None
    try:
        quarantine_still_exists = os.stat(
            quarantine.name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        quarantine_still_exists = None
    restored_exactly = (
        restored is not None
        and _identity(restored) == moved_identity
        and quarantine_still_exists is None
    )
    if restored_exactly:
        directory_descriptor_durability_barrier(parent_descriptor, path.parent)
    else:
        logger.warning(
            "Preserved unowned recovery cleanup entry at %s; canonical slot is occupied or changed",
            quarantine,
        )

    cancellation = next(
        (
            error
            for error in (rename_error, restore_error)
            if error is not None and not isinstance(error, Exception)
        ),
        None,
    )
    if cancellation is not None:
        raise cancellation
    return False


class RecoveryPublicationState(StrEnum):
    """Observed publication state of the recovery journal for a failed save."""

    NONE = "none"
    NAMESPACE_PUBLISHED = "namespace_published"
    DURABILITY_CONFIRMED = "durability_confirmed"


class RecoveryJournalPolicy(StrEnum):
    """How one save transaction may use the canonical recovery-journal slot."""

    REPLACE_LEGACY = "replace_legacy"
    REQUIRE_ABSENT = "require_absent"
    REUSE_MATCHING = "reuse_matching"


class ProjectStoreError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        recovery_publication_state: RecoveryPublicationState = RecoveryPublicationState.NONE,
    ) -> None:
        super().__init__(message)
        self.recovery_publication_state = recovery_publication_state

    @property
    def recovery_committed(self) -> bool:
        """Compatibility view: a visible recovery journal owns the mutation."""
        return self.recovery_publication_state is not RecoveryPublicationState.NONE


class JsonProjectStore:
    manifest_name = "manifest.json"

    def __init__(
        self,
        migrations: MigrationRegistry | None = None,
        *,
        orphan_grace_seconds: float = DEFAULT_ORPHAN_GRACE_SECONDS,
    ) -> None:
        self._migrations = migrations or MigrationRegistry()
        self._orphan_grace_seconds = max(0.0, float(orphan_grace_seconds))
        self.last_migration_steps: tuple[str, ...] = ()

    def recovery_path(self, package_path: Path) -> Path:
        resolved = package_path.resolve()
        return resolved.with_name(f"{resolved.name}.recovery.json")

    def has_recovery(self, package_path: Path) -> bool:
        return self.recovery_path(package_path).is_file()

    def load_recovery(
        self,
        package_path: Path,
        *,
        lease: ProjectPackageLease | None = None,
    ) -> Project:
        package_path = package_path.resolve()
        with self._package_access(package_path, lease) as active_lease:
            with active_lease.pinned_parent_descriptor() as parent_descriptor:
                return self._load_recovery_locked(
                    package_path,
                    parent_descriptor=parent_descriptor,
                )

    def _load_recovery_locked(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
    ) -> Project:
        project, _identity_value = self._read_recovery_locked(
            package_path,
            parent_descriptor=parent_descriptor,
        )
        return project

    def _read_recovery_locked(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
    ) -> tuple[Project, tuple[int, int]]:
        """Read one linked recovery inode and reject path replacement while reading."""
        recovery_path = self.recovery_path(package_path)
        descriptor: int | None = None
        try:
            if not _parent_path_matches_descriptor(package_path, parent_descriptor):
                raise ProjectStoreError(
                    f"project package parent changed before recovery load: {package_path.parent}"
                )
            descriptor = os.open(
                recovery_path.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=parent_descriptor,
            )
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                raise ProjectStoreError(f"recovery journal is not a regular file: {recovery_path}")
            recovery_identity = _identity(opened)
            project = self._load_project_json(_read_descriptor_text(descriptor))
            linked = os.stat(
                recovery_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISREG(linked.st_mode) or _identity(linked) != recovery_identity:
                raise ProjectStoreError(f"recovery journal changed while reading: {recovery_path}")
            return project, recovery_identity
        except Exception as exc:
            raise ProjectStoreError(f"could not load recovery journal: {exc}") from exc
        finally:
            _close_descriptor(descriptor)

    def discard_recovery(
        self,
        package_path: Path,
        *,
        lease: ProjectPackageLease | None = None,
    ) -> None:
        package_path = package_path.resolve()
        with self._package_access(package_path, lease) as active_lease:
            with active_lease.pinned_parent_descriptor() as parent_descriptor:
                self._discard_recovery_locked(
                    package_path,
                    parent_descriptor=parent_descriptor,
                )

    def _discard_recovery_locked(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
    ) -> None:
        recovery_path = self.recovery_path(package_path)
        try:
            if not _parent_path_matches_descriptor(package_path, parent_descriptor):
                raise ProjectStoreError(
                    f"project package parent changed before recovery discard: {package_path.parent}"
                )
            try:
                os.unlink(recovery_path.name, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
            directory_descriptor_durability_barrier(
                parent_descriptor,
                recovery_path.parent,
            )
        except Exception as exc:
            raise ProjectStoreError(f"could not discard recovery journal: {exc}") from exc
        self._cleanup_orphaned_package_temporaries(
            package_path,
            validate_package=True,
            parent_descriptor=parent_descriptor,
        )
        self._cleanup_orphaned_recovery_temporaries(
            package_path,
            parent_descriptor=parent_descriptor,
        )

    def save(
        self,
        project: Project,
        package_path: Path,
        *,
        lease: ProjectPackageLease | None = None,
        pre_recovery_sync_paths: Iterable[str] | None = None,
        recovery_policy: RecoveryJournalPolicy = RecoveryJournalPolicy.REPLACE_LEGACY,
    ) -> Path:
        """Persist one project snapshot with conservative asset durability.

        ``None`` preserves the standalone-safe full-package source sync. An
        explicit iterable is an opt-in transaction contract: only those newly
        published package files/subtrees need synchronization, while ``()``
        asserts that this mutation changed metadata only.
        """
        package_path = package_path.resolve()
        with self._package_access(package_path, lease) as active_lease:
            with active_lease.pinned_parent_descriptor() as parent_descriptor:
                return self._save_locked(
                    project,
                    package_path,
                    parent_descriptor=parent_descriptor,
                    pre_recovery_sync_paths=(
                        None if pre_recovery_sync_paths is None else tuple(pre_recovery_sync_paths)
                    ),
                    recovery_policy=recovery_policy,
                )

    def _save_locked(
        self,
        project: Project,
        package_path: Path,
        *,
        parent_descriptor: int,
        pre_recovery_sync_paths: tuple[str, ...] | None,
        recovery_policy: RecoveryJournalPolicy,
    ) -> Path:
        if not _parent_path_matches_descriptor(package_path, parent_descriptor):
            raise ProjectStoreError(
                f"project package parent changed before save: {package_path.parent}"
            )
        parent_opened = os.fstat(parent_descriptor)
        if not stat.S_ISDIR(parent_opened.st_mode):
            raise ProjectStoreError(
                f"project package parent is not a directory: {package_path.parent}"
            )
        parent_identity = _identity(parent_opened)
        # A previous process may have died between the two directory renames.
        # Restore its committed assets before copying or replacing any backup.
        self._restore_interrupted_save(
            package_path,
            pinned_parent_descriptor=parent_descriptor,
        )
        if not _parent_path_matches_descriptor(package_path, parent_descriptor):
            raise ProjectStoreError(
                f"project package parent changed during recovery check: {package_path.parent}"
            )
        self._cleanup_orphaned_recovery_temporaries(
            package_path,
            parent_descriptor=parent_descriptor,
        )
        manifest_text = (
            json.dumps(project.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
        )
        temporary_path = package_path.with_name(f"{package_path.name}.{uuid4().hex}.tmp")
        backup_path = package_path.with_name(f"{package_path.name}.backup")
        recovery_path = self.recovery_path(package_path)
        recovery_temporary = recovery_path.with_name(f".{recovery_path.name}.{uuid4().hex}.tmp")
        recovery_publication_state = RecoveryPublicationState.NONE
        recovery_identity: tuple[int, int] | None = None
        temporary_lease: ActiveDirectoryLease | None = None
        backup_identity: tuple[int, int] | None = None
        final_rename_visible = False

        if temporary_path.exists():
            raise ProjectStoreError(f"temporary save path already exists: {temporary_path}")

        try:
            stale_backup_identity: tuple[int, int] | None = None
            canonical_identity: tuple[int, int] | None = None
            if _entry_exists(package_path):
                canonical_before = package_path.lstat()
                if not stat.S_ISDIR(canonical_before.st_mode):
                    raise ProjectStoreError(
                        f"project package is not a real directory: {package_path}"
                    )
                canonical_identity = _identity(canonical_before)
            if _entry_exists(backup_path):
                stale_backup_identity = self._validated_project_package_identity(
                    backup_path,
                    label="previous project backup",
                )
                validated_canonical_identity = self._validated_project_package_identity(
                    package_path,
                    label="project package",
                )
                if validated_canonical_identity != canonical_identity:
                    raise ProjectStoreError(
                        f"project package changed during validation: {package_path}"
                    )

            # Asset writers publish UUID files before the model mutation is
            # journaled. Synchronize the current package first so a durable
            # recovery manifest can never outlive the assets it references.
            if _entry_exists(package_path):
                source_sync_required = pre_recovery_sync_paths is None or bool(
                    pre_recovery_sync_paths
                )
                if pre_recovery_sync_paths is None:
                    sync_directory_tree(package_path)
                elif pre_recovery_sync_paths:
                    sync_package_paths(package_path, pre_recovery_sync_paths)
                if source_sync_required:
                    directory_durability_barrier(package_path.parent)
            elif pre_recovery_sync_paths:
                raise ProjectStoreError(
                    "cannot incrementally synchronize assets before the project "
                    f"package exists: {package_path}"
                )

            if recovery_policy is RecoveryJournalPolicy.REUSE_MATCHING:
                existing_recovery, recovery_identity = self._read_recovery_locked(
                    package_path,
                    parent_descriptor=parent_descriptor,
                )
                if existing_recovery.model_dump(mode="json") != project.model_dump(mode="json"):
                    raise ProjectStoreError(
                        "recovery journal does not match the project selected for restoration"
                    )
                recovery_publication_state = RecoveryPublicationState.NAMESPACE_PUBLISHED
            else:
                _write_exclusive_text(
                    recovery_temporary,
                    manifest_text,
                    parent_descriptor=parent_descriptor,
                )
                recovery_temporary_stat = os.stat(
                    recovery_temporary.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
                recovery_identity = _identity(recovery_temporary_stat)
                recovery_rename_error: BaseException | None = None
                try:
                    if recovery_policy is RecoveryJournalPolicy.REQUIRE_ABSENT:
                        _rename_recovery_no_replace(
                            recovery_temporary.name,
                            recovery_path.name,
                            source_dir_fd=parent_descriptor,
                            destination_dir_fd=parent_descriptor,
                        )
                    else:
                        os.replace(
                            recovery_temporary.name,
                            recovery_path.name,
                            src_dir_fd=parent_descriptor,
                            dst_dir_fd=parent_descriptor,
                        )
                except BaseException as exc:
                    # A filesystem wrapper can report failure after the rename is
                    # already visible. Settle publication from the exact inode so
                    # callers never roll back assets referenced by that journal.
                    recovery_rename_error = exc
                try:
                    recovery_visible = os.stat(
                        recovery_path.name,
                        dir_fd=parent_descriptor,
                        follow_symlinks=False,
                    )
                except OSError:
                    recovery_visible = None
                recovery_published = (
                    recovery_visible is not None
                    and recovery_identity is not None
                    and _identity(recovery_visible) == recovery_identity
                )
                if recovery_published:
                    recovery_publication_state = RecoveryPublicationState.NAMESPACE_PUBLISHED
                if recovery_rename_error is not None:
                    raise recovery_rename_error
                if not recovery_published:
                    raise OSError(f"recovery journal changed during publication: {recovery_path}")
            # This means the exact journal reached the visible namespace. It is
            # set before the barrier so callers retain referenced assets even
            # when durability confirmation itself fails.
            directory_durability_barrier(package_path.parent)
            recovery_publication_state = RecoveryPublicationState.DURABILITY_CONFIRMED
            temporary_lease = ActiveDirectoryLease.create(
                temporary_path,
                purpose=_PROJECT_SAVE_PUBLISH_LEASE_PURPOSE,
            )
            for folder in (
                "evidence", "masks", "previews", "renders", "relight", "ai_backgrounds",
                "cache", "logs",
            ):
                existing_folder = package_path / folder
                temporary_folder = temporary_path / folder
                if existing_folder.is_dir():
                    shutil.copytree(existing_folder, temporary_folder)
                else:
                    temporary_folder.mkdir()

            manifest_path = temporary_path / self.manifest_name
            manifest_path.write_text(manifest_text, encoding="utf-8")

            sync_directory_tree(temporary_path)
            directory_durability_barrier(package_path.parent)
            if stale_backup_identity is not None:
                if canonical_identity is None:
                    raise OSError("project package identity is unavailable")
                # A stale backup can still be the last known durable copy. A
                # metadata-only or incremental save must first promote the
                # canonical tree to a fully synchronized baseline.
                if pre_recovery_sync_paths is not None:
                    sync_directory_tree(package_path)
                    directory_durability_barrier(package_path.parent)
                canonical_now = package_path.lstat()
                if (
                    not stat.S_ISDIR(canonical_now.st_mode)
                    or _identity(canonical_now) != canonical_identity
                ):
                    raise OSError(
                        f"project package changed before backup retirement: {package_path}"
                    )
                self._retire_backup_for_cleanup(
                    package_path,
                    backup_path,
                    expected_identity=stale_backup_identity,
                )
            package_entry_present = _entry_exists(package_path)
            if canonical_identity is None and package_entry_present:
                raise OSError(f"project package appeared during save: {package_path}")
            if canonical_identity is not None and not package_entry_present:
                raise OSError(f"project package disappeared during save: {package_path}")
            if canonical_identity is not None:
                package_before_backup = package_path.lstat()
                if (
                    not stat.S_ISDIR(package_before_backup.st_mode)
                    or _identity(package_before_backup) != canonical_identity
                ):
                    raise OSError(f"project package changed before publication: {package_path}")
                backup_identity = canonical_identity
                rename_no_replace(
                    package_path.name,
                    backup_path.name,
                    source_dir_fd=parent_descriptor,
                    destination_dir_fd=parent_descriptor,
                )
                backup_after_publish = os.stat(
                    backup_path.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
                if (
                    not stat.S_ISDIR(backup_after_publish.st_mode)
                    or _identity(backup_after_publish) != backup_identity
                ):
                    raise OSError(f"project backup changed during publication: {backup_path}")
                directory_durability_barrier(package_path.parent)
            rename_no_replace(
                temporary_path.name,
                package_path.name,
                source_dir_fd=parent_descriptor,
                destination_dir_fd=parent_descriptor,
            )
            if temporary_lease is None or not temporary_lease.owns_directory(package_path):
                raise OSError(f"project package changed during publication: {package_path}")
            final_rename_visible = True
            published_descriptor: int | None = None
            try:
                published_before = package_path.lstat()
                published_identity = _identity(published_before)
                if not stat.S_ISDIR(published_before.st_mode):
                    raise OSError(f"published project is not a real directory: {package_path}")
                published_descriptor = os.open(
                    package_path,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                )
                published_opened = os.fstat(published_descriptor)
                if _identity(
                    published_opened
                ) != published_identity or not temporary_lease.marker_is_linked_at(
                    directory_descriptor=published_descriptor,
                    expected_identity=published_identity,
                ):
                    raise OSError(f"project package changed while opening: {package_path}")

                directory_durability_barrier(package_path.parent)
                if not temporary_lease.owns_directory(
                    package_path
                ) or not temporary_lease.marker_is_linked_at(
                    directory_descriptor=published_descriptor,
                    expected_identity=published_identity,
                ):
                    raise OSError(
                        f"project package changed before commit confirmation: {package_path}"
                    )
                if not temporary_lease.detach_marker_at(
                    directory_descriptor=published_descriptor,
                    expected_identity=published_identity,
                ):
                    raise OSError(f"could not detach committed save marker: {package_path}")
                if not temporary_lease.owns_directory(package_path):
                    raise OSError(
                        f"project package changed during commit finalization: {package_path}"
                    )
                # Keep lease release inside the transaction guard. Cancellation
                # can arrive after the commit barrier or marker detach; the
                # exception path must still settle the owned descriptor.
                temporary_lease.release(remove_marker=False)
                if not _directory_slot_matches(
                    package_path,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    directory_identity=published_identity,
                ):
                    raise OSError(
                        f"project package changed while releasing commit lease: {package_path}"
                    )
                temporary_lease = None
            finally:
                _close_descriptor(published_descriptor)
        except BaseException as exc:
            if recovery_identity is not None:
                try:
                    recovery_visible = os.stat(
                        recovery_path.name,
                        dir_fd=parent_descriptor,
                        follow_symlinks=False,
                    )
                except OSError:
                    recovery_visible = None
                if (
                    recovery_visible is None
                    or not stat.S_ISREG(recovery_visible.st_mode)
                    or _identity(recovery_visible) != recovery_identity
                ):
                    recovery_publication_state = RecoveryPublicationState.NONE
            if temporary_lease is not None:
                final_rename_visible = (
                    settle_failed_directory_publish(
                        temporary_lease,
                        temporary_path,
                        package_path,
                    )
                    or final_rename_visible
                )
            try:
                try:
                    os.unlink(recovery_temporary.name, dir_fd=parent_descriptor)
                except FileNotFoundError:
                    pass
            except OSError:
                logger.warning(
                    "Could not remove temporary recovery journal %s",
                    recovery_temporary,
                    exc_info=True,
                )
            if temporary_lease is not None and temporary_path.exists():
                logger.warning(
                    "Could not remove temporary project package %s",
                    temporary_path,
                )
            if (
                backup_identity is not None
                and _entry_exists(backup_path)
                and not _entry_exists(package_path)
            ):
                try:
                    # Use the same marker-backed publisher as startup recovery
                    # so a visible rollback with an unconfirmed parent barrier
                    # remains retryable on the next load or save.
                    self._restore_interrupted_save(
                        package_path,
                        expected_backup_identity=backup_identity,
                        pinned_parent_descriptor=parent_descriptor,
                    )
                except BaseException as restore_exc:
                    if not isinstance(restore_exc, Exception):
                        raise
                    if isinstance(exc, Exception):
                        raise ProjectStoreError(
                            "could not save project and could not restore its committed "
                            f"backup: {restore_exc} (original error: {exc})",
                            recovery_publication_state=recovery_publication_state,
                        ) from restore_exc
                    logger.warning(
                        "Project save was cancelled and its committed backup could not "
                        "be restored immediately: %s",
                        backup_path,
                        exc_info=True,
                    )
            if not isinstance(exc, Exception):
                raise
            if final_rename_visible:
                raise ProjectStoreError(
                    "the new project package is visible, but its durability could not "
                    f"be confirmed: {exc}",
                    recovery_publication_state=recovery_publication_state,
                ) from exc
            raise ProjectStoreError(
                f"could not save project: {exc}",
                recovery_publication_state=recovery_publication_state,
            ) from exc

        # The package directory swap above is the commit point. Cleanup failures
        # must not be reported as save failures: callers may otherwise roll back
        # assets even though the new manifest is already authoritative on disk.
        try:
            if _entry_exists(backup_path):
                if backup_identity is None:
                    raise OSError(f"project backup identity is unavailable: {backup_path}")
                self._retire_backup_for_cleanup(
                    package_path,
                    backup_path,
                    expected_identity=backup_identity,
                )
        except Exception:
            logger.warning(
                "Project save committed but backup cleanup failed: %s",
                backup_path,
                exc_info=True,
            )
        if recovery_identity is not None:
            try:
                recovery_retired = _retire_owned_recovery_file(
                    recovery_path,
                    expected_identity=recovery_identity,
                    parent_descriptor=parent_descriptor,
                )
            except Exception:
                recovery_retired = False
                logger.warning(
                    "Project save committed but recovery cleanup failed: %s",
                    recovery_path,
                    exc_info=True,
                )
            if not recovery_retired:
                logger.info(
                    "Preserved recovery journal not owned by committed save: %s",
                    recovery_path,
                )
        cleanup_steps = (
            ("project temporary", self._cleanup_orphaned_package_temporaries),
            ("backup tombstone", self._cleanup_orphaned_backup_tombstones),
            ("recovery temporary", self._cleanup_orphaned_recovery_temporaries),
        )
        for cleanup_label, cleanup_step in cleanup_steps:
            try:
                cleanup_step(
                    package_path,
                    parent_descriptor=parent_descriptor,
                )
            except Exception:
                logger.warning(
                    "Project save committed but %s cleanup failed: %s",
                    cleanup_label,
                    package_path,
                    exc_info=True,
                )
        self._best_effort_cleanup_barrier(package_path)
        self._best_effort_cleanup_barrier(package_path.parent)
        return package_path

    @staticmethod
    def _best_effort_cleanup_barrier(path: Path) -> None:
        """Persist post-commit cleanup without changing the committed result."""
        try:
            directory_durability_barrier(path)
        except Exception:
            logger.warning(
                "Project save committed but cleanup durability barrier failed: %s",
                path,
                exc_info=True,
            )

    def load(
        self,
        package_path: Path,
        *,
        lease: ProjectPackageLease | None = None,
    ) -> Project:
        package_path = package_path.resolve()
        with self._package_access(package_path, lease) as active_lease:
            with active_lease.pinned_parent_descriptor() as parent_descriptor:
                return self._load_locked(
                    package_path,
                    parent_descriptor=parent_descriptor,
                )

    def _load_locked(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
    ) -> Project:
        package_descriptor: int | None = None
        manifest_descriptor: int | None = None
        try:
            self._restore_interrupted_save(
                package_path,
                pinned_parent_descriptor=parent_descriptor,
            )
            parent_opened = os.fstat(parent_descriptor)
            parent_identity = _identity(parent_opened)
            package_before = os.stat(
                package_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISDIR(package_before.st_mode):
                raise ProjectStoreError(f"project package is not a real directory: {package_path}")
            package_identity = _identity(package_before)
            package_descriptor = os.open(
                package_path.name,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=parent_descriptor,
            )
            package_opened = os.fstat(package_descriptor)
            if _identity(package_opened) != package_identity:
                raise ProjectStoreError(f"project package changed while opening: {package_path}")
            manifest_descriptor = os.open(
                self.manifest_name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=package_descriptor,
            )
            manifest_opened = os.fstat(manifest_descriptor)
            if not stat.S_ISREG(manifest_opened.st_mode):
                raise ProjectStoreError(
                    f"project manifest is not a regular file: {package_path / self.manifest_name}"
                )
            project = self._load_project_json(_read_descriptor_text(manifest_descriptor))
            if not _directory_slot_matches(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    f"project package or parent changed during load: {package_path}"
                )

            self._cleanup_inactive_package_marker(
                package_path,
                package_descriptor=package_descriptor,
                package_identity=package_identity,
            )
            cleanup_steps = (
                self._cleanup_orphaned_package_temporaries,
                self._cleanup_orphaned_backup_tombstones,
                self._cleanup_orphaned_recovery_temporaries,
            )
            for cleanup_step in cleanup_steps:
                try:
                    cleanup_step(
                        package_path,
                        parent_descriptor=parent_descriptor,
                    )
                except Exception:
                    logger.warning(
                        "Project load maintenance failed for %s",
                        package_path,
                        exc_info=True,
                    )
            if not _directory_slot_matches(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    f"project package or parent changed during load: {package_path}"
                )
            return project
        except ProjectStoreError as exc:
            # Keep the machine-readable retry code at the start of the message
            # so the existing UI formatter can offer recovery guidance.
            if str(exc).startswith("RECOVERY_PUBLISH_UNKNOWN: "):
                raise
            raise ProjectStoreError(f"could not load project: {exc}") from exc
        except Exception as exc:
            raise ProjectStoreError(f"could not load project: {exc}") from exc
        finally:
            _close_descriptor(manifest_descriptor)
            _close_descriptor(package_descriptor)

    @contextmanager
    def _package_access(
        self,
        package_path: Path,
        lease: ProjectPackageLease | None,
    ) -> Iterator[ProjectPackageLease]:
        """Use a caller-owned session lease or acquire a one-shot lease.

        Loading participates because it can restore an interrupted directory
        swap and remove orphaned transaction files. A supplied lease is never
        released here; its owner controls the editing-session lifetime.
        """
        try:
            with package_lease_scope(package_path, lease) as active_lease:
                yield active_lease
        except ProjectPackageLeaseError as exc:
            raise ProjectStoreError(str(exc)) from exc

    def _cleanup_inactive_package_marker(
        self,
        package_path: Path,
        *,
        package_descriptor: int | None = None,
        package_identity: tuple[int, int] | None = None,
    ) -> None:
        if package_descriptor is not None and package_identity is not None:
            claim = ActiveDirectoryLease.try_claim_existing_at(
                package_path,
                directory_descriptor=package_descriptor,
                expected_identity=package_identity,
                required_purposes=_PROJECT_PACKAGE_PUBLICATION_LEASE_PURPOSES,
            )
            if claim is None:
                return
            try:
                if not claim.detach_marker_at(
                    directory_descriptor=package_descriptor,
                    expected_identity=package_identity,
                ):
                    logger.warning("Could not detach inactive project marker: %s", package_path)
            finally:
                claim.release(remove_marker=False)
            return
        claim = ActiveDirectoryLease.try_claim_existing(
            package_path,
            required_purposes=_PROJECT_PACKAGE_PUBLICATION_LEASE_PURPOSES,
        )
        if claim is not None:
            claim.release(marker_directory=package_path)

    def _cleanup_orphaned_package_temporaries(
        self,
        package_path: Path,
        *,
        validate_package: bool = False,
        parent_descriptor: int | None = None,
    ) -> None:
        package_path = Path(package_path)
        if self.has_recovery(package_path):
            return
        if not package_path.is_dir() or package_path.is_symlink():
            return
        if validate_package:
            try:
                self._load_project_json(
                    (package_path / self.manifest_name).read_text(encoding="utf-8")
                )
            except (OSError, ProjectStoreError):
                return
        temporary_pattern = rf"{re.escape(package_path.name)}\.[0-9a-f]{{32}}\.tmp"
        pattern = re.compile(
            rf"(?:{temporary_pattern})"
            rf"(?:\.[0-9a-f]{{32}}{re.escape(REMOVAL_TOMBSTONE_SUFFIX)})?"
        )
        try:
            candidates = _directory_candidates(package_path.parent, parent_descriptor)
        except OSError:
            return
        for candidate, expected_identity in candidates:
            if pattern.fullmatch(candidate.name) is None:
                continue
            if remove_inactive_leased_directory(
                candidate,
                minimum_age_seconds=self._orphan_grace_seconds,
                required_purposes=_PROJECT_SAVE_PUBLISH_LEASE_PURPOSES,
                expected_identity=expected_identity,
            ):
                logger.info("Removed orphaned project save directory: %s", candidate)
                continue
            if expected_identity is not None and not _path_matches_identity(
                candidate,
                expected_identity,
                expect_directory=True,
            ):
                continue
            inspection = inspect_directory_retirement(
                candidate,
                required_purposes=_PROJECT_SAVE_PUBLISH_LEASE_PURPOSES,
            )
            if inspection is not None and not inspection.automatic_cleanup_allowed:
                logger.warning(
                    "Preserved project save directory: %s (state=%s, action=%s): %s",
                    candidate,
                    inspection.state,
                    inspection.action,
                    inspection.message,
                )

    def _cleanup_orphaned_backup_tombstones(
        self,
        package_path: Path,
        *,
        parent_descriptor: int | None = None,
    ) -> None:
        tombstone_pattern = rf"{re.escape(package_path.name)}\.backup\.[0-9a-f]{{32}}\.tombstone"
        pattern = re.compile(
            rf"(?:{tombstone_pattern})"
            rf"(?:\.[0-9a-f]{{32}}{re.escape(REMOVAL_TOMBSTONE_SUFFIX)})?"
        )
        try:
            candidates = _directory_candidates(package_path.parent, parent_descriptor)
        except OSError:
            return
        for candidate, expected_identity in candidates:
            if pattern.fullmatch(candidate.name) is None:
                continue
            try:
                removed = remove_inactive_leased_directory(
                    candidate,
                    minimum_age_seconds=self._orphan_grace_seconds,
                    required_purposes=_PROJECT_BACKUP_RETIREMENT_LEASE_PURPOSES,
                    expected_identity=expected_identity,
                )
            except Exception:
                logger.warning(
                    "Project backup tombstone cleanup failed: %s",
                    candidate,
                    exc_info=True,
                )
                continue
            if removed:
                logger.info("Removed orphaned project backup tombstone: %s", candidate)
                continue
            if expected_identity is not None and not _path_matches_identity(
                candidate,
                expected_identity,
                expect_directory=True,
            ):
                continue
            inspection = inspect_directory_retirement(
                candidate,
                required_purposes=_PROJECT_BACKUP_RETIREMENT_LEASE_PURPOSES,
            )
            if inspection is not None and not inspection.automatic_cleanup_allowed:
                logger.warning(
                    "Preserved project backup tombstone: %s (state=%s, action=%s): %s",
                    candidate,
                    inspection.state,
                    inspection.action,
                    inspection.message,
                )

    def _validated_project_package_identity(
        self,
        package_path: Path,
        *,
        label: str,
    ) -> tuple[int, int]:
        """Validate a package manifest through a pinned, no-follow directory fd."""
        package_descriptor: int | None = None
        manifest_descriptor: int | None = None
        try:
            package_before = package_path.lstat()
            if not stat.S_ISDIR(package_before.st_mode):
                raise ProjectStoreError(f"{label} is not a real directory: {package_path}")
            package_identity = _identity(package_before)
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            package_descriptor = os.open(package_path, directory_flags)
            package_opened = os.fstat(package_descriptor)
            if _identity(package_opened) != package_identity:
                raise ProjectStoreError(f"{label} changed while opening: {package_path}")

            manifest_before = os.stat(
                self.manifest_name,
                dir_fd=package_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISREG(manifest_before.st_mode):
                raise ProjectStoreError(
                    f"{label} manifest is not a regular file: {package_path / self.manifest_name}"
                )
            manifest_descriptor = os.open(
                self.manifest_name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=package_descriptor,
            )
            manifest_opened = os.fstat(manifest_descriptor)
            if _identity(manifest_opened) != _identity(manifest_before):
                raise ProjectStoreError(
                    f"{label} manifest changed while opening: {package_path / self.manifest_name}"
                )
            manifest_text = _read_descriptor_text(manifest_descriptor)
            manifest_after = os.stat(
                self.manifest_name,
                dir_fd=package_descriptor,
                follow_symlinks=False,
            )
            if _identity(manifest_after) != _identity(manifest_opened):
                raise ProjectStoreError(
                    f"{label} manifest changed while reading: {package_path / self.manifest_name}"
                )

            previous_migration_steps = self.last_migration_steps
            try:
                try:
                    self._load_project_json(manifest_text)
                except ProjectStoreError as exc:
                    raise ProjectStoreError(f"could not validate {label}: {exc}") from exc
            finally:
                self.last_migration_steps = previous_migration_steps

            package_after = package_path.lstat()
            if _identity(package_after) != package_identity:
                raise ProjectStoreError(f"{label} changed during validation: {package_path}")
            return package_identity
        except ProjectStoreError:
            raise
        except Exception as exc:
            raise ProjectStoreError(f"could not validate {label}: {exc}") from exc
        finally:
            _close_descriptor(manifest_descriptor)
            _close_descriptor(package_descriptor)

    def _retire_backup_for_cleanup(
        self,
        package_path: Path,
        backup_path: Path,
        *,
        expected_identity: tuple[int, int],
    ) -> None:
        """Durably quarantine an authorized backup before recursive cleanup."""
        backup_now = backup_path.lstat()
        if not stat.S_ISDIR(backup_now.st_mode) or _identity(backup_now) != expected_identity:
            raise OSError(f"project backup changed before retirement: {backup_path}")

        lease: ActiveDirectoryLease | None = None
        tombstone_path: Path | None = None
        renamed = False
        try:
            marker_path = backup_path / ACTIVE_DIRECTORY_LOCK_NAME
            if _entry_exists(marker_path):
                lease = ActiveDirectoryLease.try_claim_existing(
                    backup_path,
                    required_purposes=_PROJECT_BACKUP_RETIREMENT_LEASE_PURPOSES,
                )
                if lease is None:
                    raise OSError(f"project backup cleanup marker is not claimable: {backup_path}")
            else:
                lease = ActiveDirectoryLease.attach_existing(
                    backup_path,
                    purpose=_PROJECT_BACKUP_DELETION_LEASE_PURPOSE,
                )

            if not lease.owns_directory(backup_path):
                raise OSError(
                    f"project backup changed while attaching cleanup marker: {backup_path}"
                )
            backup_after = backup_path.lstat()
            if (
                not stat.S_ISDIR(backup_after.st_mode)
                or _identity(backup_after) != expected_identity
            ):
                raise OSError(f"project backup changed before retirement: {backup_path}")

            # Persist the ownership marker before its directory can acquire a
            # tombstone name. Persist that rename before recursive deletion.
            directory_durability_barrier(backup_path)
            tombstone_path = self._unused_backup_tombstone_path(package_path)
            rename_error: BaseException | None = None
            try:
                rename_no_replace(backup_path, tombstone_path)
            except BaseException as exc:
                # A wrapper or filesystem may report failure after making the
                # rename visible. Settle the exact inode before propagating it.
                rename_error = exc
            renamed = lease.owns_directory(tombstone_path)
            if not renamed:
                self._restore_unowned_backup_tombstone(
                    backup_path,
                    tombstone_path,
                )
                if rename_error is not None:
                    raise rename_error
                raise OSError(f"project backup changed during tombstone retirement: {backup_path}")
            if rename_error is not None:
                raise rename_error
            directory_durability_barrier(package_path.parent)
        except BaseException:
            if lease is None:
                raise
            try:
                if renamed:
                    lease.release(remove_marker=False)
                elif lease.owns_directory(backup_path):
                    lease.release(marker_directory=backup_path)
                else:
                    lease.release(remove_marker=False)
            finally:
                lease.release(remove_marker=False)
            raise

        assert tombstone_path is not None
        try:
            removed = lease.remove_directory(tombstone_path)
        except BaseException as exc:
            lease.release(remove_marker=False)
            if not isinstance(exc, Exception):
                raise
            logger.warning(
                "Project backup was retired but tombstone cleanup raised: %s",
                tombstone_path,
                exc_info=True,
            )
            return
        if not removed:
            logger.warning(
                "Project backup was retired but tombstone cleanup is pending: %s",
                tombstone_path,
            )
            return
        self._best_effort_cleanup_barrier(package_path.parent)

    @staticmethod
    def _unused_backup_tombstone_path(package_path: Path) -> Path:
        for _attempt in range(16):
            candidate = package_path.with_name(
                f"{package_path.name}.backup.{uuid4().hex}.tombstone"
            )
            if not _entry_exists(candidate):
                return candidate
        raise OSError("could not allocate a unique project backup tombstone name")

    @staticmethod
    def _restore_unowned_backup_tombstone(
        backup_path: Path,
        tombstone_path: Path,
    ) -> None:
        """Return a mistakenly moved, unowned entry without overwriting its slot."""
        moved_before = tombstone_path.lstat()
        moved_identity = _identity(moved_before)
        rename_error: BaseException | None = None
        try:
            rename_no_replace(tombstone_path, backup_path)
        except BaseException as exc:
            rename_error = exc

        try:
            restored = backup_path.lstat()
        except OSError:
            restored = None
        tombstone_still_exists = _entry_exists(tombstone_path)
        restored_exactly = (
            restored is not None
            and _identity(restored) == moved_identity
            and not tombstone_still_exists
        )
        if restored_exactly:
            directory_durability_barrier(backup_path.parent)
            if rename_error is not None and not isinstance(rename_error, Exception):
                raise rename_error
            return
        if rename_error is not None:
            raise rename_error
        raise OSError(f"could not restore unowned project backup entry: {backup_path}")

    def _cleanup_orphaned_recovery_temporaries(
        self,
        package_path: Path,
        *,
        parent_descriptor: int | None = None,
    ) -> None:
        recovery_path = self.recovery_path(package_path)
        pattern = re.compile(rf"\.{re.escape(recovery_path.name)}\.[0-9a-f]{{32}}\.tmp")
        try:
            candidates = _directory_candidates(recovery_path.parent, parent_descriptor)
        except OSError:
            return
        for candidate, expected_identity in candidates:
            if pattern.fullmatch(candidate.name) is None:
                continue
            if _remove_old_regular_file(
                candidate,
                self._orphan_grace_seconds,
                expected_identity=expected_identity,
                parent_descriptor=parent_descriptor,
            ):
                logger.info("Removed orphaned recovery temporary: %s", candidate)

    def _restore_interrupted_save(
        self,
        package_path: Path,
        *,
        expected_backup_identity: tuple[int, int] | None = None,
        pinned_parent_descriptor: int | None = None,
    ) -> None:
        """Recover only a missing package from a valid last-committed backup.

        Never substitute an uncommitted temporary package or journal, nor replace
        an existing package. The journal remains available for explicit recovery
        of the newer edits through the normal artist-facing recovery flow.
        """
        if _entry_exists(package_path):
            self._confirm_marked_recovery_publication(
                package_path,
                pinned_parent_descriptor=pinned_parent_descriptor,
            )
            return
        backup_path = package_path.with_name(f"{package_path.name}.backup")
        parent_descriptor: int | None = None
        backup_descriptor: int | None = None
        manifest_descriptor: int | None = None
        recovery_lease: ActiveDirectoryLease | None = None
        parent_identity: tuple[int, int] | None = None
        backup_identity: tuple[int, int] | None = None
        restore_visible = False
        publication_confirmed = False
        try:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            parent_before = package_path.parent.lstat()
            if not stat.S_ISDIR(parent_before.st_mode):
                raise ProjectStoreError(
                    f"project package parent is not a directory: {package_path.parent}"
                )
            if pinned_parent_descriptor is None:
                parent_descriptor = os.open(package_path.parent, directory_flags)
            else:
                parent_descriptor = os.dup(pinned_parent_descriptor)
            parent_opened = os.fstat(parent_descriptor)
            if _identity(parent_opened) != _identity(parent_before):
                raise ProjectStoreError(
                    f"project package parent changed while opening: {package_path.parent}"
                )
            parent_identity = _identity(parent_opened)

            try:
                backup_before = os.stat(
                    backup_path.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                return
            if not stat.S_ISDIR(backup_before.st_mode):
                raise ProjectStoreError(
                    f"interrupted save backup is not a real directory: {backup_path}"
                )
            backup_descriptor = os.open(
                backup_path.name,
                directory_flags,
                dir_fd=parent_descriptor,
            )
            backup_opened = os.fstat(backup_descriptor)
            if _identity(backup_opened) != _identity(backup_before):
                raise ProjectStoreError(
                    f"interrupted save backup changed while opening: {backup_path}"
                )
            backup_identity = _identity(backup_opened)
            if expected_backup_identity is not None and backup_identity != expected_backup_identity:
                raise ProjectStoreError(
                    f"interrupted save backup does not match the failed transaction: {backup_path}"
                )

            manifest_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
            manifest_before = os.stat(
                self.manifest_name,
                dir_fd=backup_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISREG(manifest_before.st_mode):
                raise ProjectStoreError(
                    f"backup manifest is not a regular file: {backup_path / self.manifest_name}"
                )
            manifest_descriptor = os.open(
                self.manifest_name,
                manifest_flags,
                dir_fd=backup_descriptor,
            )
            manifest_opened = os.fstat(manifest_descriptor)
            if _identity(manifest_opened) != _identity(manifest_before):
                raise ProjectStoreError(
                    f"backup manifest changed while opening: {backup_path / self.manifest_name}"
                )
            manifest_text = _read_descriptor_text(manifest_descriptor)
            manifest_after = os.stat(
                self.manifest_name,
                dir_fd=backup_descriptor,
                follow_symlinks=False,
            )
            if _identity(manifest_after) != _identity(manifest_opened):
                raise ProjectStoreError(
                    f"backup manifest changed while reading: {backup_path / self.manifest_name}"
                )
            previous_migration_steps = self.last_migration_steps
            try:
                self._load_project_json(manifest_text)
            finally:
                # Backup validation must not replace the migration report for
                # the caller's current project operation.
                self.last_migration_steps = previous_migration_steps

            backup_after = os.stat(
                backup_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            if _identity(backup_after) != _identity(backup_opened):
                raise ProjectStoreError(
                    f"interrupted save backup changed before restore: {backup_path}"
                )

            try:
                os.stat(
                    ACTIVE_DIRECTORY_LOCK_NAME,
                    dir_fd=backup_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                recovery_lease = ActiveDirectoryLease.attach_existing_at(
                    backup_path,
                    directory_descriptor=backup_descriptor,
                    expected_identity=backup_identity,
                    purpose=_PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSE,
                )
            else:
                recovery_lease = ActiveDirectoryLease.try_claim_existing_at(
                    backup_path,
                    directory_descriptor=backup_descriptor,
                    expected_identity=backup_identity,
                    required_purposes=_PROJECT_RECOVERY_PUBLISH_LEASE_PURPOSES,
                )
                if recovery_lease is None:
                    raise ProjectStoreError(
                        f"interrupted save backup marker is not claimable: {backup_path}"
                    )
            if not recovery_lease.marker_is_linked_at(
                directory_descriptor=backup_descriptor,
                expected_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    f"interrupted save backup changed while marking: {backup_path}"
                )
            parent_after_marking = package_path.parent.lstat()
            if _identity(parent_after_marking) != parent_identity:
                raise ProjectStoreError(
                    f"project package parent changed while marking backup: {package_path.parent}"
                )
            backup_after_marking = os.stat(
                backup_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            if _identity(backup_after_marking) != backup_identity:
                raise ProjectStoreError(
                    f"interrupted save backup changed while marking: {backup_path}"
                )

            # Order the marker before the backup inode can be published under
            # the canonical name. A visible rename with a failed parent barrier
            # is then recognizable and retryable after process restart.
            directory_descriptor_durability_barrier(
                backup_descriptor,
                backup_path,
            )
            backup_before_publish = os.stat(
                backup_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            if _identity(backup_before_publish) != backup_identity:
                raise ProjectStoreError(
                    f"interrupted save backup changed before publish: {backup_path}"
                )
            try:
                os.stat(
                    package_path.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            else:
                raise ProjectStoreError(
                    f"project package appeared during backup restore: {package_path}"
                )
            _rename_directory_no_replace(
                backup_path.name,
                package_path.name,
                source_dir_fd=parent_descriptor,
                destination_dir_fd=parent_descriptor,
            )
            restore_visible = True
            if not self._marked_publication_matches(
                recovery_lease,
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                package_identity=backup_identity,
                directory_descriptor=backup_descriptor,
            ):
                raise ProjectStoreError(
                    f"restored project package changed before confirmation: {package_path}"
                )
            directory_descriptor_durability_barrier(
                parent_descriptor,
                package_path.parent,
            )
            if not self._marked_publication_matches(
                recovery_lease,
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                package_identity=backup_identity,
                directory_descriptor=backup_descriptor,
            ):
                raise ProjectStoreError(
                    f"project package or parent changed during backup restore: {package_path}"
                )
            publication_confirmed = True
            if not recovery_lease.detach_marker_at(
                directory_descriptor=backup_descriptor,
                expected_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    f"could not detach confirmed recovery marker: {package_path}"
                )
            self._best_effort_cleanup_barrier(package_path)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            if (
                recovery_lease is not None
                and parent_descriptor is not None
                and parent_identity is not None
                and backup_identity is not None
                and backup_descriptor is not None
                and not publication_confirmed
            ):
                visible_now = self._marked_publication_matches(
                    recovery_lease,
                    package_path,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    package_identity=backup_identity,
                    directory_descriptor=backup_descriptor,
                )
                restore_visible = restore_visible or visible_now
                if restore_visible and visible_now:
                    raise ProjectStoreError(
                        "RECOVERY_PUBLISH_UNKNOWN: the committed backup is visible as "
                        "the project package, but its namespace durability could not "
                        f"be confirmed: {exc}"
                    ) from exc
            raise ProjectStoreError(f"could not restore interrupted save backup: {exc}") from exc
        finally:
            if recovery_lease is not None:
                # Keep a durable marker linked until publication is confirmed.
                # Always release the in-process lock, including cancellation.
                recovery_lease.release(remove_marker=False)
            _close_descriptor(manifest_descriptor)
            _close_descriptor(backup_descriptor)
            _close_descriptor(parent_descriptor)

    def _confirm_marked_recovery_publication(
        self,
        package_path: Path,
        *,
        pinned_parent_descriptor: int | None = None,
    ) -> None:
        """Retry the strict parent barrier for a visible marked package."""
        marker_path = package_path / ACTIVE_DIRECTORY_LOCK_NAME
        if not _entry_exists(marker_path):
            return

        parent_descriptor: int | None = None
        package_descriptor: int | None = None
        claim: ActiveDirectoryLease | None = None
        try:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            parent_before = package_path.parent.lstat()
            if not stat.S_ISDIR(parent_before.st_mode):
                raise ProjectStoreError(
                    f"project package parent is not a directory: {package_path.parent}"
                )
            if pinned_parent_descriptor is None:
                parent_descriptor = os.open(package_path.parent, directory_flags)
            else:
                parent_descriptor = os.dup(pinned_parent_descriptor)
            parent_opened = os.fstat(parent_descriptor)
            parent_identity = _identity(parent_opened)
            if parent_identity != _identity(parent_before):
                raise ProjectStoreError(
                    f"project package parent changed while opening: {package_path.parent}"
                )

            package_before = os.stat(
                package_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISDIR(package_before.st_mode):
                raise ProjectStoreError(
                    f"marked project package is not a real directory: {package_path}"
                )
            package_descriptor = os.open(
                package_path.name,
                directory_flags,
                dir_fd=parent_descriptor,
            )
            package_opened = os.fstat(package_descriptor)
            package_identity = _identity(package_opened)
            if package_identity != _identity(package_before):
                raise ProjectStoreError(
                    f"marked project package changed while opening: {package_path}"
                )

            claim = ActiveDirectoryLease.try_claim_existing_at(
                package_path,
                directory_descriptor=package_descriptor,
                expected_identity=package_identity,
                required_purposes=_PROJECT_PACKAGE_PUBLICATION_LEASE_PURPOSES,
            )
            if claim is None:
                raise ProjectStoreError(f"project recovery marker is not claimable: {package_path}")
            if not self._marked_publication_matches(
                claim,
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                package_identity=package_identity,
                directory_descriptor=package_descriptor,
            ):
                raise ProjectStoreError(
                    f"project package changed before recovery retry: {package_path}"
                )

            try:
                directory_descriptor_durability_barrier(
                    parent_descriptor,
                    package_path.parent,
                )
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                if self._marked_publication_matches(
                    claim,
                    package_path,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    package_identity=package_identity,
                    directory_descriptor=package_descriptor,
                ):
                    raise ProjectStoreError(
                        "RECOVERY_PUBLISH_UNKNOWN: the recovered project package is "
                        "visible, but its namespace durability is still unconfirmed: "
                        f"{exc}"
                    ) from exc
                raise ProjectStoreError(
                    f"project package changed during recovery retry: {package_path}"
                ) from exc

            if not self._marked_publication_matches(
                claim,
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                package_identity=package_identity,
                directory_descriptor=package_descriptor,
            ):
                raise ProjectStoreError(
                    f"project package changed during recovery retry: {package_path}"
                )
            if not claim.detach_marker_at(
                directory_descriptor=package_descriptor,
                expected_identity=package_identity,
            ):
                raise ProjectStoreError(
                    f"could not detach confirmed recovery marker: {package_path}"
                )
        except ProjectStoreError:
            raise
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise ProjectStoreError(
                f"could not confirm marked recovery publication: {exc}"
            ) from exc
        finally:
            if claim is not None:
                claim.release(remove_marker=False)
            _close_descriptor(package_descriptor)
            _close_descriptor(parent_descriptor)
        self._best_effort_cleanup_barrier(package_path)

    @staticmethod
    def _marked_publication_matches(
        lease: ActiveDirectoryLease,
        package_path: Path,
        *,
        parent_descriptor: int,
        parent_identity: tuple[int, int],
        package_identity: tuple[int, int],
        directory_descriptor: int,
    ) -> bool:
        try:
            parent_now = package_path.parent.lstat()
            package_now = os.stat(
                package_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return (
            stat.S_ISDIR(parent_now.st_mode)
            and _identity(parent_now) == parent_identity
            and stat.S_ISDIR(package_now.st_mode)
            and _identity(package_now) == package_identity
            and lease.marker_is_linked_at(
                directory_descriptor=directory_descriptor,
                expected_identity=package_identity,
            )
            and lease.owns_directory(package_path)
        )

    def _load_project_json(self, text: str) -> Project:
        try:
            raw = json.loads(text)
            if not isinstance(raw, dict):
                raise MigrationError("Project manifest root must be a JSON object.")
            result = self._migrations.migrate(raw)
            project = Project.model_validate(result.manifest)
        except (json.JSONDecodeError, MigrationError, ValueError) as exc:
            self.last_migration_steps = ()
            raise ProjectStoreError(str(exc)) from exc
        self.last_migration_steps = result.applied_steps
        return project
