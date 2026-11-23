from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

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
)
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageBusyError,
    ProjectPackageLease,
    ProjectPackageLeaseError,
    package_lease_scope,
)
from nova_layer.object_workflow.adapters.project_migrations import (
    OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION,
    ObjectWorkflowMigrationError,
    ObjectWorkflowMigrationRegistry,
    UnsupportedObjectWorkflowSchemaError,
)
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import (
    ProjectStoreError,
    ProjectStoreSession,
)

ASSET_DIRS = ("source", "masks", "intent", "extractions")

logger = logging.getLogger(__name__)

type _Identity = tuple[int, int]

_OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSE = "object_workflow_save_publish"
_OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE = "object_workflow_recovery_publish"
_OBJECT_WORKFLOW_BACKUP_DELETION_LEASE_PURPOSE = "object_workflow_backup_deletion"
_OBJECT_WORKFLOW_PACKAGE_PUBLICATION_LEASE_PURPOSES = frozenset(
    {
        _OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSE,
        _OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
    }
)
_OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSES = frozenset(
    {_OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE}
)
_OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSES = frozenset(
    {_OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSE}
)
_OBJECT_WORKFLOW_BACKUP_RETIREMENT_LEASE_PURPOSES = frozenset(
    {
        _OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
        _OBJECT_WORKFLOW_BACKUP_DELETION_LEASE_PURPOSE,
    }
)

# Preserve the established recovery fault-injection seam while forward commit
# renames use the public shared primitive directly.
_rename_directory_no_replace = rename_no_replace


def validate_relative_asset_path(relative_path: str) -> str:
    if not isinstance(relative_path, str) or not relative_path:
        raise ProjectStoreError("INVALID_ASSET_PATH", "asset path must be a non-empty string")
    if relative_path.startswith(("/", "\\")) or "\x00" in relative_path:
        raise ProjectStoreError(
            "INVALID_ASSET_PATH",
            f"absolute paths are forbidden: {relative_path}",
        )
    normalized = relative_path.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ProjectStoreError(
            "INVALID_ASSET_PATH",
            f"path traversal is forbidden: {relative_path}",
        )
    if len(parts) < 2 or parts[0] != "assets":
        raise ProjectStoreError(
            "INVALID_ASSET_PATH",
            f"asset path must be under assets/: {relative_path}",
        )
    return normalized


def canonicalize_project_asset_paths(project: Project) -> None:
    """Normalize every persisted asset reference without touching asset bytes."""
    for source in project.source_images:
        source.relative_asset_path = validate_relative_asset_path(source.relative_asset_path)
    for candidate_set in project.candidate_sets:
        for candidate in candidate_set.candidates:
            candidate.mask_relative_path = validate_relative_asset_path(
                candidate.mask_relative_path
            )
            candidate.preview_relative_path = validate_relative_asset_path(
                candidate.preview_relative_path
            )
    for hypothesis in project.hypotheses:
        hypothesis.mask_relative_path = validate_relative_asset_path(hypothesis.mask_relative_path)
    for confirmed in project.confirmed_objects:
        confirmed.mask_relative_path = validate_relative_asset_path(confirmed.mask_relative_path)
    for extraction in project.extraction_results:
        extraction.relative_asset_path = validate_relative_asset_path(
            extraction.relative_asset_path
        )


class _JsonProjectStoreSession:
    """Adapter-private wrapper that keeps the concrete package lease opaque."""

    def __init__(self, owner: JsonProjectStore, lease: ProjectPackageLease) -> None:
        self._owner = owner
        self._lease = lease

    @property
    def package_path(self) -> Path:
        return self._lease.package_path

    def matches(self, package_path: Path) -> bool:
        return self._lease.matches(package_path)

    def close(self) -> bool:
        return self._lease.release()


class JsonProjectStore:
    manifest_name = "manifest.json"

    def __init__(
        self,
        *,
        orphan_grace_seconds: float = DEFAULT_ORPHAN_GRACE_SECONDS,
        migration_registry: ObjectWorkflowMigrationRegistry | None = None,
    ) -> None:
        self._orphan_grace_seconds = max(0.0, float(orphan_grace_seconds))
        self._migration_registry = migration_registry or ObjectWorkflowMigrationRegistry()

    def acquire_session(self, package_path: Path) -> ProjectStoreSession:
        package_path = _canonical_package_slot(package_path)
        _require_directory_entry_or_missing(package_path, "project package")
        try:
            lease = ProjectPackageLease.acquire(package_path)
        except ProjectPackageBusyError as exc:
            raise ProjectStoreError("PACKAGE_BUSY", str(exc)) from exc
        except ProjectPackageLeaseError as exc:
            raise ProjectStoreError("PACKAGE_LOCK_FAILED", str(exc)) from exc
        return _JsonProjectStoreSession(self, lease)

    def save(
        self,
        project: Project,
        package_path: Path,
        assets: dict[str, bytes],
        *,
        session: ProjectStoreSession | None = None,
    ) -> None:
        package_path = _canonical_package_slot(package_path)
        _require_directory_entry_or_missing(package_path, "project package")

        # Freeze both caller-owned inputs before the transaction creates a lock,
        # temporary directory, or backup. The manifest and referenced-assets
        # validation therefore describe one immutable snapshot.
        manifest_text, asset_snapshot = _prepare_snapshot(project, assets)

        try:
            with self._package_access(package_path, session) as active_lease:
                with active_lease.pinned_parent_descriptor() as parent_descriptor:
                    _require_directory_entry_or_missing(package_path, "project package")
                    self._save_locked(
                        package_path,
                        parent_descriptor=parent_descriptor,
                        manifest_text=manifest_text,
                        assets=asset_snapshot,
                    )
        except ProjectStoreError:
            raise
        except ProjectPackageBusyError as exc:
            raise ProjectStoreError("PACKAGE_BUSY", str(exc)) from exc
        except ProjectPackageLeaseError as exc:
            raise ProjectStoreError("PACKAGE_LOCK_FAILED", str(exc)) from exc

    def _save_locked(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
        manifest_text: str,
        assets: dict[str, bytes],
    ) -> None:
        parent_opened = os.fstat(parent_descriptor)
        parent_identity = _identity(parent_opened)
        if not stat.S_ISDIR(parent_opened.st_mode) or not self._parent_path_matches(
            package_path,
            parent_descriptor=parent_descriptor,
            parent_identity=parent_identity,
        ):
            raise ProjectStoreError(
                "SAVE_FAILED",
                f"project package parent changed before save: {package_path.parent}",
            )
        backup_path = package_path.with_name(f"{package_path.name}.backup")
        self._restore_interrupted_save(
            package_path,
            parent_descriptor=parent_descriptor,
        )

        package_identity: _Identity | None = None
        if _entry_exists(package_path):
            _project, _assets, package_identity = _read_project_package(
                package_path,
                manifest_name=self.manifest_name,
                migration_registry=self._migration_registry,
            )
            _assert_plain_tree(package_path)
            if not self._directory_slot_matches(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    "SAVE_FAILED",
                    f"project package or parent changed during validation: {package_path}",
                )
            self._cleanup_orphaned_backup_tombstones(
                package_path,
                parent_descriptor=parent_descriptor,
            )
            if not self._directory_slot_matches(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    "SAVE_FAILED",
                    f"project package or parent changed during cleanup: {package_path}",
                )

        # A backup beside an existing canonical package is a leftover from a
        # save whose commit was already visible. It must be a valid, plain NOVA
        # package before the reserved recovery slot can be reused. The canonical
        # tree may come from a prior SAVE_COMMIT_UNKNOWN, so promote it to a
        # confirmed durable baseline before deleting the last known-good backup.
        if _entry_exists(backup_path):
            _project, _assets, stale_backup_identity = _read_project_package(
                backup_path,
                manifest_name=self.manifest_name,
                migration_registry=self._migration_registry,
            )
            _assert_plain_tree(backup_path)
            try:
                if package_identity is not None:
                    sync_directory_tree(package_path)
                    directory_durability_barrier(package_path.parent)
                    canonical_now = _require_plain_directory(
                        package_path,
                        "project package",
                    )
                    if _identity(canonical_now) != package_identity:
                        raise OSError(
                            "project package changed while confirming the durable "
                            f"baseline: {package_path}"
                        )
                self._retire_backup_for_cleanup(
                    package_path,
                    backup_path,
                    expected_identity=stale_backup_identity,
                )
            except Exception as exc:
                raise ProjectStoreError(
                    "SAVE_FAILED",
                    f"could not clear the previous project backup: {exc}",
                ) from exc

        self._cleanup_orphaned_temporaries(
            package_path,
            parent_descriptor=parent_descriptor,
        )
        if not self._parent_path_matches(
            package_path,
            parent_descriptor=parent_descriptor,
            parent_identity=parent_identity,
        ):
            raise ProjectStoreError(
                "SAVE_FAILED",
                f"project package parent changed during cleanup: {package_path.parent}",
            )
        temporary_path = package_path.with_name(f"{package_path.name}.{uuid4().hex}.tmp")
        temporary_lease: ActiveDirectoryLease | None = None
        backup_identity: _Identity | None = None
        final_rename_visible = False

        try:
            temporary_lease = ActiveDirectoryLease.create(
                temporary_path,
                purpose=_OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSE,
            )
            assets_root = temporary_path / "assets"
            for folder in ASSET_DIRS:
                (assets_root / folder).mkdir(parents=True, exist_ok=True)

            for relative_path, blob in assets.items():
                target = temporary_path.joinpath(*relative_path.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                _write_exclusive_bytes(target, blob)

            _write_exclusive_bytes(
                temporary_path / self.manifest_name,
                manifest_text.encode("utf-8"),
            )

            sync_directory_tree(temporary_path)
            # Order all new tree contents before either namespace swap.
            directory_durability_barrier(package_path.parent)

            if package_identity is not None:
                current = _require_plain_directory(package_path, "project package")
                if _identity(current) != package_identity:
                    raise ProjectStoreError(
                        "SAVE_FAILED",
                        f"project package changed before commit: {package_path}",
                    )
                # Arm rollback before the rename: a cancellation may arrive
                # after the namespace move but before the call returns.
                backup_identity = package_identity
                rename_no_replace(
                    package_path.name,
                    backup_path.name,
                    source_dir_fd=parent_descriptor,
                    destination_dir_fd=parent_descriptor,
                )
                backup_now = _entry_stat_at(parent_descriptor, backup_path.name)
                if (
                    backup_now is None
                    or not stat.S_ISDIR(backup_now.st_mode)
                    or _identity(backup_now) != backup_identity
                ):
                    raise ProjectStoreError(
                        "SAVE_FAILED",
                        f"project backup changed during commit: {backup_path}",
                    )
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
                published_before = _entry_stat_at(parent_descriptor, package_path.name)
                if published_before is None or not stat.S_ISDIR(published_before.st_mode):
                    raise OSError(f"published project is not a real directory: {package_path}")
                published_identity = _identity(published_before)
                published_descriptor = os.open(
                    package_path.name,
                    _directory_open_flags(),
                    dir_fd=parent_descriptor,
                )
                published_opened = os.fstat(published_descriptor)
                published_after_open = _entry_stat_at(parent_descriptor, package_path.name)
                if (
                    _identity(published_opened) != published_identity
                    or published_after_open is None
                    or _identity(published_after_open) != published_identity
                    or not temporary_lease.marker_is_linked_at(
                        directory_descriptor=published_descriptor,
                        expected_identity=published_identity,
                    )
                ):
                    raise OSError(f"project package changed while opening: {package_path}")

                # The visible rename is recorded by the lease before this strict
                # barrier. On failure the new package and old backup are preserved.
                directory_durability_barrier(package_path.parent)
                if not self._marked_directory_matches(
                    temporary_lease,
                    package_path,
                    directory_descriptor=published_descriptor,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    directory_identity=published_identity,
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
                # Keep release inside the guarded transaction. Cancellation after
                # marker detach must still be settled by the exception path.
                temporary_lease.release(remove_marker=False)
                if not self._directory_slot_matches(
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
            if temporary_lease is not None:
                final_rename_visible = (
                    settle_failed_directory_publish(
                        temporary_lease,
                        temporary_path,
                        package_path,
                    )
                    or final_rename_visible
                )

            package_in_locked_parent = _entry_stat_at(
                parent_descriptor,
                package_path.name,
            )
            if backup_identity is not None and package_in_locked_parent is None:
                try:
                    backup_in_locked_parent = _entry_stat_at(
                        parent_descriptor,
                        backup_path.name,
                    )
                    if (
                        backup_in_locked_parent is None
                        or not stat.S_ISDIR(backup_in_locked_parent.st_mode)
                        or _identity(backup_in_locked_parent) != backup_identity
                    ):
                        raise ProjectStoreError(
                            "SAVE_FAILED",
                            f"project backup changed before restore: {backup_path}",
                        )
                    # Reuse the marker-backed recovery publisher. If the
                    # rollback rename becomes visible but its parent barrier
                    # fails, the canonical marker makes confirmation retryable
                    # on the next load or save.
                    self._restore_interrupted_save(
                        package_path,
                        parent_descriptor=parent_descriptor,
                    )
                except BaseException as restore_exc:
                    if not isinstance(restore_exc, Exception):
                        raise
                    if isinstance(exc, Exception):
                        raise ProjectStoreError(
                            "SAVE_FAILED",
                            "could not save project and could not restore its committed "
                            f"backup: {restore_exc} (original error: {exc})",
                        ) from restore_exc
                    logger.warning(
                        "Object Workflow save was cancelled and its committed backup "
                        "could not be restored immediately: %s",
                        backup_path,
                        exc_info=True,
                    )

            if not isinstance(exc, Exception):
                raise

            if final_rename_visible:
                raise ProjectStoreError(
                    "SAVE_COMMIT_UNKNOWN",
                    "the new project package is visible, but its durability could not "
                    f"be confirmed: {exc}",
                ) from exc
            if isinstance(exc, ProjectStoreError):
                raise
            raise ProjectStoreError("SAVE_FAILED", f"could not save project: {exc}") from exc

        # The final rename plus barrier above is the commit point. Cleanup is
        # deliberately best-effort so a committed new package is never reported
        # to callers as a failed save.
        if _entry_exists(backup_path):
            try:
                if backup_identity is not None:
                    backup_now = _require_plain_directory(backup_path, "project backup")
                    if _identity(backup_now) != backup_identity:
                        raise OSError(f"project backup changed after commit: {backup_path}")
                    self._retire_backup_for_cleanup(
                        package_path,
                        backup_path,
                        expected_identity=backup_identity,
                    )
            except Exception:
                logger.warning(
                    "Object Workflow save committed but backup cleanup failed: %s",
                    backup_path,
                    exc_info=True,
                )
        self._cleanup_orphaned_temporaries(
            package_path,
            parent_descriptor=parent_descriptor,
        )
        self._cleanup_orphaned_backup_tombstones(
            package_path,
            parent_descriptor=parent_descriptor,
        )
        self._best_effort_cleanup_barrier(package_path.parent)

    def load(
        self,
        package_path: Path,
        *,
        session: ProjectStoreSession | None = None,
    ) -> tuple[Project, dict[str, bytes]]:
        package_path = _canonical_package_slot(package_path)
        _require_directory_entry_or_missing(package_path, "project package")
        try:
            with self._package_access(package_path, session) as active_lease:
                with active_lease.pinned_parent_descriptor() as parent_descriptor:
                    _require_directory_entry_or_missing(package_path, "project package")
                    self._restore_interrupted_save(
                        package_path,
                        parent_descriptor=parent_descriptor,
                    )
                    project, assets, package_identity = _read_project_package(
                        package_path,
                        manifest_name=self.manifest_name,
                        migration_registry=self._migration_registry,
                    )
                    parent_opened = os.fstat(parent_descriptor)
                    parent_identity = _identity(parent_opened)
                    self._cleanup_inactive_package_marker(
                        package_path,
                        parent_descriptor=parent_descriptor,
                        parent_identity=parent_identity,
                        package_identity=package_identity,
                    )
                    self._cleanup_orphaned_temporaries(
                        package_path,
                        parent_descriptor=parent_descriptor,
                    )
                    self._cleanup_orphaned_backup_tombstones(
                        package_path,
                        parent_descriptor=parent_descriptor,
                    )
                    if not self._directory_slot_matches(
                        package_path,
                        parent_descriptor=parent_descriptor,
                        parent_identity=parent_identity,
                        directory_identity=package_identity,
                    ):
                        raise ProjectStoreError(
                            "LOAD_FAILED",
                            f"project package or parent changed during load: {package_path}",
                        )
                    return project, assets
        except ProjectStoreError:
            raise
        except ProjectPackageBusyError as exc:
            raise ProjectStoreError("PACKAGE_BUSY", str(exc)) from exc
        except ProjectPackageLeaseError as exc:
            raise ProjectStoreError("PACKAGE_LOCK_FAILED", str(exc)) from exc

    @contextmanager
    def _package_access(
        self,
        package_path: Path,
        session: ProjectStoreSession | None,
    ) -> Iterator[ProjectPackageLease]:
        if session is None:
            with package_lease_scope(package_path) as one_shot:
                yield one_shot
            return
        if not isinstance(session, _JsonProjectStoreSession) or session._owner is not self:
            raise ProjectStoreError(
                "PACKAGE_SESSION_INVALID",
                "project package session was not created by this store",
            )
        if not session.matches(package_path):
            raise ProjectStoreError(
                "PACKAGE_SESSION_INVALID",
                f"project package session does not cover: {package_path}",
            )
        with package_lease_scope(package_path, session._lease) as borrowed:
            yield borrowed

    def _restore_interrupted_save(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
    ) -> None:
        """Restore a committed backup through the lease-pinned package parent."""
        parent_opened = os.fstat(parent_descriptor)
        parent_identity = _identity(parent_opened)
        if not stat.S_ISDIR(parent_opened.st_mode) or not self._parent_path_matches(
            package_path,
            parent_descriptor=parent_descriptor,
            parent_identity=parent_identity,
        ):
            raise ProjectStoreError(
                "RECOVERY_FAILED",
                f"project package parent changed before recovery: {package_path.parent}",
            )

        package_before = _entry_stat_at(parent_descriptor, package_path.name)
        if package_before is not None:
            if not stat.S_ISDIR(package_before.st_mode):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package is not a real directory: {package_path}",
                )
            self._confirm_marked_recovery_publication(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                package_identity=_identity(package_before),
            )
            return

        backup_path = package_path.with_name(f"{package_path.name}.backup")
        backup_before = _entry_stat_at(parent_descriptor, backup_path.name)
        if backup_before is None:
            if not self._parent_path_matches(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package parent changed during recovery: {package_path.parent}",
                )
            return
        if not stat.S_ISDIR(backup_before.st_mode):
            raise ProjectStoreError(
                "RECOVERY_FAILED",
                f"interrupted project backup is not a real directory: {backup_path}",
            )

        backup_descriptor: int | None = None
        recovery_lease: ActiveDirectoryLease | None = None
        backup_identity = _identity(backup_before)
        publish_attempted = False
        publication_confirmed = False
        try:
            backup_descriptor = os.open(
                backup_path.name,
                _directory_open_flags(),
                dir_fd=parent_descriptor,
            )
            backup_opened = os.fstat(backup_descriptor)
            backup_after_open = _entry_stat_at(parent_descriptor, backup_path.name)
            if (
                not stat.S_ISDIR(backup_opened.st_mode)
                or _identity(backup_opened) != backup_identity
                or backup_after_open is None
                or _identity(backup_after_open) != backup_identity
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"interrupted project backup changed while opening: {backup_path}",
                )

            _project, _assets, validated_identity = _read_project_package(
                backup_path,
                manifest_name=self.manifest_name,
                migration_registry=self._migration_registry,
            )
            _assert_plain_tree(backup_path)
            if validated_identity != backup_identity or not self._directory_slot_matches(
                backup_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"interrupted project backup changed before restore: {backup_path}",
                )

            marker = _entry_stat_at(backup_descriptor, ACTIVE_DIRECTORY_LOCK_NAME)
            if marker is not None:
                recovery_lease = ActiveDirectoryLease.try_claim_existing_at(
                    backup_path,
                    directory_descriptor=backup_descriptor,
                    expected_identity=backup_identity,
                    required_purposes=_OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSES,
                )
                if recovery_lease is None:
                    raise ProjectStoreError(
                        "RECOVERY_FAILED",
                        f"interrupted project backup marker is not claimable: {backup_path}",
                    )
            else:
                recovery_lease = ActiveDirectoryLease.attach_existing_at(
                    backup_path,
                    directory_descriptor=backup_descriptor,
                    expected_identity=backup_identity,
                    purpose=_OBJECT_WORKFLOW_RECOVERY_PUBLISH_LEASE_PURPOSE,
                )
            if not self._marked_directory_matches(
                recovery_lease,
                backup_path,
                directory_descriptor=backup_descriptor,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"interrupted project backup changed while marking: {backup_path}",
                )

            # The marker is persisted through the already-open backup inode.
            # Publication and its strict parent barrier are both then anchored
            # to the parent descriptor acquired with the package lock.
            directory_descriptor_durability_barrier(
                backup_descriptor,
                backup_path,
            )
            if not self._marked_directory_matches(
                recovery_lease,
                backup_path,
                directory_descriptor=backup_descriptor,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"interrupted project backup changed before publish: {backup_path}",
                )
            if _entry_stat_at(parent_descriptor, package_path.name) is not None:
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package appeared during backup restore: {package_path}",
                )

            publish_attempted = True
            _rename_directory_no_replace(
                backup_path.name,
                package_path.name,
                source_dir_fd=parent_descriptor,
                destination_dir_fd=parent_descriptor,
            )
            if not self._marked_directory_matches(
                recovery_lease,
                package_path,
                directory_descriptor=backup_descriptor,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"restored project package changed before confirmation: {package_path}",
                )
            directory_descriptor_durability_barrier(
                parent_descriptor,
                package_path.parent,
            )
            if not self._marked_directory_matches(
                recovery_lease,
                package_path,
                directory_descriptor=backup_descriptor,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    "project package or parent changed during recovery confirmation: "
                    f"{package_path}",
                )
            publication_confirmed = True
            if not recovery_lease.detach_marker_at(
                directory_descriptor=backup_descriptor,
                expected_identity=backup_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"could not detach confirmed recovery marker: {package_path}",
                )
            self._best_effort_descriptor_cleanup_barrier(
                backup_descriptor,
                package_path,
            )
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            visible_now = (
                recovery_lease is not None
                and backup_descriptor is not None
                and publish_attempted
                and not publication_confirmed
                and self._marked_directory_matches(
                    recovery_lease,
                    package_path,
                    directory_descriptor=backup_descriptor,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    directory_identity=backup_identity,
                )
            )
            if visible_now:
                raise ProjectStoreError(
                    "RECOVERY_PUBLISH_UNKNOWN",
                    "the committed backup is visible as the project package, but "
                    f"its namespace durability could not be confirmed: {exc}",
                ) from exc
            if isinstance(exc, ProjectStoreError):
                raise
            raise ProjectStoreError(
                "RECOVERY_FAILED",
                f"could not restore interrupted project backup: {exc}",
            ) from exc
        finally:
            try:
                if recovery_lease is not None:
                    # Marker publication is monotonic. Retain it until the
                    # descriptor-backed parent barrier has been confirmed.
                    recovery_lease.release(remove_marker=False)
            finally:
                _close_descriptor(backup_descriptor)

    def _confirm_marked_recovery_publication(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
        parent_identity: _Identity,
        package_identity: _Identity,
    ) -> None:
        """Retry a marked publication without reopening its parent by path."""
        package_descriptor: int | None = None
        claim: ActiveDirectoryLease | None = None
        try:
            if not self._directory_slot_matches(
                package_path,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package changed before recovery retry: {package_path}",
                )
            package_descriptor = os.open(
                package_path.name,
                _directory_open_flags(),
                dir_fd=parent_descriptor,
            )
            package_opened = os.fstat(package_descriptor)
            package_after_open = _entry_stat_at(parent_descriptor, package_path.name)
            if (
                not stat.S_ISDIR(package_opened.st_mode)
                or _identity(package_opened) != package_identity
                or package_after_open is None
                or _identity(package_after_open) != package_identity
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"marked project package changed while opening: {package_path}",
                )

            marker = _entry_stat_at(package_descriptor, ACTIVE_DIRECTORY_LOCK_NAME)
            if marker is None:
                if not self._directory_slot_matches(
                    package_path,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    directory_identity=package_identity,
                ):
                    raise ProjectStoreError(
                        "RECOVERY_FAILED",
                        f"project package changed during recovery check: {package_path}",
                    )
                return

            claim = ActiveDirectoryLease.try_claim_existing_at(
                package_path,
                directory_descriptor=package_descriptor,
                expected_identity=package_identity,
                required_purposes=_OBJECT_WORKFLOW_PACKAGE_PUBLICATION_LEASE_PURPOSES,
            )
            if claim is None:
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project recovery marker is not claimable: {package_path}",
                )
            if not self._marked_directory_matches(
                claim,
                package_path,
                directory_descriptor=package_descriptor,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package changed before recovery retry: {package_path}",
                )
            try:
                directory_descriptor_durability_barrier(
                    parent_descriptor,
                    package_path.parent,
                )
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                if self._marked_directory_matches(
                    claim,
                    package_path,
                    directory_descriptor=package_descriptor,
                    parent_descriptor=parent_descriptor,
                    parent_identity=parent_identity,
                    directory_identity=package_identity,
                ):
                    raise ProjectStoreError(
                        "RECOVERY_PUBLISH_UNKNOWN",
                        "the recovered project package is visible, but its namespace "
                        f"durability is still unconfirmed: {exc}",
                    ) from exc
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package changed during recovery retry: {package_path}",
                ) from exc
            if not self._marked_directory_matches(
                claim,
                package_path,
                directory_descriptor=package_descriptor,
                parent_descriptor=parent_descriptor,
                parent_identity=parent_identity,
                directory_identity=package_identity,
            ):
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"project package changed during recovery retry: {package_path}",
                )
            try:
                detached = claim.detach_marker_at(
                    directory_descriptor=package_descriptor,
                    expected_identity=package_identity,
                )
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"could not detach confirmed recovery marker: {package_path}: {exc}",
                ) from exc
            if not detached:
                raise ProjectStoreError(
                    "RECOVERY_FAILED",
                    f"could not detach confirmed recovery marker: {package_path}",
                )
            self._best_effort_descriptor_cleanup_barrier(
                package_descriptor,
                package_path,
            )
        except ProjectStoreError:
            raise
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            raise ProjectStoreError(
                "RECOVERY_FAILED",
                f"could not confirm marked recovery publication: {exc}",
            ) from exc
        finally:
            try:
                if claim is not None:
                    claim.release(remove_marker=False)
            finally:
                _close_descriptor(package_descriptor)

    @staticmethod
    def _parent_path_matches(
        package_path: Path,
        *,
        parent_descriptor: int,
        parent_identity: _Identity,
    ) -> bool:
        try:
            parent_now = package_path.parent.lstat()
            parent_opened = os.fstat(parent_descriptor)
        except OSError:
            return False
        return (
            stat.S_ISDIR(parent_now.st_mode)
            and stat.S_ISDIR(parent_opened.st_mode)
            and _identity(parent_now) == parent_identity
            and _identity(parent_opened) == parent_identity
        )

    @classmethod
    def _directory_slot_matches(
        cls,
        directory_path: Path,
        *,
        parent_descriptor: int,
        parent_identity: _Identity,
        directory_identity: _Identity,
    ) -> bool:
        if not cls._parent_path_matches(
            directory_path,
            parent_descriptor=parent_descriptor,
            parent_identity=parent_identity,
        ):
            return False
        try:
            current = os.stat(
                directory_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return stat.S_ISDIR(current.st_mode) and _identity(current) == directory_identity

    @classmethod
    def _marked_directory_matches(
        cls,
        lease: ActiveDirectoryLease,
        directory_path: Path,
        *,
        directory_descriptor: int,
        parent_descriptor: int,
        parent_identity: _Identity,
        directory_identity: _Identity,
    ) -> bool:
        return cls._directory_slot_matches(
            directory_path,
            parent_descriptor=parent_descriptor,
            parent_identity=parent_identity,
            directory_identity=directory_identity,
        ) and lease.marker_is_linked_at(
            directory_descriptor=directory_descriptor,
            expected_identity=directory_identity,
        )

    def _cleanup_inactive_package_marker(
        self,
        package_path: Path,
        *,
        parent_descriptor: int,
        parent_identity: _Identity,
        package_identity: _Identity,
    ) -> None:
        if not self._directory_slot_matches(
            package_path,
            parent_descriptor=parent_descriptor,
            parent_identity=parent_identity,
            directory_identity=package_identity,
        ):
            return

        package_descriptor: int | None = None
        claim: ActiveDirectoryLease | None = None
        try:
            package_descriptor = os.open(
                package_path.name,
                _directory_open_flags(),
                dir_fd=parent_descriptor,
            )
            package_opened = os.fstat(package_descriptor)
            package_after_open = _entry_stat_at(parent_descriptor, package_path.name)
            if (
                not stat.S_ISDIR(package_opened.st_mode)
                or _identity(package_opened) != package_identity
                or package_after_open is None
                or _identity(package_after_open) != package_identity
            ):
                return
            claim = ActiveDirectoryLease.try_claim_existing_at(
                package_path,
                directory_descriptor=package_descriptor,
                expected_identity=package_identity,
                required_purposes=_OBJECT_WORKFLOW_PACKAGE_PUBLICATION_LEASE_PURPOSES,
            )
            if claim is None:
                return
            if not claim.detach_marker_at(
                directory_descriptor=package_descriptor,
                expected_identity=package_identity,
            ):
                logger.warning("Could not detach inactive Object Workflow marker: %s", package_path)
        finally:
            if claim is not None:
                claim.release(remove_marker=False)
            _close_descriptor(package_descriptor)

    def _cleanup_orphaned_temporaries(
        self,
        package_path: Path,
        *,
        parent_descriptor: int | None = None,
    ) -> None:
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
            try:
                removed = remove_inactive_leased_directory(
                    candidate,
                    minimum_age_seconds=self._orphan_grace_seconds,
                    required_purposes=_OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSES,
                    expected_identity=expected_identity,
                )
            except Exception:
                logger.warning(
                    "Object Workflow temporary cleanup failed: %s",
                    candidate,
                    exc_info=True,
                )
                continue
            if removed:
                logger.info("Removed orphaned Object Workflow save directory: %s", candidate)
                continue
            if expected_identity is not None and not _path_matches_identity(
                candidate,
                expected_identity,
                expect_directory=True,
            ):
                continue
            inspection = inspect_directory_retirement(
                candidate,
                required_purposes=_OBJECT_WORKFLOW_SAVE_PUBLISH_LEASE_PURPOSES,
            )
            if inspection is not None and not inspection.automatic_cleanup_allowed:
                logger.warning(
                    "Preserved Object Workflow save directory: %s (state=%s, action=%s): %s",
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
                    required_purposes=_OBJECT_WORKFLOW_BACKUP_RETIREMENT_LEASE_PURPOSES,
                    expected_identity=expected_identity,
                )
            except Exception:
                logger.warning(
                    "Object Workflow backup tombstone cleanup failed: %s",
                    candidate,
                    exc_info=True,
                )
                continue
            if removed:
                logger.info(
                    "Removed orphaned Object Workflow backup tombstone: %s",
                    candidate,
                )
                continue
            if expected_identity is not None and not _path_matches_identity(
                candidate,
                expected_identity,
                expect_directory=True,
            ):
                continue
            inspection = inspect_directory_retirement(
                candidate,
                required_purposes=_OBJECT_WORKFLOW_BACKUP_RETIREMENT_LEASE_PURPOSES,
            )
            if inspection is not None and not inspection.automatic_cleanup_allowed:
                logger.warning(
                    "Preserved Object Workflow backup tombstone: %s (state=%s, action=%s): %s",
                    candidate,
                    inspection.state,
                    inspection.action,
                    inspection.message,
                )

    def _retire_backup_for_cleanup(
        self,
        package_path: Path,
        backup_path: Path,
        *,
        expected_identity: _Identity,
    ) -> None:
        """Free the reserved backup slot before best-effort recursive cleanup.

        The marker is the collector's ownership proof. It is made durable before
        the backup is atomically renamed, and recursive deletion only starts after
        the tombstone rename itself is durably ordered.
        """
        backup_now = _require_plain_directory(backup_path, "project backup")
        if _identity(backup_now) != expected_identity:
            raise OSError(f"project backup changed before retirement: {backup_path}")

        lease: ActiveDirectoryLease | None = None
        tombstone_path: Path | None = None
        renamed = False
        try:
            marker_path = backup_path / ACTIVE_DIRECTORY_LOCK_NAME
            if _entry_exists(marker_path):
                lease = ActiveDirectoryLease.try_claim_existing(
                    backup_path,
                    required_purposes=_OBJECT_WORKFLOW_BACKUP_RETIREMENT_LEASE_PURPOSES,
                )
                if lease is None:
                    raise OSError(f"project backup cleanup marker is not claimable: {backup_path}")
            else:
                lease = ActiveDirectoryLease.attach_existing(
                    backup_path,
                    purpose=_OBJECT_WORKFLOW_BACKUP_DELETION_LEASE_PURPOSE,
                )

            if not lease.owns_directory(backup_path):
                raise OSError(
                    f"project backup changed while attaching cleanup marker: {backup_path}"
                )
            backup_after = _require_plain_directory(backup_path, "project backup")
            if _identity(backup_after) != expected_identity:
                raise OSError(f"project backup changed before retirement: {backup_path}")

            # The marker must survive a crash whenever the tombstone rename does.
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
                # The ownership probe and marker detach are cancellation points;
                # always close the descriptor even if either is interrupted.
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
                "Object Workflow backup was retired but tombstone cleanup raised: %s",
                tombstone_path,
                exc_info=True,
            )
            return
        if not removed:
            logger.warning(
                "Object Workflow backup was retired but tombstone cleanup is pending: %s",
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
        raise OSError(f"could not restore unowned Object Workflow backup entry: {backup_path}")

    @staticmethod
    def _best_effort_cleanup_barrier(path: Path) -> None:
        try:
            directory_durability_barrier(path)
        except Exception:
            logger.warning(
                "Object Workflow committed state cleanup barrier failed: %s",
                path,
                exc_info=True,
            )

    @staticmethod
    def _best_effort_descriptor_cleanup_barrier(
        descriptor: int,
        display_path: Path,
    ) -> None:
        try:
            directory_descriptor_durability_barrier(descriptor, display_path)
        except Exception:
            logger.warning(
                "Object Workflow committed state cleanup barrier failed: %s",
                display_path,
                exc_info=True,
            )


def _canonical_package_slot(package_path: Path) -> Path:
    candidate = Path(package_path).expanduser()
    if not candidate.name or candidate.name in {".", ".."} or not candidate.name.endswith(".nova"):
        raise ProjectStoreError(
            "INVALID_PACKAGE_PATH",
            f"project package must be a named .nova directory: {candidate}",
        )
    try:
        parent = candidate.parent.resolve(strict=True)
        parent_stat = parent.lstat()
    except OSError as exc:
        raise ProjectStoreError(
            "INVALID_PACKAGE_PATH",
            f"project package parent is unavailable: {candidate.parent}: {exc}",
        ) from exc
    if not stat.S_ISDIR(parent_stat.st_mode):
        raise ProjectStoreError(
            "INVALID_PACKAGE_PATH",
            f"project package parent is not a directory: {parent}",
        )
    return parent / candidate.name


def _prepare_snapshot(
    project: Project,
    assets: dict[str, bytes],
) -> tuple[str, dict[str, bytes]]:
    try:
        payload = project.model_dump(mode="json", by_alias=True)
        snapshot = Project.model_validate(payload)
        canonicalize_project_asset_paths(snapshot)
        # Serialize the detached snapshot without re-entering a caller override
        # on Project.model_dump; the caller-owned model is observed exactly once.
        payload = BaseModel.model_dump(snapshot, mode="json", by_alias=True)
        if payload.get("schema_version") != OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION:
            raise ProjectStoreError(
                "SAVE_FAILED",
                "Object Workflow writer schema does not match the configured "
                f"write version {OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION!r}",
            )
        manifest_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    except ProjectStoreError:
        raise
    except Exception as exc:
        raise ProjectStoreError("SAVE_FAILED", f"could not serialize project: {exc}") from exc

    asset_snapshot: dict[str, bytes] = {}
    for relative_path, blob in assets.items():
        safe = validate_relative_asset_path(relative_path)
        if safe in asset_snapshot:
            raise ProjectStoreError(
                "INVALID_ASSET_PATH",
                f"multiple asset paths normalize to the same destination: {safe}",
            )
        try:
            asset_snapshot[safe] = bytes(blob)
        except Exception as exc:
            raise ProjectStoreError(
                "SAVE_FAILED",
                f"asset is not byte data: {relative_path}: {exc}",
            ) from exc

    referenced = {validate_relative_asset_path(path) for path in _iter_relative_paths(snapshot)}
    missing = sorted(referenced.difference(asset_snapshot))
    if missing:
        raise ProjectStoreError(
            "MISSING_ASSET",
            f"project snapshot references assets that were not supplied: {', '.join(missing)}",
        )
    _validate_source_asset_integrity(
        snapshot,
        asset_snapshot,
        error_code="SAVE_FAILED",
    )
    return manifest_text, asset_snapshot


def _read_project_package(
    package_path: Path,
    *,
    manifest_name: str,
    migration_registry: ObjectWorkflowMigrationRegistry,
    load_assets: bool = True,
) -> tuple[Project, dict[str, bytes], _Identity]:
    root_before = _require_plain_directory(package_path, "project package")
    root_identity = _identity(root_before)
    root_descriptor: int | None = None
    try:
        root_descriptor = os.open(package_path, _directory_open_flags())
        root_opened = os.fstat(root_descriptor)
        if _identity(root_opened) != root_identity:
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"project package changed while opening: {package_path}",
            )

        manifest_bytes = _read_regular_file_at(
            root_descriptor,
            manifest_name,
            display_path=package_path / manifest_name,
        )
        try:
            raw = json.loads(manifest_bytes.decode("utf-8"))
        except Exception as exc:
            raise ProjectStoreError("LOAD_FAILED", f"could not parse manifest: {exc}") from exc
        if not isinstance(raw, dict):
            raise ProjectStoreError("LOAD_FAILED", "project manifest root must be an object")

        try:
            migration = migration_registry.migrate(raw)
        except UnsupportedObjectWorkflowSchemaError as exc:
            raise ProjectStoreError(
                "UNSUPPORTED_SCHEMA",
                str(exc),
            ) from exc
        except ObjectWorkflowMigrationError as exc:
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"could not migrate project document: {exc}",
            ) from exc
        try:
            project = Project.model_validate(migration.manifest)

            from nova_layer.object_workflow.domain.generation import (
                migrate_project_generation_history,
            )

            migrate_project_generation_history(project)
            project = Project.model_validate(project.model_dump(mode="json"))
            canonicalize_project_asset_paths(project)
        except Exception as exc:
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"invalid or non-migratable project document: {exc}",
            ) from exc
        verified_assets: dict[str, bytes] = {}
        loaded_assets: dict[str, bytes] = {}
        for relative_path in _iter_relative_paths(project):
            safe = validate_relative_asset_path(relative_path)
            if safe in verified_assets:
                continue
            contents = _read_regular_file_at(
                root_descriptor,
                safe,
                display_path=package_path.joinpath(*safe.split("/")),
            )
            verified_assets[safe] = contents
            if load_assets:
                loaded_assets[safe] = contents

        _validate_source_asset_integrity(
            project,
            verified_assets,
            error_code="LOAD_FAILED",
        )

        root_after = package_path.lstat()
        if not stat.S_ISDIR(root_after.st_mode) or _identity(root_after) != root_identity:
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"project package changed while reading: {package_path}",
            )
        return project, loaded_assets, root_identity
    except ProjectStoreError:
        raise
    except OSError as exc:
        raise ProjectStoreError("LOAD_FAILED", f"could not load project: {exc}") from exc
    finally:
        _close_descriptor(root_descriptor)


def _validate_source_asset_integrity(
    project: Project,
    assets: dict[str, bytes],
    *,
    error_code: str,
) -> None:
    """Check every persisted SourceImage against its authoritative metadata."""
    measurements: dict[str, tuple[int, str]] = {}
    for source in project.source_images:
        safe = validate_relative_asset_path(source.relative_asset_path)
        payload = assets.get(safe)
        if payload is None:
            raise ProjectStoreError(
                error_code,
                f"source asset is unavailable for integrity validation: {safe}",
            )
        measured = measurements.get(safe)
        if measured is None:
            measured = (len(payload), hashlib.sha256(payload).hexdigest())
            measurements[safe] = measured
        byte_size, fingerprint = measured
        if byte_size != source.byte_size:
            raise ProjectStoreError(
                error_code,
                f"source asset byte size does not match project metadata: {safe}",
            )
        if fingerprint != source.content_fingerprint:
            raise ProjectStoreError(
                error_code,
                f"source asset fingerprint does not match project metadata: {safe}",
            )


def _read_regular_file_at(
    root_descriptor: int,
    relative_path: str,
    *,
    display_path: Path,
) -> bytes:
    parts = relative_path.split("/")
    directory_descriptor = root_descriptor
    opened_directories: list[int] = []
    file_descriptor: int | None = None
    try:
        for part in parts[:-1]:
            before = os.stat(part, dir_fd=directory_descriptor, follow_symlinks=False)
            if not stat.S_ISDIR(before.st_mode):
                raise ProjectStoreError(
                    "LOAD_FAILED",
                    f"asset ancestry is not a real directory: {display_path}",
                )
            child = os.open(part, _directory_open_flags(), dir_fd=directory_descriptor)
            opened = os.fstat(child)
            after = os.stat(part, dir_fd=directory_descriptor, follow_symlinks=False)
            if _identity(opened) != _identity(before) or _identity(after) != _identity(opened):
                _close_descriptor(child)
                raise ProjectStoreError(
                    "LOAD_FAILED",
                    f"asset ancestry changed while opening: {display_path}",
                )
            opened_directories.append(child)
            directory_descriptor = child

        leaf = parts[-1]
        before = os.stat(leaf, dir_fd=directory_descriptor, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"project file is not a regular file: {display_path}",
            )
        file_descriptor = os.open(
            leaf,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=directory_descriptor,
        )
        opened = os.fstat(file_descriptor)
        if _identity(opened) != _identity(before):
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"project file changed while opening: {display_path}",
            )
        contents = _read_descriptor_bytes(file_descriptor)
        after = os.stat(leaf, dir_fd=directory_descriptor, follow_symlinks=False)
        if _identity(after) != _identity(opened):
            raise ProjectStoreError(
                "LOAD_FAILED",
                f"project file changed while reading: {display_path}",
            )
        return contents
    except FileNotFoundError as exc:
        raise ProjectStoreError("LOAD_FAILED", f"missing project file: {display_path}") from exc
    except ProjectStoreError:
        raise
    except OSError as exc:
        raise ProjectStoreError(
            "LOAD_FAILED",
            f"could not read project file {display_path}: {exc}",
        ) from exc
    finally:
        _close_descriptor(file_descriptor)
        for descriptor in reversed(opened_directories):
            _close_descriptor(descriptor)


def _assert_plain_tree(root: Path) -> None:
    pending = [root]
    while pending:
        directory = pending.pop()
        directory_stat = directory.lstat()
        if not stat.S_ISDIR(directory_stat.st_mode):
            raise ProjectStoreError(
                "UNSAFE_PACKAGE",
                f"project package contains a symbolic link or special entry: {directory}",
            )
        try:
            with os.scandir(directory) as entries:
                children = [
                    (Path(entry.path), entry.stat(follow_symlinks=False)) for entry in entries
                ]
        except OSError as exc:
            raise ProjectStoreError(
                "UNSAFE_PACKAGE",
                f"could not inspect project package tree: {directory}: {exc}",
            ) from exc
        for child, child_stat in children:
            if stat.S_ISDIR(child_stat.st_mode):
                pending.append(child)
            elif not stat.S_ISREG(child_stat.st_mode):
                raise ProjectStoreError(
                    "UNSAFE_PACKAGE",
                    f"project package contains a symbolic link or special entry: {child}",
                )


def _write_exclusive_bytes(path: Path, contents: bytes) -> None:
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        remaining = memoryview(contents)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError(f"could not complete write: {path}")
            remaining = remaining[written:]
    finally:
        _close_descriptor(descriptor)


def _require_directory_entry_or_missing(path: Path, label: str) -> os.stat_result | None:
    try:
        return _require_plain_directory(path, label)
    except FileNotFoundError:
        return None


def _require_plain_directory(path: Path, label: str) -> os.stat_result:
    value = path.lstat()
    if not stat.S_ISDIR(value.st_mode):
        raise ProjectStoreError(
            "UNSAFE_PACKAGE",
            f"{label} is not a real directory: {path}",
        )
    return value


def _entry_exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _path_matches_identity(
    path: Path,
    expected_identity: _Identity,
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
) -> list[tuple[Path, _Identity | None]]:
    if parent_descriptor is None:
        return [(candidate, None) for candidate in parent_path.iterdir()]

    candidates: list[tuple[Path, _Identity | None]] = []
    with os.scandir(parent_descriptor) as entries:
        for entry in entries:
            try:
                entry_stat = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            candidates.append((parent_path / entry.name, _identity(entry_stat)))
    return candidates


def _entry_stat_at(parent_descriptor: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _identity(value: os.stat_result) -> _Identity:
    return value.st_dev, value.st_ino


def _directory_open_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _read_descriptor_bytes(descriptor: int) -> bytes:
    chunks: list[bytes] = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _close_descriptor(descriptor: int | None) -> None:
    if descriptor is None:
        return
    try:
        os.close(descriptor)
    except OSError:
        pass


def _iter_relative_paths(project: Project) -> list[str]:
    paths: list[str] = []
    for source in project.source_images:
        paths.append(source.relative_asset_path)
    for candidate_set in project.candidate_sets:
        for candidate in candidate_set.candidates:
            paths.append(candidate.mask_relative_path)
            if candidate.preview_relative_path != candidate.mask_relative_path:
                paths.append(candidate.preview_relative_path)
    for hypothesis in project.hypotheses:
        paths.append(hypothesis.mask_relative_path)
    for confirmed in project.confirmed_objects:
        paths.append(confirmed.mask_relative_path)
    for extraction in project.extraction_results:
        paths.append(extraction.relative_asset_path)
    return paths
