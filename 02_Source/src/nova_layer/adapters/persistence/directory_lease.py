from __future__ import annotations

import json
import os
import stat
import sys
from _thread import LockType
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from threading import Lock
from time import time_ns
from uuid import uuid4

from nova_layer.adapters.persistence.atomic_rename import rename_no_replace
from nova_layer.adapters.persistence.durability import (
    directory_descriptor_durability_barrier,
)

try:  # pragma: no cover - exercised on POSIX release targets
    import fcntl
except ImportError:  # pragma: no cover - conservative fallback for non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

ACTIVE_DIRECTORY_LOCK_NAME = ".nova-active.lock"
DETACHED_DIRECTORY_LOCK_SUFFIX = ".detach-tombstone"
DETACHED_MARKER_CLEANUP_SUFFIX = ".detach-cleanup-tombstone"
REMOVAL_TOMBSTONE_SUFFIX = ".remove-tombstone"
REMOVAL_CONFLICT_MARKER_NAME = ".nova-removal-conflict"
DEFAULT_ORPHAN_GRACE_SECONDS = 24 * 60 * 60
_DETACH_TOMBSTONE_ATTEMPTS = 16
_REMOVAL_TOMBSTONE_ATTEMPTS = 16
_UNKNOWN_ENTRY_IDENTITY = object()
_HANDLE_RELATIVE_REMOVAL_SUPPORTED = bool(
    hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.rmdir in os.supports_dir_fd
)


class _RemovalConflict(RuntimeError):
    """A shared name captured an inode that cleanup did not own."""


class DirectoryRetirementState(StrEnum):
    """Observed lifecycle state of a recognizable removal retirement."""

    RETRYABLE = "retryable"
    EMPTY = "empty"
    PRESERVED_CONFLICT = "preserved_conflict"
    PRESERVED_NONEMPTY = "preserved_nonempty"
    PRESERVED_AUTHORITY = "preserved_authority"
    UNSAFE = "unsafe"


class DirectoryRetirementAction(StrEnum):
    """Operator action appropriate for a retirement inspection."""

    AUTOMATIC_RETRY = "automatic_retry"
    REVIEW_AND_RECOVER = "review_and_recover"
    PRESERVE = "preserve"
    MANUAL_INSPECTION = "manual_inspection"


@dataclass(frozen=True, slots=True)
class DirectoryRetirementInspection:
    """Read-only explanation of why a retired directory is kept or retryable."""

    path: Path
    state: DirectoryRetirementState
    action: DirectoryRetirementAction
    payload_entry_count: int
    retired_marker_count: int
    message: str

    @property
    def automatic_cleanup_allowed(self) -> bool:
        return self.action == DirectoryRetirementAction.AUTOMATIC_RETRY


@dataclass(frozen=True, slots=True)
class DetachedMarkerCleanupReport:
    """Result of a conservative, immediate-child detached-marker collection."""

    directory: Path
    removed: int = 0
    active: int = 0
    young: int = 0
    invalid: int = 0
    failed: int = 0

    @property
    def preserved(self) -> int:
        return self.active + self.young + self.invalid + self.failed


def _close_descriptor(descriptor: int) -> None:
    """Descriptor cleanup is best-effort and must not mask a committed result."""
    try:
        os.close(descriptor)
    except OSError:
        pass


def _unlock_and_close_descriptor(descriptor: int) -> None:
    """Drop an advisory lock and close its fd even if cancellation interrupts unlock."""
    try:
        if fcntl is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        _close_descriptor(descriptor)


def _close_descriptors_after_operation(*descriptors: int | None) -> None:
    """Try every owned close without replacing an exception already in flight."""
    active_error = sys.exception()
    close_error: BaseException | None = None
    for descriptor in descriptors:
        if descriptor is None:
            continue
        try:
            _close_descriptor(descriptor)
        except BaseException as exc:
            if close_error is None:
                close_error = exc
    if active_error is None and close_error is not None:
        raise close_error


@dataclass(slots=True)
class ActiveDirectoryLease:
    """Open-file lease proving that a temporary directory is still active.

    PID/token metadata is diagnostic only. Cleanup authority comes exclusively
    from acquiring the advisory lock on the marker's existing inode.
    """

    directory: Path
    _descriptor: int | None
    _directory_identity: tuple[int, int]
    _marker_identity: tuple[int, int]
    # Whether the exact marker inode is still at ACTIVE_DIRECTORY_LOCK_NAME.
    # A safely detached marker may remain linked under an inert tombstone name.
    _canonical_marker_linked: bool = True
    # True only when the canonical name was observed absent after exact detach.
    # This keeps a failed foreign-marker race from becoming a true retry result.
    _marker_detach_confirmed: bool = False
    _empty_removal_only: bool = False
    _release_guard: LockType = field(
        default_factory=Lock,
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def create(
        cls,
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        directory_stat = directory.lstat()
        directory_identity = (directory_stat.st_dev, directory_stat.st_ino)
        try:
            if purpose is None:
                return cls.attach_existing(directory)
            return cls.attach_existing(directory, purpose=purpose)
        except BaseException:
            if _path_matches_identity(directory, directory_identity, expect_directory=True):
                try:
                    directory.rmdir()
                except OSError:
                    pass
            raise

    @classmethod
    def attach_existing(
        cls,
        directory: Path,
        *,
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        """Attach an exclusive cleanup marker to an existing plain directory.

        Unlike :meth:`create`, failure never removes the supplied directory. The
        directory and newly created marker are opened relative to pinned file
        descriptors so cleanup cannot unlink a marker in a replacement tree.
        """
        if fcntl is None or not _supports_handle_relative_removal():
            raise OSError("safe directory lease attachment is unavailable")
        directory = Path(directory)
        directory_descriptor: int | None = None
        descriptor: int | None = None
        marker_identity: tuple[int, int] | None = None
        marker_locked = False
        attached_lease: ActiveDirectoryLease | None = None
        attachment_error: BaseException | None = None
        try:
            directory_before = directory.lstat()
            if not stat.S_ISDIR(directory_before.st_mode):
                raise OSError(f"lease target is not a real directory: {directory}")
            directory_identity = (directory_before.st_dev, directory_before.st_ino)
            directory_descriptor = os.open(directory, _directory_open_flags())
            directory_open = os.fstat(directory_descriptor)
            if (directory_open.st_dev, directory_open.st_ino) != directory_identity:
                raise OSError(f"lease target changed while opening: {directory}")

            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                flags,
                0o600,
                dir_fd=directory_descriptor,
            )
            identity = os.fstat(descriptor)
            marker_identity = (identity.st_dev, identity.st_ino)
            attached_lease = cls(
                directory=directory,
                _descriptor=descriptor,
                _directory_identity=directory_identity,
                _marker_identity=marker_identity,
            )
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker_locked = True
            payload: dict[str, object] = {
                "schema_version": 1,
                "pid": os.getpid(),
                "created_at_ns": time_ns(),
                "token": uuid4().hex,
            }
            if purpose is not None:
                payload["purpose"] = purpose
            encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
            remaining = memoryview(encoded)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError("could not complete directory lease marker write")
                remaining = remaining[written:]
            os.fsync(descriptor)
            marker_linked = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(marker_linked.st_mode)
                or (
                    marker_linked.st_dev,
                    marker_linked.st_ino,
                )
                != marker_identity
            ):
                raise OSError(f"lease marker changed while attaching: {directory}")
            # Queue the marker link before callers rename this directory. A
            # later strict parent barrier can then make both namespaces durable.
            os.fsync(directory_descriptor)
            directory_after = directory.lstat()
            if (directory_after.st_dev, directory_after.st_ino) != directory_identity:
                raise OSError(f"lease target changed while attaching marker: {directory}")
            return attached_lease
        except BaseException as exc:
            attachment_error = exc
            if attached_lease is not None and marker_locked and directory_descriptor is not None:
                descriptor = None
                _settle_failed_attachment(
                    attached_lease,
                    directory_descriptor=directory_descriptor,
                    expected_identity=directory_identity,
                )
            elif descriptor is not None:
                closing_descriptor = descriptor
                descriptor = None
                if attached_lease is not None:
                    # The raw local owns pre-lock cleanup. Prevent a later
                    # owned-dirfd cancellation from re-closing a reused number.
                    attached_lease._descriptor = None
                try:
                    if marker_locked:
                        _unlock_and_close_descriptor(closing_descriptor)
                    else:
                        _close_descriptor(closing_descriptor)
                except BaseException:
                    # Preserve the authoritative attachment failure.
                    pass
            raise
        finally:
            if directory_descriptor is not None:
                try:
                    _close_descriptor(directory_descriptor)
                except BaseException:
                    # A cancellation during the final owned-dirfd close can
                    # cancel a pending successful return. Do not strand the
                    # already-locked marker lease when no caller received it.
                    if attached_lease is not None:
                        try:
                            attached_lease.release(remove_marker=False)
                        except BaseException:
                            pass
                    if attachment_error is None:
                        raise

    @classmethod
    def attach_existing_at(
        cls,
        directory: Path,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
        purpose: str | None = None,
    ) -> ActiveDirectoryLease:
        """Attach a marker relative to a caller-owned pinned directory fd.

        ``directory`` is diagnostic only. The caller retains ownership of
        ``directory_descriptor``; this lease owns only the opened marker fd.
        """
        if fcntl is None or not _supports_handle_relative_removal():
            raise OSError("safe directory lease attachment is unavailable")

        directory = Path(directory)
        descriptor: int | None = None
        marker_identity: tuple[int, int] | None = None
        marker_locked = False
        attached_lease: ActiveDirectoryLease | None = None
        try:
            directory_open = os.fstat(directory_descriptor)
            if (
                not stat.S_ISDIR(directory_open.st_mode)
                or (directory_open.st_dev, directory_open.st_ino) != expected_identity
            ):
                raise OSError(
                    f"pinned lease target does not match its expected identity: {directory}"
                )

            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                flags,
                0o600,
                dir_fd=directory_descriptor,
            )
            marker_open = os.fstat(descriptor)
            if not stat.S_ISREG(marker_open.st_mode):
                raise OSError(f"lease marker is not a regular file: {directory}")
            marker_identity = (marker_open.st_dev, marker_open.st_ino)
            attached_lease = cls(
                directory=directory,
                _descriptor=descriptor,
                _directory_identity=expected_identity,
                _marker_identity=marker_identity,
            )
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker_locked = True

            payload: dict[str, object] = {
                "schema_version": 1,
                "pid": os.getpid(),
                "created_at_ns": time_ns(),
                "token": uuid4().hex,
            }
            if purpose is not None:
                payload["purpose"] = purpose
            encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
            remaining = memoryview(encoded)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError("could not complete directory lease marker write")
                remaining = remaining[written:]
            os.fsync(descriptor)

            marker_linked = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(marker_linked.st_mode)
                or (
                    marker_linked.st_dev,
                    marker_linked.st_ino,
                )
                != marker_identity
            ):
                raise OSError(f"lease marker changed while attaching: {directory}")
            os.fsync(directory_descriptor)
            directory_after = os.fstat(directory_descriptor)
            if (
                not stat.S_ISDIR(directory_after.st_mode)
                or (directory_after.st_dev, directory_after.st_ino) != expected_identity
            ):
                raise OSError(f"pinned lease target changed while attaching marker: {directory}")
            return attached_lease
        except BaseException:
            if attached_lease is not None and marker_locked:
                descriptor = None
                _settle_failed_attachment(
                    attached_lease,
                    directory_descriptor=directory_descriptor,
                    expected_identity=expected_identity,
                )
            elif descriptor is not None:
                closing_descriptor = descriptor
                descriptor = None
                if attached_lease is not None:
                    attached_lease._descriptor = None
                try:
                    if marker_locked:
                        _unlock_and_close_descriptor(closing_descriptor)
                    else:
                        _close_descriptor(closing_descriptor)
                except BaseException:
                    # Preserve the original failure or cancellation.
                    pass
            raise

    @classmethod
    def try_claim_existing(
        cls,
        directory: Path,
        *,
        required_purposes: frozenset[str] | None = None,
    ) -> ActiveDirectoryLease | None:
        """Claim an inactive leased directory without blocking.

        Returns ``None`` for active, malformed, symlinked, raced, or unsupported
        candidates. Callers must remain fail-closed in all of those cases.
        """
        if fcntl is None:
            return None
        directory = Path(directory)
        marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
        descriptor: int | None = None
        try:
            directory_before = directory.lstat()
            if not stat.S_ISDIR(directory_before.st_mode):
                return None
            marker_before = marker.lstat()
            if not stat.S_ISREG(marker_before.st_mode):
                return None
            flags = os.O_RDWR
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(marker, flags)
            marker_open = os.fstat(descriptor)
            if (marker_open.st_dev, marker_open.st_ino) != (
                marker_before.st_dev,
                marker_before.st_ino,
            ):
                closing_descriptor = descriptor
                descriptor = None
                _close_descriptor(closing_descriptor)
                return None
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                closing_descriptor = descriptor
                descriptor = None
                _close_descriptor(closing_descriptor)
                return None
            if required_purposes is not None and not _active_marker_has_purpose(
                descriptor,
                required_purposes,
            ):
                closing_descriptor = descriptor
                descriptor = None
                _unlock_and_close_descriptor(closing_descriptor)
                return None
            directory_after = directory.lstat()
            if (directory_after.st_dev, directory_after.st_ino) != (
                directory_before.st_dev,
                directory_before.st_ino,
            ):
                closing_descriptor = descriptor
                descriptor = None
                _unlock_and_close_descriptor(closing_descriptor)
                return None
            return cls(
                directory=directory,
                _descriptor=descriptor,
                _directory_identity=(
                    directory_before.st_dev,
                    directory_before.st_ino,
                ),
                _marker_identity=(marker_open.st_dev, marker_open.st_ino),
            )
        except OSError:
            if descriptor is not None:
                _close_descriptor(descriptor)
            return None
        except BaseException:
            if descriptor is not None:
                _close_descriptor(descriptor)
            raise

    @classmethod
    def try_claim_existing_at(
        cls,
        directory: Path,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
        required_purposes: frozenset[str] | None = None,
    ) -> ActiveDirectoryLease | None:
        """Claim a marker relative to a caller-owned pinned directory fd."""
        if fcntl is None or not _supports_handle_relative_removal():
            return None

        directory = Path(directory)
        descriptor: int | None = None
        marker_locked = False
        try:
            directory_open = os.fstat(directory_descriptor)
            if (
                not stat.S_ISDIR(directory_open.st_mode)
                or (directory_open.st_dev, directory_open.st_ino) != expected_identity
            ):
                return None
            marker_before = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if not stat.S_ISREG(marker_before.st_mode):
                return None

            descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=directory_descriptor,
            )
            marker_open = os.fstat(descriptor)
            marker_identity = (marker_open.st_dev, marker_open.st_ino)
            if not stat.S_ISREG(marker_open.st_mode) or marker_identity != (
                marker_before.st_dev,
                marker_before.st_ino,
            ):
                raise OSError(f"lease marker changed while opening: {directory}")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker_locked = True
            if required_purposes is not None and not _active_marker_has_purpose(
                descriptor,
                required_purposes,
            ):
                closing_descriptor = descriptor
                descriptor = None
                _unlock_and_close_descriptor(closing_descriptor)
                return None

            marker_after = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            directory_after = os.fstat(directory_descriptor)
            if (
                not stat.S_ISREG(marker_after.st_mode)
                or (marker_after.st_dev, marker_after.st_ino) != marker_identity
                or not stat.S_ISDIR(directory_after.st_mode)
                or (directory_after.st_dev, directory_after.st_ino) != expected_identity
            ):
                raise OSError(f"lease target or marker changed while claiming: {directory}")
            return cls(
                directory=directory,
                _descriptor=descriptor,
                _directory_identity=expected_identity,
                _marker_identity=marker_identity,
            )
        except OSError:
            if descriptor is not None:
                if marker_locked:
                    _unlock_and_close_descriptor(descriptor)
                else:
                    _close_descriptor(descriptor)
            return None
        except BaseException:
            if descriptor is not None:
                try:
                    if marker_locked:
                        _unlock_and_close_descriptor(descriptor)
                    else:
                        _close_descriptor(descriptor)
                except BaseException:
                    # Preserve the original cancellation after attempting close.
                    pass
            raise

    @property
    def active(self) -> bool:
        return self._descriptor is not None

    def owns_directory(self, directory: Path | None = None) -> bool:
        candidate = self.directory if directory is None else Path(directory)
        return _path_matches_identity(
            candidate,
            self._directory_identity,
            expect_directory=True,
        )

    def remove_directory(self, directory: Path | None = None) -> bool:
        """Remove the leased inode through identity-checked quarantine names.

        Every shared name is first moved with a no-replace rename and the moved
        inode is compared with the expected inode before deletion. A replacement
        installed at the original name is therefore preserved instead of being
        passed to ``unlink`` or ``rmdir``. Physical deletion assumes other local
        writers honor the lease once an entry has its private UUID quarantine
        name; portable POSIX has no conditional unlink-by-open-inode primitive.
        A detected shared-name conflict is marked and excluded from later
        automatic collection.
        """
        candidate = self.directory if directory is None else Path(directory)
        if not self.active or not self.owns_directory(candidate):
            self.release(remove_marker=False)
            return False
        if fcntl is None or not _supports_handle_relative_removal():
            self.release(remove_marker=False)
            return False
        try:
            return _remove_directory_by_handle(
                candidate,
                self._directory_identity,
                self._marker_identity if self._canonical_marker_linked else None,
                empty_only=self._empty_removal_only,
            )
        finally:
            self.release(remove_marker=False)

    def marker_is_linked_at(
        self,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        """Prove this lease's marker is linked in an exact open directory."""
        descriptor = self._descriptor
        if (
            descriptor is None
            or not self._canonical_marker_linked
            or expected_identity != self._directory_identity
        ):
            return False
        try:
            directory_open = os.fstat(directory_descriptor)
            marker_open = os.fstat(descriptor)
            marker_linked = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except OSError:
            return False
        return (
            stat.S_ISDIR(directory_open.st_mode)
            and (directory_open.st_dev, directory_open.st_ino) == expected_identity
            and stat.S_ISREG(marker_open.st_mode)
            and (marker_open.st_dev, marker_open.st_ino) == self._marker_identity
            and stat.S_ISREG(marker_linked.st_mode)
            and (marker_linked.st_dev, marker_linked.st_ino) == self._marker_identity
        )

    def detach_marker_at(
        self,
        *,
        directory_descriptor: int,
        expected_identity: tuple[int, int],
    ) -> bool:
        """Detach this lease's canonical marker without deleting a raced entry.

        POSIX has no portable conditional unlink-by-inode operation. Moving the
        canonical name to a unique tombstone with a no-replace rename gives this
        method an atomic point after which it can inspect which inode was moved.
        The tombstone is deliberately retained: immediately unlinking it would
        recreate the same check-then-unlink name race under a different name.
        A later full package replacement naturally retires the inert regular file.
        """
        if not self.active:
            return False
        if not self._canonical_marker_linked:
            return (
                self._marker_detach_confirmed
                and expected_identity == self._directory_identity
                and _descriptor_matches_directory(
                    directory_descriptor,
                    expected_identity,
                )
            )
        if not self.marker_is_linked_at(
            directory_descriptor=directory_descriptor,
            expected_identity=expected_identity,
        ):
            return False

        for _attempt in range(_DETACH_TOMBSTONE_ATTEMPTS):
            tombstone_name = (
                f"{ACTIVE_DIRECTORY_LOCK_NAME}.{uuid4().hex}{DETACHED_DIRECTORY_LOCK_SUFFIX}"
            )
            rename_error: BaseException | None = None
            try:
                rename_no_replace(
                    ACTIVE_DIRECTORY_LOCK_NAME,
                    tombstone_name,
                    source_dir_fd=directory_descriptor,
                    destination_dir_fd=directory_descriptor,
                )
            except BaseException as exc:
                # A wrapper or filesystem may report an error after the rename
                # became visible. Settle from namespace identity, not return code.
                rename_error = exc

            tombstone_identity = _entry_identity_at(
                directory_descriptor,
                tombstone_name,
            )
            canonical_identity = _entry_identity_at(
                directory_descriptor,
                ACTIVE_DIRECTORY_LOCK_NAME,
            )
            directory_matches = _descriptor_matches_directory(
                directory_descriptor,
                expected_identity,
            )

            if tombstone_identity == self._marker_identity:
                # The locked inode is no longer exclusively represented by the
                # canonical name. Never let release() unlink a foreign marker
                # that may have appeared there concurrently.
                self._canonical_marker_linked = canonical_identity == self._marker_identity
                detached = directory_matches and canonical_identity is None
                self._marker_detach_confirmed = detached
                if rename_error is not None and not isinstance(rename_error, Exception):
                    raise rename_error
                return detached

            if tombstone_identity is not None and canonical_identity is None:
                # A non-cooperating writer replaced the canonical name between
                # proof and rename. Preserve that inode and restore it only while
                # the canonical slot is still empty; never overwrite a newcomer.
                restore_error: BaseException | None = None
                try:
                    rename_no_replace(
                        tombstone_name,
                        ACTIVE_DIRECTORY_LOCK_NAME,
                        source_dir_fd=directory_descriptor,
                        destination_dir_fd=directory_descriptor,
                    )
                except BaseException as exc:
                    # Restoration is best-effort. Either name preserves the
                    # foreign inode, and a secondary failure must not replace a
                    # cancellation from the original operation.
                    restore_error = exc
                canonical_identity = _entry_identity_at(
                    directory_descriptor,
                    ACTIVE_DIRECTORY_LOCK_NAME,
                )
                self._canonical_marker_linked = canonical_identity == self._marker_identity
                self._marker_detach_confirmed = False
                if rename_error is not None and not isinstance(rename_error, Exception):
                    raise rename_error
                if restore_error is not None and not isinstance(restore_error, OSError):
                    raise restore_error

            self._canonical_marker_linked = canonical_identity == self._marker_identity
            self._marker_detach_confirmed = False
            if rename_error is not None and not isinstance(rename_error, Exception):
                raise rename_error
            if (
                isinstance(rename_error, FileExistsError)
                and tombstone_identity is not None
                and canonical_identity == self._marker_identity
            ):
                # An astronomically unlikely UUID collision made no namespace
                # progress. The colliding foreign entry remains untouched.
                continue
            if rename_error is not None and not isinstance(rename_error, OSError):
                raise rename_error
            return False
        return False

    def detach_marker(self, *, marker_directory: Path | None = None) -> bool:
        """Detach the marker through a pinned directory descriptor.

        ``marker_directory`` may name a directory after publication renamed it.
        Both the opened inode and the caller-visible path must remain this lease's
        directory; marker-name races are settled by :meth:`detach_marker_at`.
        """
        if not self.active:
            return False
        marker_root = Path(marker_directory) if marker_directory is not None else self.directory
        if not self._canonical_marker_linked:
            return self._marker_detach_confirmed and self.owns_directory(marker_root)
        if fcntl is None or not _supports_handle_relative_removal():
            return False
        directory_descriptor: int | None = None
        try:
            directory_before = marker_root.lstat()
            if (
                not stat.S_ISDIR(directory_before.st_mode)
                or (
                    directory_before.st_dev,
                    directory_before.st_ino,
                )
                != self._directory_identity
            ):
                return False
            directory_descriptor = os.open(marker_root, _directory_open_flags())
            directory_open = os.fstat(directory_descriptor)
            if (
                not stat.S_ISDIR(directory_open.st_mode)
                or (directory_open.st_dev, directory_open.st_ino) != self._directory_identity
                or not _path_matches_identity(
                    marker_root,
                    self._directory_identity,
                    expect_directory=True,
                )
            ):
                return False
            detached = self.detach_marker_at(
                directory_descriptor=directory_descriptor,
                expected_identity=self._directory_identity,
            )
            return detached and _path_matches_identity(
                marker_root,
                self._directory_identity,
                expect_directory=True,
            )
        except OSError:
            return False
        finally:
            if directory_descriptor is not None:
                _close_descriptor(directory_descriptor)

    def release(
        self,
        *,
        marker_directory: Path | None = None,
        remove_marker: bool = True,
    ) -> None:
        with self._release_guard:
            descriptor = self._descriptor
            if descriptor is None:
                return
            try:
                if remove_marker:
                    self.detach_marker(marker_directory=marker_directory)
            finally:
                # Clear ownership before the raw fd can be reused. The guard
                # prevents two release callers from closing the same number.
                self._descriptor = None
                _unlock_and_close_descriptor(descriptor)

    def __enter__(self) -> ActiveDirectoryLease:
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


def _settle_failed_attachment(
    lease: ActiveDirectoryLease,
    *,
    directory_descriptor: int,
    expected_identity: tuple[int, int],
) -> None:
    """Quarantine a failed attachment marker without masking its root error."""
    try:
        try:
            lease.detach_marker_at(
                directory_descriptor=directory_descriptor,
                expected_identity=expected_identity,
            )
        except BaseException:
            # The attach failure remains authoritative. Namespace ambiguity is
            # fail-closed and the still-open marker is released below.
            pass
    finally:
        try:
            lease.release(remove_marker=False)
        except BaseException:
            # release() attempts close even when unlock is interrupted. Never
            # replace the original attachment exception with cleanup failure.
            pass


def settle_failed_directory_publish(
    lease: ActiveDirectoryLease,
    temporary_directory: Path,
    published_directory: Path,
) -> bool:
    """Release a failed publish lease without deleting an unverified directory.

    The leased inode may still have its temporary name or may already be visible
    at the canonical destination when a rename reports an error.  Only the
    exact leased inode is removed or unmarked.  A final release in ``finally``
    guarantees that cancellation during identity inspection or marker cleanup
    cannot leave this process holding the advisory lock.

    Returns ``True`` when the leased inode is visible at ``published_directory``.
    """
    try:
        if lease.owns_directory(temporary_directory):
            lease.remove_directory(temporary_directory)
            return False
        if lease.owns_directory(published_directory):
            lease.release(marker_directory=published_directory)
            return True
        lease.release(remove_marker=False)
        return False
    finally:
        lease.release(remove_marker=False)


def remove_inactive_leased_directory(
    directory: Path,
    *,
    minimum_age_seconds: float = DEFAULT_ORPHAN_GRACE_SECONDS,
    required_purposes: frozenset[str] | None = None,
    expected_identity: tuple[int, int] | None = None,
) -> bool:
    """Remove a demonstrably inactive leased directory, otherwise preserve it."""
    if minimum_age_seconds < 0 or not _supports_handle_relative_removal():
        return False
    directory = Path(directory)
    if expected_identity is not None and not _path_matches_identity(
        directory,
        expected_identity,
        expect_directory=True,
    ):
        return False
    if not _tree_is_old_and_plain(directory, minimum_age_seconds):
        return False
    claim = ActiveDirectoryLease.try_claim_existing(
        directory,
        required_purposes=required_purposes,
    )
    reseeded_marker = False
    if claim is None:
        if not _is_removal_tombstone_name(directory.name):
            return False
        claim = _attach_empty_removal_tombstone(directory)
        if claim is None:
            return False
        reseeded_marker = True
    if expected_identity is not None and claim._directory_identity != expected_identity:
        if reseeded_marker:
            claim.release(marker_directory=directory)
        else:
            claim.release(remove_marker=False)
        return False
    if not reseeded_marker and not _tree_is_old_and_plain(directory, minimum_age_seconds):
        claim.release(remove_marker=False)
        return False
    # A retirement recovered after a process restart may have been reseeded when
    # empty. Its name preserves the restriction even when the live lease is lost.
    claim._empty_removal_only = _is_removal_tombstone_name(directory.name)
    try:
        return claim.remove_directory(directory)
    except BaseException:
        # Keep the marker linked for a later retry, but never leak a live lock
        # if an unexpected platform or injected removal error escapes.
        claim.release(remove_marker=False)
        raise


def _path_matches_identity(
    path: Path,
    identity: tuple[int, int],
    *,
    expect_directory: bool,
) -> bool:
    try:
        current = path.lstat()
    except OSError:
        return False
    if expect_directory and not stat.S_ISDIR(current.st_mode):
        return False
    return (current.st_dev, current.st_ino) == identity


def _supports_handle_relative_removal() -> bool:
    return _HANDLE_RELATIVE_REMOVAL_SUPPORTED


def _descriptor_matches_directory(
    directory_descriptor: int,
    expected_identity: tuple[int, int],
) -> bool:
    try:
        opened = os.fstat(directory_descriptor)
    except OSError:
        return False
    return (
        stat.S_ISDIR(opened.st_mode)
        and (
            opened.st_dev,
            opened.st_ino,
        )
        == expected_identity
    )


def _entry_identity_at(
    directory_descriptor: int,
    name: str,
) -> tuple[int, int] | object | None:
    try:
        current = os.stat(
            name,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return None
    except OSError:
        return _UNKNOWN_ENTRY_IDENTITY
    return current.st_dev, current.st_ino


def _removal_tombstone_base_name(name: str) -> str:
    suffix = REMOVAL_TOMBSTONE_SUFFIX.removeprefix(".")
    prefix, separator, trailer = name.rpartition(".")
    if not separator or trailer != suffix:
        return name
    base, token_separator, token = prefix.rpartition(".")
    if (
        not token_separator
        or len(token) != 32
        or any(character not in "0123456789abcdef" for character in token)
    ):
        return name
    return base


def _is_removal_tombstone_name(name: str) -> bool:
    return _removal_tombstone_base_name(name) != name


def _has_uuid_suffix(name: str, *, prefix: str, suffix: str) -> bool:
    if not name.startswith(prefix) or not name.endswith(suffix):
        return False
    token = name[len(prefix) : len(name) - len(suffix)]
    return len(token) == 32 and all(character in "0123456789abcdef" for character in token)


def _is_retired_marker_name(name: str) -> bool:
    return (
        _has_uuid_suffix(
            name,
            prefix=f"{ACTIVE_DIRECTORY_LOCK_NAME}.",
            suffix=DETACHED_DIRECTORY_LOCK_SUFFIX,
        )
        or _has_uuid_suffix(
            name,
            prefix=f"{ACTIVE_DIRECTORY_LOCK_NAME}.",
            suffix=DETACHED_MARKER_CLEANUP_SUFFIX,
        )
        or _has_uuid_suffix(
            name,
            prefix=".nova-",
            suffix=REMOVAL_TOMBSTONE_SUFFIX,
        )
    )


def _is_detached_marker_candidate_name(name: str) -> bool:
    return _has_uuid_suffix(
        name,
        prefix=f"{ACTIVE_DIRECTORY_LOCK_NAME}.",
        suffix=DETACHED_DIRECTORY_LOCK_SUFFIX,
    ) or _has_uuid_suffix(
        name,
        prefix=f"{ACTIVE_DIRECTORY_LOCK_NAME}.",
        suffix=DETACHED_MARKER_CLEANUP_SUFFIX,
    )


def inspect_directory_retirement(
    directory: Path,
    *,
    required_purposes: frozenset[str] | None = None,
) -> DirectoryRetirementInspection | None:
    """Classify one preserved retirement without acquiring or changing its lease.

    A normal application directory returns ``None``. Recognizable retirement
    names and directories carrying a conflict marker return a typed lifecycle
    state. All path and entry inspection is no-follow and read-only.
    """
    directory = Path(directory)
    recognizable = _is_removal_tombstone_name(directory.name)
    descriptor: int | None = None
    try:
        before = directory.lstat()
        if not stat.S_ISDIR(before.st_mode):
            if not recognizable:
                return None
            return DirectoryRetirementInspection(
                path=directory,
                state=DirectoryRetirementState.UNSAFE,
                action=DirectoryRetirementAction.MANUAL_INSPECTION,
                payload_entry_count=0,
                retired_marker_count=0,
                message="Retirement path is a symbolic link or non-directory entry.",
            )
        identity = before.st_dev, before.st_ino
        descriptor = os.open(directory, _directory_open_flags())
        opened = os.fstat(descriptor)
        if (opened.st_dev, opened.st_ino) != identity:
            raise OSError("retirement changed while opening")
        with os.scandir(descriptor) as iterator:
            entries = list(iterator)
        by_name = {entry.name: entry for entry in entries}
        purpose_scoped_marker = (
            required_purposes is not None and ACTIVE_DIRECTORY_LOCK_NAME in by_name
        )
        if (
            not recognizable
            and REMOVAL_CONFLICT_MARKER_NAME not in by_name
            and not purpose_scoped_marker
        ):
            return None
        after = directory.lstat()
        if (after.st_dev, after.st_ino) != identity:
            raise OSError("retirement path changed while inspecting")

        modes: dict[str, int] = {}
        for entry in entries:
            current = entry.stat(follow_symlinks=False)
            modes[entry.name] = current.st_mode
        special_names = {
            ACTIVE_DIRECTORY_LOCK_NAME,
            REMOVAL_CONFLICT_MARKER_NAME,
            *(name for name in by_name if _is_retired_marker_name(name)),
        }
        payload_names = set(by_name).difference(special_names)
        retired_marker_names = {name for name in by_name if _is_retired_marker_name(name)}
        unsafe = any(not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)) for mode in modes.values())
        active_mode = modes.get(ACTIVE_DIRECTORY_LOCK_NAME)
        conflict_mode = modes.get(REMOVAL_CONFLICT_MARKER_NAME)
        retired_markers_are_regular = all(
            stat.S_ISREG(modes[name]) for name in retired_marker_names
        )
        if (
            unsafe
            or (active_mode is not None and not stat.S_ISREG(active_mode))
            or (conflict_mode is not None and not stat.S_ISREG(conflict_mode))
            or not retired_markers_are_regular
        ):
            state = DirectoryRetirementState.UNSAFE
            action = DirectoryRetirementAction.MANUAL_INSPECTION
            message = "Retirement contains a symbolic link, special entry, or invalid marker."
        elif conflict_mode is not None:
            state = DirectoryRetirementState.PRESERVED_CONFLICT
            action = DirectoryRetirementAction.REVIEW_AND_RECOVER
            message = "Cleanup detected foreign data; review and recover payloads manually."
        elif (
            active_mode is not None
            and required_purposes is not None
            and not _active_marker_at_has_purpose(
                descriptor,
                required_purposes,
            )
        ):
            state = DirectoryRetirementState.PRESERVED_AUTHORITY
            action = DirectoryRetirementAction.PRESERVE
            message = "Lease marker does not declare an authorized cleanup purpose."
        elif active_mode is not None:
            state = DirectoryRetirementState.RETRYABLE
            action = DirectoryRetirementAction.AUTOMATIC_RETRY
            message = "Lease marker is present; cleanup may retry after the grace period."
        elif payload_names:
            state = DirectoryRetirementState.PRESERVED_NONEMPTY
            action = DirectoryRetirementAction.REVIEW_AND_RECOVER
            message = "Markerless retirement contains data and is preserved for manual review."
        elif retired_marker_names:
            state = DirectoryRetirementState.PRESERVED_AUTHORITY
            action = DirectoryRetirementAction.PRESERVE
            message = "Cleanup authority was retired; keep this directory until reviewed."
        else:
            state = DirectoryRetirementState.EMPTY
            action = DirectoryRetirementAction.AUTOMATIC_RETRY
            message = "Empty recognizable retirement is eligible for safe lease reseeding."
        return DirectoryRetirementInspection(
            path=directory,
            state=state,
            action=action,
            payload_entry_count=len(payload_names),
            retired_marker_count=len(retired_marker_names),
            message=message,
        )
    except FileNotFoundError:
        return None
    except OSError:
        if not recognizable:
            return None
        return DirectoryRetirementInspection(
            path=directory,
            state=DirectoryRetirementState.UNSAFE,
            action=DirectoryRetirementAction.MANUAL_INSPECTION,
            payload_entry_count=0,
            retired_marker_count=0,
            message="Retirement could not be inspected safely.",
        )
    finally:
        if descriptor is not None:
            _close_descriptor(descriptor)


def inspect_directory_retirements(parent: Path) -> tuple[DirectoryRetirementInspection, ...]:
    """Return typed inspections for recognizable retirements in one directory."""
    parent = Path(parent)
    try:
        candidates = [
            candidate
            for candidate in parent.iterdir()
            if _is_removal_tombstone_name(candidate.name)
        ]
    except OSError:
        return ()
    inspections = (
        inspection
        for candidate in sorted(candidates, key=lambda item: item.name)
        if (inspection := inspect_directory_retirement(candidate)) is not None
    )
    return tuple(inspections)


def _active_marker_has_purpose(
    descriptor: int,
    required_purposes: frozenset[str],
) -> bool:
    """Validate typed cleanup intent without treating metadata as lock authority."""
    if not required_purposes:
        return False
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            return False
        if opened.st_size <= 0 or opened.st_size > 16 * 1024:
            return False
        os.lseek(descriptor, 0, os.SEEK_SET)
        raw = os.read(descriptor, opened.st_size + 1)
        if len(raw) != opened.st_size:
            return False
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, TypeError):
        return False
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
    ):
        return False
    pid = payload.get("pid")
    created_at_ns = payload.get("created_at_ns")
    token = payload.get("token")
    purpose = payload.get("purpose")
    return (
        type(pid) is int
        and pid > 0
        and type(created_at_ns) is int
        and 0 < created_at_ns <= time_ns()
        and isinstance(token, str)
        and len(token) == 32
        and all(character in "0123456789abcdef" for character in token)
        and isinstance(purpose, str)
        and purpose in required_purposes
    )


def _active_marker_at_has_purpose(
    directory_descriptor: int,
    required_purposes: frozenset[str],
) -> bool:
    marker_descriptor: int | None = None
    try:
        marker_descriptor = os.open(
            ACTIVE_DIRECTORY_LOCK_NAME,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=directory_descriptor,
        )
        return _active_marker_has_purpose(marker_descriptor, required_purposes)
    except OSError:
        return False
    finally:
        if marker_descriptor is not None:
            _close_descriptor(marker_descriptor)


def _valid_detached_marker_payload(descriptor: int, cutoff_ns: int) -> bool:
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            return False
        if opened.st_size <= 0 or opened.st_size > 16 * 1024:
            return False
        os.lseek(descriptor, 0, os.SEEK_SET)
        raw = os.read(descriptor, opened.st_size + 1)
        if len(raw) != opened.st_size:
            return False
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, TypeError):
        return False
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
    ):
        return False
    pid = payload.get("pid")
    created_at_ns = payload.get("created_at_ns")
    token = payload.get("token")
    return (
        type(pid) is int
        and pid > 0
        and type(created_at_ns) is int
        and 0 < created_at_ns <= cutoff_ns
        and isinstance(token, str)
        and len(token) == 32
        and all(character in "0123456789abcdef" for character in token)
    )


def _collect_detached_marker_at(
    directory_descriptor: int,
    directory: Path,
    name: str,
    cutoff_ns: int,
) -> str:
    """Return removed/active/young/invalid/failed for one exact marker name."""
    descriptor: int | None = None
    locked = False
    try:
        before = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            return "invalid"
        if before.st_mtime_ns > cutoff_ns:
            return "young"
        flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        descriptor = os.open(name, flags, dir_fd=directory_descriptor)
        opened = os.fstat(descriptor)
        identity = opened.st_dev, opened.st_ino
        if identity != (before.st_dev, before.st_ino):
            return "failed"
        if not _valid_detached_marker_payload(descriptor, cutoff_ns):
            return "invalid"
        assert fcntl is not None
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "active"
        locked = True
        linked = os.stat(name, dir_fd=directory_descriptor, follow_symlinks=False)
        if (linked.st_dev, linked.st_ino) != identity:
            return "failed"

        quarantine_name: str | None = None
        for _attempt in range(_DETACH_TOMBSTONE_ATTEMPTS):
            candidate = (
                f"{ACTIVE_DIRECTORY_LOCK_NAME}.{uuid4().hex}{DETACHED_MARKER_CLEANUP_SUFFIX}"
            )
            rename_error: BaseException | None = None
            try:
                rename_no_replace(
                    name,
                    candidate,
                    source_dir_fd=directory_descriptor,
                    destination_dir_fd=directory_descriptor,
                )
            except BaseException as exc:
                rename_error = exc
            captured = _entry_identity_at(directory_descriptor, candidate)
            canonical = _entry_identity_at(directory_descriptor, name)
            if captured == identity and canonical is None:
                quarantine_name = candidate
                if rename_error is not None and not isinstance(rename_error, Exception):
                    raise rename_error
                break
            if (
                isinstance(rename_error, FileExistsError)
                and captured is not None
                and canonical == identity
            ):
                continue
            if captured is not None and canonical is None:
                try:
                    _restore_quarantined_entry(
                        directory_descriptor,
                        candidate,
                        name,
                        captured,
                    )
                except BaseException:
                    if rename_error is not None and not isinstance(rename_error, Exception):
                        raise rename_error from None
                    raise
            if rename_error is not None and not isinstance(rename_error, Exception):
                raise rename_error
            return "failed"
        if quarantine_name is None:
            return "failed"
        try:
            directory_descriptor_durability_barrier(directory_descriptor, directory)
        except OSError:
            return "failed"
        quarantined = _entry_identity_at(directory_descriptor, quarantine_name)
        if quarantined != identity:
            return "failed"

        unlink_error: BaseException | None = None
        try:
            os.unlink(quarantine_name, dir_fd=directory_descriptor)
        except BaseException as exc:
            unlink_error = exc
        remaining = _entry_identity_at(directory_descriptor, quarantine_name)
        if remaining is None:
            directory_descriptor_durability_barrier(directory_descriptor, directory)
            if unlink_error is not None and not isinstance(unlink_error, Exception):
                raise unlink_error
            return "removed"
        if unlink_error is not None and not isinstance(unlink_error, Exception):
            raise unlink_error
        return "failed"
    except FileNotFoundError:
        return "failed"
    except OSError:
        return "failed"
    finally:
        if descriptor is not None:
            if locked:
                _unlock_and_close_descriptor(descriptor)
            else:
                _close_descriptor(descriptor)


def collect_inactive_detached_markers(
    directory: Path,
    *,
    minimum_age_seconds: float = DEFAULT_ORPHAN_GRACE_SECONDS,
) -> DetachedMarkerCleanupReport:
    """Remove validated, inactive detached lease markers from one pinned directory.

    Payload files, malformed marker lookalikes, links, active locks, and young
    markers are preserved. The function never recurses into child directories.
    """
    directory = Path(directory)
    if minimum_age_seconds < 0 or fcntl is None or not _supports_handle_relative_removal():
        return DetachedMarkerCleanupReport(directory=directory, failed=1)
    descriptor: int | None = None
    counters = {"removed": 0, "active": 0, "young": 0, "invalid": 0, "failed": 0}
    try:
        before = directory.lstat()
        if not stat.S_ISDIR(before.st_mode):
            return DetachedMarkerCleanupReport(directory=directory, failed=1)
        identity = before.st_dev, before.st_ino
        descriptor = os.open(directory, _directory_open_flags())
        opened = os.fstat(descriptor)
        if (opened.st_dev, opened.st_ino) != identity:
            return DetachedMarkerCleanupReport(directory=directory, failed=1)
        with os.scandir(descriptor) as iterator:
            names = sorted(
                entry.name for entry in iterator if _is_detached_marker_candidate_name(entry.name)
            )
        if not _path_matches_identity(directory, identity, expect_directory=True):
            return DetachedMarkerCleanupReport(directory=directory, failed=1)
        cutoff_ns = time_ns() - int(float(minimum_age_seconds) * 1_000_000_000)
        for name in names:
            outcome = _collect_detached_marker_at(
                descriptor,
                directory,
                name,
                cutoff_ns,
            )
            counters[outcome] += 1
        return DetachedMarkerCleanupReport(directory=directory, **counters)
    except OSError:
        return DetachedMarkerCleanupReport(directory=directory, failed=1)
    finally:
        if descriptor is not None:
            _close_descriptor(descriptor)


def _attach_empty_removal_tombstone(
    directory: Path,
) -> ActiveDirectoryLease | None:
    """Reseed an exact empty retirement through one continuously pinned fd."""
    descriptor: int | None = None
    lease: ActiveDirectoryLease | None = None
    operation_error: BaseException | None = None
    ownership_transferred = False
    try:
        before = directory.lstat()
        if not stat.S_ISDIR(before.st_mode):
            return None
        identity = (before.st_dev, before.st_ino)
        descriptor = os.open(directory, _directory_open_flags())
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode) or (opened.st_dev, opened.st_ino) != identity:
            return None
        with os.scandir(descriptor) as entries:
            if next(entries, None) is not None:
                return None
        lease = ActiveDirectoryLease.attach_existing_at(
            directory,
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        lease._empty_removal_only = True
        with os.scandir(descriptor) as entries:
            if {entry.name for entry in entries} != {ACTIVE_DIRECTORY_LOCK_NAME}:
                return None
        if not _path_matches_identity(
            directory,
            identity,
            expect_directory=True,
        ):
            return None
        ownership_transferred = True
        return lease
    except OSError:
        return None
    except BaseException as exc:
        operation_error = exc
        raise
    finally:
        close_error: BaseException | None = None
        if descriptor is not None:
            try:
                _close_descriptor(descriptor)
            except BaseException as exc:
                close_error = exc
        cleanup_error: BaseException | None = None
        if lease is not None and (not ownership_transferred or close_error is not None):
            try:
                lease.release(remove_marker=False)
            except BaseException as exc:
                cleanup_error = exc
        if operation_error is None:
            if close_error is not None:
                raise close_error
            if cleanup_error is not None:
                raise cleanup_error


def _directory_open_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _remove_directory_by_handle(
    directory: Path,
    expected_identity: tuple[int, int],
    marker_identity: tuple[int, int] | None,
    *,
    empty_only: bool = False,
) -> bool:
    """Quarantine, empty, and remove the expected leased directory inode."""
    parent_descriptor: int | None = None
    directory_descriptor: int | None = None
    retired_name: str | None = None
    try:
        parent_descriptor = os.open(directory.parent, _directory_open_flags())
        root_before = os.stat(
            directory.name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(root_before.st_mode)
            or (
                root_before.st_dev,
                root_before.st_ino,
            )
            != expected_identity
        ):
            return False
        directory_descriptor = os.open(
            directory.name,
            _directory_open_flags(),
            dir_fd=parent_descriptor,
        )
        root_open = os.fstat(directory_descriptor)
        if (root_open.st_dev, root_open.st_ino) != expected_identity:
            return False
        if (
            _entry_identity_at(
                directory_descriptor,
                REMOVAL_CONFLICT_MARKER_NAME,
            )
            is not None
        ):
            return False
        root_after = os.stat(
            directory.name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(root_after.st_mode)
            or (root_after.st_dev, root_after.st_ino) != expected_identity
        ):
            return False

        retired_name = _quarantine_entry_at(
            parent_descriptor,
            directory.name,
            expected_identity,
            recognizable_root=True,
        )
        if retired_name is None:
            return False

        try:
            directory_descriptor_durability_barrier(
                parent_descriptor,
                directory.parent,
            )
        except BaseException as exc:
            _restore_retired_root_for_retry_preserving_error(
                parent_descriptor,
                directory_descriptor,
                retired_name,
                directory.name,
                expected_identity,
                diagnostic_path=directory,
                marker_identity=marker_identity,
            )
            if isinstance(exc, Exception):
                return False
            raise

        try:
            removed_contents = _remove_open_directory_contents(
                directory_descriptor,
                empty_only=empty_only,
                deferred_leaf=(
                    (ACTIVE_DIRECTORY_LOCK_NAME, marker_identity)
                    if marker_identity is not None
                    else None
                ),
            )
        except _RemovalConflict:
            conflict_recorded = _preserve_removal_conflict(
                directory_descriptor,
                expected_identity,
                marker_identity,
            )
            if conflict_recorded:
                _restore_retired_root_for_retry(
                    parent_descriptor,
                    directory_descriptor,
                    retired_name,
                    directory.name,
                    expected_identity,
                    diagnostic_path=directory,
                    marker_identity=marker_identity,
                )
            return False
        except BaseException:
            _restore_retired_root_for_retry_preserving_error(
                parent_descriptor,
                directory_descriptor,
                retired_name,
                directory.name,
                expected_identity,
                diagnostic_path=directory,
                marker_identity=marker_identity,
            )
            raise
        if not removed_contents:
            marker_now = _entry_identity_at(
                directory_descriptor,
                ACTIVE_DIRECTORY_LOCK_NAME,
            )
            if marker_identity is not None and marker_now == marker_identity:
                conflict_recorded = _preserve_removal_conflict(
                    directory_descriptor,
                    expected_identity,
                    marker_identity,
                )
                if not conflict_recorded:
                    return False
            _restore_retired_root_for_retry(
                parent_descriptor,
                directory_descriptor,
                retired_name,
                directory.name,
                expected_identity,
                diagnostic_path=directory,
                marker_identity=marker_identity,
            )
            return False

        retired_after = os.stat(
            retired_name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISDIR(retired_after.st_mode)
            or (retired_after.st_dev, retired_after.st_ino) != expected_identity
        ):
            return False
        os.rmdir(retired_name, dir_fd=parent_descriptor)
        retired_name = None
        return _entry_identity_at(parent_descriptor, directory.name) is None
    except OSError:
        if (
            retired_name is not None
            and parent_descriptor is not None
            and directory_descriptor is not None
        ):
            _restore_retired_root_for_retry_preserving_error(
                parent_descriptor,
                directory_descriptor,
                retired_name,
                directory.name,
                expected_identity,
                diagnostic_path=directory,
                marker_identity=marker_identity,
            )
        return False
    finally:
        _close_descriptors_after_operation(
            directory_descriptor,
            parent_descriptor,
        )


def _remove_open_directory_contents(
    directory_descriptor: int,
    *,
    deferred_leaf: tuple[str, tuple[int, int]] | None = None,
    empty_only: bool = False,
) -> bool:
    """Recursively remove entries only after identity-checked quarantine."""
    try:
        with os.scandir(directory_descriptor) as iterator:
            entries = list(iterator)
        if deferred_leaf is not None:
            deferred_name, deferred_identity = deferred_leaf
            deferred_entries = [entry for entry in entries if entry.name == deferred_name]
            if len(deferred_entries) != 1:
                raise _RemovalConflict
            deferred_before = deferred_entries[0].stat(follow_symlinks=False)
            if (
                not stat.S_ISREG(deferred_before.st_mode)
                or (
                    deferred_before.st_dev,
                    deferred_before.st_ino,
                )
                != deferred_identity
            ):
                raise _RemovalConflict
            entries = [entry for entry in entries if entry.name != deferred_name]
        if empty_only and entries:
            # Reseeding an empty retirement never grants ownership of newcomers.
            raise _RemovalConflict
        for entry in entries:
            entry_before = entry.stat(follow_symlinks=False)
            identity = (entry_before.st_dev, entry_before.st_ino)
            entry_after = os.stat(
                entry.name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if (entry_after.st_dev, entry_after.st_ino) != identity:
                raise _RemovalConflict
            if stat.S_ISDIR(entry_before.st_mode):
                child_descriptor = os.open(
                    entry.name,
                    _directory_open_flags(),
                    dir_fd=directory_descriptor,
                )
                try:
                    child_open = os.fstat(child_descriptor)
                    if (child_open.st_dev, child_open.st_ino) != identity:
                        raise _RemovalConflict
                    quarantine_name = _quarantine_entry_at(
                        directory_descriptor,
                        entry.name,
                        identity,
                        raise_on_foreign_conflict=True,
                    )
                    if quarantine_name is None:
                        return False
                    try:
                        child_removed = _remove_open_directory_contents(child_descriptor)
                    except BaseException:
                        _restore_quarantined_entry_preserving_error(
                            directory_descriptor,
                            quarantine_name,
                            entry.name,
                            identity,
                        )
                        raise
                    if not child_removed:
                        _restore_quarantined_entry(
                            directory_descriptor,
                            quarantine_name,
                            entry.name,
                            identity,
                        )
                        return False
                finally:
                    _close_descriptors_after_operation(child_descriptor)
                child_after = os.stat(
                    quarantine_name,
                    dir_fd=directory_descriptor,
                    follow_symlinks=False,
                )
                if (
                    not stat.S_ISDIR(child_after.st_mode)
                    or (
                        child_after.st_dev,
                        child_after.st_ino,
                    )
                    != identity
                ):
                    raise _RemovalConflict
                try:
                    os.rmdir(quarantine_name, dir_fd=directory_descriptor)
                except BaseException:
                    _restore_quarantined_entry_preserving_error(
                        directory_descriptor,
                        quarantine_name,
                        entry.name,
                        identity,
                    )
                    raise
                continue

            if not stat.S_ISREG(entry_before.st_mode):
                return False
            leaf_descriptor = os.open(
                entry.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                dir_fd=directory_descriptor,
            )
            try:
                leaf_open = os.fstat(leaf_descriptor)
                if (
                    not stat.S_ISREG(leaf_open.st_mode)
                    or (leaf_open.st_dev, leaf_open.st_ino) != identity
                ):
                    raise _RemovalConflict
                quarantine_name = _quarantine_entry_at(
                    directory_descriptor,
                    entry.name,
                    identity,
                    raise_on_foreign_conflict=True,
                )
                if quarantine_name is None:
                    return False
                quarantine_after = os.stat(
                    quarantine_name,
                    dir_fd=directory_descriptor,
                    follow_symlinks=False,
                )
                if (quarantine_after.st_dev, quarantine_after.st_ino) != identity:
                    raise _RemovalConflict
                try:
                    os.unlink(quarantine_name, dir_fd=directory_descriptor)
                except BaseException:
                    _restore_quarantined_entry_preserving_error(
                        directory_descriptor,
                        quarantine_name,
                        entry.name,
                        identity,
                    )
                    raise
            finally:
                _close_descriptors_after_operation(leaf_descriptor)
        if deferred_leaf is not None:
            deferred_name, deferred_identity = deferred_leaf
            with os.scandir(directory_descriptor) as iterator:
                remaining_names = {entry.name for entry in iterator}
            if remaining_names != {deferred_name}:
                raise _RemovalConflict
            deferred_after = os.stat(
                deferred_name,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            if (
                not stat.S_ISREG(deferred_after.st_mode)
                or (
                    deferred_after.st_dev,
                    deferred_after.st_ino,
                )
                != deferred_identity
            ):
                raise _RemovalConflict
            quarantine_name = _quarantine_entry_at(
                directory_descriptor,
                deferred_name,
                deferred_identity,
                raise_on_foreign_conflict=True,
            )
            if quarantine_name is None:
                return False
            try:
                os.unlink(quarantine_name, dir_fd=directory_descriptor)
            except BaseException:
                _restore_quarantined_entry_preserving_error(
                    directory_descriptor,
                    quarantine_name,
                    deferred_name,
                    deferred_identity,
                )
                raise
    except OSError:
        return False
    return True


def _quarantine_entry_at(
    directory_descriptor: int,
    canonical_name: str,
    expected_identity: tuple[int, int],
    *,
    recognizable_root: bool = False,
    raise_on_foreign_conflict: bool = False,
) -> str | None:
    """Atomically capture a shared name and prove which inode was moved."""
    for _attempt in range(_REMOVAL_TOMBSTONE_ATTEMPTS):
        if recognizable_root:
            base_name = _removal_tombstone_base_name(canonical_name)
            quarantine_name = f"{base_name}.{uuid4().hex}{REMOVAL_TOMBSTONE_SUFFIX}"
        else:
            quarantine_name = f".nova-{uuid4().hex}{REMOVAL_TOMBSTONE_SUFFIX}"
        rename_error: BaseException | None = None
        try:
            rename_no_replace(
                canonical_name,
                quarantine_name,
                source_dir_fd=directory_descriptor,
                destination_dir_fd=directory_descriptor,
            )
        except BaseException as exc:
            # Settle wrappers/filesystems that report failure after visibility.
            rename_error = exc

        quarantine_identity = _entry_identity_at(
            directory_descriptor,
            quarantine_name,
        )
        canonical_identity = _entry_identity_at(
            directory_descriptor,
            canonical_name,
        )

        if quarantine_identity == expected_identity:
            if rename_error is not None and not isinstance(rename_error, Exception):
                try:
                    _restore_quarantined_entry(
                        directory_descriptor,
                        quarantine_name,
                        canonical_name,
                        expected_identity,
                    )
                except BaseException:
                    pass
                raise rename_error
            if canonical_identity is None:
                return quarantine_name
            # A newcomer occupied the shared name after the exact capture.
            # Preserve both entries and make the owning root non-collectable.
            if raise_on_foreign_conflict:
                raise _RemovalConflict
            return None

        if quarantine_identity is not None and canonical_identity is None:
            try:
                _restore_quarantined_entry(
                    directory_descriptor,
                    quarantine_name,
                    canonical_name,
                    quarantine_identity,
                )
            except BaseException:
                if rename_error is not None and not isinstance(rename_error, Exception):
                    raise rename_error from None
                raise
            if raise_on_foreign_conflict:
                raise _RemovalConflict

        if rename_error is not None and not isinstance(rename_error, Exception):
            raise rename_error
        if (
            isinstance(rename_error, FileExistsError)
            and quarantine_identity is not None
            and canonical_identity == expected_identity
        ):
            continue
        if rename_error is not None and not isinstance(rename_error, OSError):
            raise rename_error
        if (
            raise_on_foreign_conflict
            and quarantine_identity is not None
            and canonical_identity != expected_identity
        ):
            raise _RemovalConflict
        return None
    return None


def _restore_quarantined_entry(
    directory_descriptor: int,
    quarantine_name: str,
    canonical_name: str,
    expected_identity: tuple[int, int] | object,
) -> bool:
    """Best-effort no-replace restoration that never overwrites a newcomer."""
    restore_error: BaseException | None = None
    try:
        rename_no_replace(
            quarantine_name,
            canonical_name,
            source_dir_fd=directory_descriptor,
            destination_dir_fd=directory_descriptor,
        )
    except BaseException as exc:
        restore_error = exc

    quarantine_identity = _entry_identity_at(
        directory_descriptor,
        quarantine_name,
    )
    canonical_identity = _entry_identity_at(
        directory_descriptor,
        canonical_name,
    )
    restored = canonical_identity == expected_identity and quarantine_identity is None
    if restore_error is not None and not isinstance(restore_error, OSError):
        raise restore_error
    return restored


def _restore_quarantined_entry_preserving_error(
    directory_descriptor: int,
    quarantine_name: str,
    canonical_name: str,
    expected_identity: tuple[int, int],
) -> None:
    """Attempt restoration while retaining the caller's active exception."""
    try:
        _restore_quarantined_entry(
            directory_descriptor,
            quarantine_name,
            canonical_name,
            expected_identity,
        )
    except BaseException:
        pass


def _mark_removal_conflict(
    directory_descriptor: int,
    expected_identity: tuple[int, int],
) -> bool:
    """Persist a fail-closed marker after a foreign inode enters cleanup."""
    if not _descriptor_matches_directory(directory_descriptor, expected_identity):
        return False
    descriptor: int | None = None
    try:
        try:
            existing = os.stat(
                REMOVAL_CONFLICT_MARKER_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            existing = None
        if existing is not None:
            if not stat.S_ISREG(existing.st_mode):
                return False
            directory_descriptor_durability_barrier(
                directory_descriptor,
                Path(REMOVAL_CONFLICT_MARKER_NAME),
            )
            return True

        descriptor = os.open(
            REMOVAL_CONFLICT_MARKER_NAME,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
            dir_fd=directory_descriptor,
        )
        marker_open = os.fstat(descriptor)
        marker_identity = (marker_open.st_dev, marker_open.st_ino)
        payload = (
            json.dumps(
                {
                    "schema_version": 1,
                    "detected_at_ns": time_ns(),
                    "reason": "foreign_inode_captured_during_removal",
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        remaining = memoryview(payload)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("could not complete removal conflict marker write")
            remaining = remaining[written:]
        os.fsync(descriptor)
        linked = os.stat(
            REMOVAL_CONFLICT_MARKER_NAME,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
        if not stat.S_ISREG(linked.st_mode) or (linked.st_dev, linked.st_ino) != marker_identity:
            return False
        directory_descriptor_durability_barrier(
            directory_descriptor,
            Path(REMOVAL_CONFLICT_MARKER_NAME),
        )
        return True
    except OSError:
        return False
    finally:
        if descriptor is not None:
            _close_descriptor(descriptor)


def _detach_conflicted_marker_durably(
    directory_descriptor: int,
    marker_identity: tuple[int, int] | None,
) -> None:
    """Make a conflict unclaimable without deleting any entry.

    Unlike ordinary quarantine, a visible detach is never rolled back on
    cancellation. Its directory barrier must complete before the lock is dropped.
    """
    if marker_identity is None:
        raise RuntimeError("cannot durably retire an unknown cleanup marker")
    for _attempt in range(_REMOVAL_TOMBSTONE_ATTEMPTS):
        retired_marker = f".nova-{uuid4().hex}{REMOVAL_TOMBSTONE_SUFFIX}"
        rename_error: BaseException | None = None
        try:
            rename_no_replace(
                ACTIVE_DIRECTORY_LOCK_NAME,
                retired_marker,
                source_dir_fd=directory_descriptor,
                destination_dir_fd=directory_descriptor,
            )
        except BaseException as exc:
            rename_error = exc
        canonical = _entry_identity_at(directory_descriptor, ACTIVE_DIRECTORY_LOCK_NAME)
        captured = _entry_identity_at(directory_descriptor, retired_marker)
        if canonical is None and captured is not None and captured is not _UNKNOWN_ENTRY_IDENTITY:
            # Even a raced foreign marker remains intact under this inert name.
            directory_descriptor_durability_barrier(
                directory_descriptor,
                Path(ACTIVE_DIRECTORY_LOCK_NAME),
            )
            if _entry_identity_at(directory_descriptor, ACTIVE_DIRECTORY_LOCK_NAME) is not None:
                raise RuntimeError("cleanup marker reappeared during conflict retirement")
            if rename_error is not None and not isinstance(rename_error, Exception):
                raise rename_error
            return
        if isinstance(rename_error, FileExistsError) and canonical == marker_identity:
            continue
        if rename_error is not None:
            raise rename_error
        raise RuntimeError("could not confirm conflict marker retirement")
    raise RuntimeError("conflict marker retirement exhausted name retries")


def _preserve_removal_conflict(
    directory_descriptor: int,
    expected_identity: tuple[int, int],
    marker_identity: tuple[int, int] | None,
) -> bool:
    """Return true only for a durable conflict marker; otherwise retire authority."""
    try:
        if _mark_removal_conflict(directory_descriptor, expected_identity):
            return True
    except BaseException:
        try:
            _detach_conflicted_marker_durably(directory_descriptor, marker_identity)
        except BaseException:
            pass
        raise
    try:
        _detach_conflicted_marker_durably(directory_descriptor, marker_identity)
    except OSError as exc:
        # Do not enter the ordinary OSError path that restores cleanup authority.
        raise RuntimeError("could not durably preserve cleanup conflict") from exc
    return False


def _restore_retired_root_for_retry(
    parent_descriptor: int,
    directory_descriptor: int,
    retired_name: str,
    canonical_name: str,
    expected_identity: tuple[int, int],
    *,
    diagnostic_path: Path,
    marker_identity: tuple[int, int] | None,
) -> bool:
    """Restore a failed retirement with a claimable marker still attached."""
    marker_now = _entry_identity_at(
        directory_descriptor,
        ACTIVE_DIRECTORY_LOCK_NAME,
    )
    retry_lease: ActiveDirectoryLease | None = None
    if marker_identity is not None and marker_now == marker_identity:
        pass
    elif marker_now is None:
        with os.scandir(directory_descriptor) as entries:
            if next(entries, None) is not None:
                _mark_removal_conflict(
                    directory_descriptor,
                    expected_identity,
                )
                return False
        try:
            retry_lease = ActiveDirectoryLease.attach_existing_at(
                diagnostic_path,
                directory_descriptor=directory_descriptor,
                expected_identity=expected_identity,
            )
        except OSError:
            return False
    else:
        return False

    try:
        if retry_lease is not None:
            with os.scandir(directory_descriptor) as entries:
                if {entry.name for entry in entries} != {ACTIVE_DIRECTORY_LOCK_NAME}:
                    _preserve_removal_conflict(
                        directory_descriptor,
                        expected_identity,
                        retry_lease._marker_identity,
                    )
                    return False
        return _restore_quarantined_entry(
            parent_descriptor,
            retired_name,
            canonical_name,
            expected_identity,
        )
    finally:
        if retry_lease is not None:
            retry_lease.release(remove_marker=False)


def _restore_retired_root_for_retry_preserving_error(
    parent_descriptor: int,
    directory_descriptor: int,
    retired_name: str,
    canonical_name: str,
    expected_identity: tuple[int, int],
    *,
    diagnostic_path: Path,
    marker_identity: tuple[int, int] | None,
) -> None:
    """Best-effort retry restoration that cannot replace an active error."""
    try:
        _restore_retired_root_for_retry(
            parent_descriptor,
            directory_descriptor,
            retired_name,
            canonical_name,
            expected_identity,
            diagnostic_path=diagnostic_path,
            marker_identity=marker_identity,
        )
    except BaseException:
        pass


def _tree_is_old_and_plain(directory: Path, minimum_age_seconds: float) -> bool:
    """Fail closed for symlinks, special files, races, and future timestamps."""
    cutoff_ns = time_ns() - int(float(minimum_age_seconds) * 1_000_000_000)
    pending = [directory]
    try:
        while pending:
            current = pending.pop()
            current_stat = current.lstat()
            if stat.S_ISLNK(current_stat.st_mode):
                return False
            if not stat.S_ISDIR(current_stat.st_mode):
                return False
            if current_stat.st_mtime_ns > cutoff_ns:
                return False
            with os.scandir(current) as entries:
                for entry in entries:
                    entry_stat = entry.stat(follow_symlinks=False)
                    if stat.S_ISLNK(entry_stat.st_mode):
                        return False
                    if entry_stat.st_mtime_ns > cutoff_ns:
                        return False
                    if stat.S_ISDIR(entry_stat.st_mode):
                        pending.append(Path(entry.path))
                    elif not stat.S_ISREG(entry_stat.st_mode):
                        return False
    except OSError:
        return False
    return True
