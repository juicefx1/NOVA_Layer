from __future__ import annotations

import errno
import json
import os
import socket
import stat
from _thread import LockType
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, RLock
from time import time_ns
from uuid import uuid4
from weakref import WeakSet

try:  # pragma: no cover - exercised on POSIX release targets
    import fcntl
except ImportError:  # pragma: no cover - conservative fallback for non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

PROJECT_PACKAGE_LOCK_SCHEMA_VERSION = 1
_MAX_DIAGNOSTIC_METADATA_BYTES = 16 * 1024


class ProjectPackageLeaseError(RuntimeError):
    """Raised when exclusive package access cannot be established safely."""


class ProjectPackageBusyError(ProjectPackageLeaseError):
    """Raised when this or another process already owns package write access."""

    def __init__(
        self,
        message: str,
        *,
        owner_metadata: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.owner_metadata = owner_metadata


@dataclass(frozen=True, slots=True)
class _PackageKey:
    parent_device: int
    parent_inode: int
    package_name: str


# Allocations inside registry operations can trigger GC and a different lease's
# __del__ on the same thread. Its release must be able to re-enter this guard.
_registry_guard = RLock()
_process_owners: dict[_PackageKey, str] = {}


@dataclass(slots=True, eq=False, weakref_slot=True)
class ProjectPackageLease:
    """Process-lifetime exclusive writer lease for one ``.nova`` package.

    The lock is a persistent sibling of the package so atomic package directory
    replacement cannot change the locked inode. Metadata is diagnostic only;
    ownership authority comes exclusively from the open ``flock`` descriptor.
    """

    package_path: Path
    lock_path: Path
    token: str
    _key: _PackageKey
    _descriptor: int | None
    _parent_descriptor: int | None
    _owner_pid: int
    _state_guard: LockType = field(default_factory=Lock, repr=False)
    _borrow_count: int = 0
    _release_requested: bool = False

    @classmethod
    def acquire(cls, package_path: Path) -> ProjectPackageLease:
        """Acquire exclusive access without blocking, or raise fail-closed."""
        if not _locking_supported():
            raise ProjectPackageLeaseError(
                "Safe POSIX project package locking is unavailable on this platform."
            )

        canonical_path = Path(package_path).expanduser()
        lock_path = canonical_path.with_name(f".{canonical_path.name}.write.lock")
        parent_descriptor: int | None = None
        descriptor: int | None = None
        locked = False
        transferred = False
        key: _PackageKey | None = None
        lease: ProjectPackageLease | None = None
        token = ""

        try:
            with _registry_guard:
                try:
                    canonical_path, parent_descriptor, key = _open_package_parent(package_path)
                    lock_name = f".{canonical_path.name}.write.lock"
                    lock_path = canonical_path.with_name(lock_name)
                    token = uuid4().hex
                    if key in _process_owners:
                        raise ProjectPackageBusyError(
                            "Project package is already open for writing in this "
                            f"process: {canonical_path}"
                        )

                    before = _lstat_at(parent_descriptor, lock_name)
                    if before is not None:
                        _validate_lock_file(before, lock_path)

                    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
                    descriptor = os.open(
                        lock_name,
                        flags,
                        0o600,
                        dir_fd=parent_descriptor,
                    )
                    opened = os.fstat(descriptor)
                    _validate_lock_file(opened, lock_path)
                    if before is not None and _identity(before) != _identity(opened):
                        raise ProjectPackageLeaseError(
                            f"Project lock changed while it was being opened: {lock_path}"
                        )
                    _verify_linked_descriptor(
                        parent_descriptor,
                        lock_name,
                        opened,
                        lock_path,
                    )

                    assert fcntl is not None
                    try:
                        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError as exc:
                        if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                            raise
                        metadata = _read_diagnostic_metadata(descriptor)
                        raise ProjectPackageBusyError(
                            f"Project package is already open for writing: {canonical_path}",
                            owner_metadata=metadata,
                        ) from exc
                    locked = True

                    locked_stat = os.fstat(descriptor)
                    _validate_lock_file(locked_stat, lock_path)
                    _verify_linked_descriptor(
                        parent_descriptor,
                        lock_name,
                        locked_stat,
                        lock_path,
                    )
                    _write_diagnostic_metadata(
                        descriptor,
                        {
                            "schema_version": PROJECT_PACKAGE_LOCK_SCHEMA_VERSION,
                            "pid": os.getpid(),
                            "hostname": socket.gethostname(),
                            "acquired_at_ns": time_ns(),
                            "token": token,
                            "package_name": canonical_path.name,
                        },
                    )
                    _verify_linked_descriptor(
                        parent_descriptor,
                        lock_name,
                        os.fstat(descriptor),
                        lock_path,
                    )
                    lease = cls(
                        package_path=canonical_path,
                        lock_path=lock_path,
                        token=token,
                        _key=key,
                        _descriptor=descriptor,
                        _parent_descriptor=parent_descriptor,
                        _owner_pid=os.getpid(),
                    )
                    _live_leases.add(lease)
                    _process_owners[key] = token
                    transferred = True
                    return lease
                finally:
                    if not transferred:
                        if key is not None and _process_owners.get(key) == token:
                            _process_owners.pop(key, None)
                        if lease is not None:
                            lease._descriptor = None
                            lease._parent_descriptor = None
                            lease._release_requested = True
                        try:
                            if descriptor is not None:
                                if locked:
                                    try:
                                        _unlock_descriptor(descriptor)
                                    finally:
                                        _close_descriptor(descriptor)
                                else:
                                    _close_descriptor(descriptor)
                        finally:
                            if parent_descriptor is not None:
                                _close_descriptor(parent_descriptor)
        except ProjectPackageLeaseError:
            raise
        except OSError as exc:
            raise ProjectPackageLeaseError(
                f"Could not acquire project package lock {lock_path}: {exc}"
            ) from exc

    @property
    def active(self) -> bool:
        if self._owner_pid != os.getpid():
            return False
        with self._state_guard:
            return self._descriptor is not None and not self._release_requested

    def matches(self, package_path: Path) -> bool:
        """Return whether this active lease covers the canonical package slot."""
        parent_descriptor: int | None = None
        try:
            _canonical, parent_descriptor, key = _open_package_parent(package_path)
            if self._owner_pid != os.getpid():
                return False
            with self._state_guard:
                return (
                    self._descriptor is not None
                    and not self._release_requested
                    and key == self._key
                )
        except (OSError, ProjectPackageLeaseError, ValueError):
            return False
        finally:
            if parent_descriptor is not None:
                _close_descriptor(parent_descriptor)

    def release(self) -> bool:
        """Request release; return whether no lock descriptor remains owned."""
        if self._owner_pid != os.getpid():
            return self._invalidate_in_child()
        with self._state_guard:
            self._release_requested = True
            if self._borrow_count:
                return False
            return self._release_locked()

    @contextmanager
    def borrow(self, package_path: Path) -> Iterator[ProjectPackageLease]:
        """Pin this lease until one complete package operation has returned."""
        parent_descriptor: int | None = None
        try:
            _canonical, parent_descriptor, key = _open_package_parent(package_path)
        finally:
            if parent_descriptor is not None:
                _close_descriptor(parent_descriptor)
        if self._owner_pid != os.getpid():
            raise ProjectPackageLeaseError(
                "A project package lease inherited across fork cannot be used."
            )
        with self._state_guard:
            if self._descriptor is None or self._release_requested or key != self._key:
                raise ProjectPackageLeaseError(
                    f"Project package lease does not cover {Path(package_path).resolve()}"
                )
            self._borrow_count += 1
        try:
            yield self
        finally:
            with self._state_guard:
                self._borrow_count -= 1
                if self._borrow_count == 0 and self._release_requested:
                    self._release_locked()

    @contextmanager
    def pinned_parent_descriptor(self) -> Iterator[int]:
        """Yield a duplicate of the package parent pinned during acquisition.

        The duplicate is only available while a package operation has borrowed
        the lease.  It therefore cannot outlive the advisory lock, and callers
        can anchor namespace checks and renames to the exact directory inode
        that was used to acquire that lock.
        """
        if self._owner_pid != os.getpid():
            raise ProjectPackageLeaseError(
                "A project package lease inherited across fork cannot be used."
            )

        duplicate: int | None = None
        with self._state_guard:
            parent_descriptor = self._parent_descriptor
            if (
                self._descriptor is None
                or parent_descriptor is None
                or self._borrow_count == 0
            ):
                raise ProjectPackageLeaseError(
                    "The project package parent is not pinned by an active "
                    "operation."
                )
            try:
                duplicate = os.dup(parent_descriptor)
                opened = os.fstat(duplicate)
                if _identity(opened) != (
                    self._key.parent_device,
                    self._key.parent_inode,
                ):
                    raise ProjectPackageLeaseError(
                        "The pinned project package parent changed unexpectedly."
                    )
            except BaseException as exc:
                if duplicate is not None:
                    _close_descriptor(duplicate)
                if isinstance(exc, OSError):
                    raise ProjectPackageLeaseError(
                        "Could not duplicate the pinned project package parent: "
                        f"{exc}"
                    ) from exc
                raise

        assert duplicate is not None
        try:
            yield duplicate
        finally:
            _close_descriptor(duplicate)

    def _release_locked(self) -> bool:
        """Release descriptors while ``_state_guard`` is held."""
        descriptor = self._descriptor
        if descriptor is None:
            return True
        with _registry_guard:
            descriptor = self._descriptor
            if descriptor is None:
                return True
            unlock_error: BaseException | None = None
            try:
                unlocked = _unlock_descriptor(descriptor)
            except BaseException as exc:
                # Closing the descriptor also releases the kernel lock. Preserve
                # the cancellation, but only after local ownership state has
                # been reconciled with the close result.
                unlock_error = exc
                unlocked = False
            closed = _close_descriptor(descriptor)
            if not unlocked and not closed:
                # The outcome is unknown. Retain both local ownership records so
                # this process fails closed and a later release can retry.
                _release_quarantine[self.token] = self
                if unlock_error is not None:
                    raise unlock_error
                return False
            if _process_owners.get(self._key) == self.token:
                _process_owners.pop(self._key, None)
            _release_quarantine.pop(self.token, None)
            self._descriptor = None
            parent_descriptor = self._parent_descriptor
            self._parent_descriptor = None
            if parent_descriptor is not None:
                _close_descriptor(parent_descriptor)
            if unlock_error is not None:
                raise unlock_error
            return True

    def _invalidate_in_child(self) -> bool:
        """Close inherited fds without unlocking the parent's open-file lock."""
        descriptor = self._descriptor
        parent_descriptor = self._parent_descriptor
        self._descriptor = None
        self._parent_descriptor = None
        self._borrow_count = 0
        self._release_requested = True
        self._state_guard = Lock()
        if _process_owners.get(self._key) == self.token:
            _process_owners.pop(self._key, None)
        _release_quarantine.pop(self.token, None)
        closed = True
        if descriptor is not None:
            closed = _close_descriptor(descriptor) and closed
        if parent_descriptor is not None:
            closed = _close_descriptor(parent_descriptor) and closed
        return closed

    def __enter__(self) -> ProjectPackageLease:
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()

    def __del__(self) -> None:
        # Last-resort protection for embedded/headless clients that forget an
        # explicit close. Normal application lifecycles call ``release``.
        try:
            self.release()
        except Exception:  # pragma: no cover - interpreter teardown safety
            pass


@contextmanager
def package_lease_scope(
    package_path: Path,
    lease: ProjectPackageLease | None = None,
) -> Iterator[ProjectPackageLease]:
    """Keep one package lease active for the complete caller operation."""
    if lease is not None:
        with lease.borrow(package_path) as borrowed:
            yield borrowed
        return

    acquired = ProjectPackageLease.acquire(package_path)
    try:
        with acquired.borrow(package_path) as borrowed:
            yield borrowed
    finally:
        acquired.release()


_live_leases: WeakSet[ProjectPackageLease] = WeakSet()
_release_quarantine: dict[str, ProjectPackageLease] = {}


def _before_fork() -> None:
    # Acquisition keeps provisional descriptors under this same guard. Waiting
    # here closes the construction gap before the process image is copied.
    _registry_guard.acquire()


def _after_fork_in_parent() -> None:
    _registry_guard.release()


def _after_fork_in_child() -> None:
    """Detach inherited lease state without issuing LOCK_UN in the child."""
    global _live_leases, _registry_guard, _release_quarantine
    for lease in list(_live_leases):
        lease._invalidate_in_child()
    _process_owners.clear()
    _live_leases = WeakSet()
    _release_quarantine = {}
    _registry_guard = RLock()


if hasattr(os, "register_at_fork"):  # pragma: no branch - true on POSIX targets
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_in_parent,
        after_in_child=_after_fork_in_child,
    )


def _locking_supported() -> bool:
    return bool(
        fcntl is not None
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_CLOEXEC")
        and hasattr(os, "geteuid")
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
    )


def _canonical_package_path(package_path: Path) -> Path:
    candidate = Path(package_path).expanduser()
    if not candidate.name or candidate.name in {".", ".."}:
        raise ProjectPackageLeaseError(f"Invalid project package path: {candidate}")
    try:
        return candidate.resolve(strict=True)
    except FileNotFoundError:
        parent = candidate.parent.resolve(strict=True)
        return parent / candidate.name


def _open_package_parent(package_path: Path) -> tuple[Path, int, _PackageKey]:
    canonical = _canonical_package_path(package_path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    parent_descriptor: int | None = None
    try:
        parent_descriptor = os.open(canonical.parent, flags)
        parent_stat = os.fstat(parent_descriptor)
    except OSError as exc:
        if parent_descriptor is not None:
            _close_descriptor(parent_descriptor)
        raise ProjectPackageLeaseError(
            f"Could not open project package parent {canonical.parent}: {exc}"
        ) from exc
    key = _PackageKey(parent_stat.st_dev, parent_stat.st_ino, canonical.name)
    return canonical, parent_descriptor, key


def _lstat_at(parent_descriptor: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _validate_lock_file(value: os.stat_result, path: Path) -> None:
    if not stat.S_ISREG(value.st_mode):
        raise ProjectPackageLeaseError(f"Project lock is not a regular file: {path}")
    if value.st_uid != os.geteuid():
        raise ProjectPackageLeaseError(f"Project lock is not owned by this user: {path}")
    if value.st_nlink != 1:
        raise ProjectPackageLeaseError(f"Project lock has an unsafe hard-link count: {path}")


def _verify_linked_descriptor(
    parent_descriptor: int,
    name: str,
    opened: os.stat_result,
    path: Path,
) -> None:
    after = _lstat_at(parent_descriptor, name)
    if after is None or _identity(after) != _identity(opened):
        raise ProjectPackageLeaseError(f"Project lock path changed during acquisition: {path}")
    _validate_lock_file(after, path)


def _identity(value: os.stat_result) -> tuple[int, int]:
    return value.st_dev, value.st_ino


def _write_diagnostic_metadata(descriptor: int, metadata: dict[str, object]) -> None:
    encoded = (json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n").encode()
    os.ftruncate(descriptor, 0)
    os.lseek(descriptor, 0, os.SEEK_SET)
    remaining = memoryview(encoded)
    while remaining:
        written = os.write(descriptor, remaining)
        if written <= 0:
            raise OSError("could not complete project lock metadata write")
        remaining = remaining[written:]
    os.fsync(descriptor)


def _read_diagnostic_metadata(descriptor: int) -> dict[str, object] | None:
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        encoded = os.read(descriptor, _MAX_DIAGNOSTIC_METADATA_BYTES)
        raw = json.loads(encoded.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    result: dict[str, object] = {}
    for key, value in raw.items():
        if isinstance(key, str):
            result[key] = value
    return result


def _unlock_descriptor(descriptor: int) -> bool:
    if fcntl is None:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    except OSError:
        return False
    return True


def _close_descriptor(descriptor: int) -> bool:
    try:
        os.close(descriptor)
    except OSError:
        return False
    return True
