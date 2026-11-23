from __future__ import annotations

import os
import stat
import sys
from collections.abc import Iterable
from pathlib import Path

from nova_layer.adapters.persistence.safe_paths import (
    UnsafePackagePathError,
    resolve_within_root,
)

try:  # pragma: no cover - exercised on POSIX release targets
    import fcntl
except ImportError:  # pragma: no cover - conservative fallback for non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

_IS_MACOS = sys.platform == "darwin"

type _Identity = tuple[int, int]
type _PathIdentity = tuple[Path, _Identity]


class PersistenceDurabilityError(RuntimeError):
    """Raised when a path cannot be synchronized without following links."""


def sync_regular_file(path: Path) -> None:
    """Synchronize one linked regular-file inode without following a symlink.

    Opening, type, identity, and synchronization failures are strict. Descriptor
    close is intentionally best-effort and cannot replace an earlier sync error.
    """
    candidate = Path(path)
    before = candidate.lstat()
    _require_mode(candidate, before, expect_directory=False)
    _sync_verified_path(
        candidate,
        (before.st_dev, before.st_ino),
        expect_directory=False,
        full_macos_barrier=False,
    )


def sync_directory_tree(root: Path) -> None:
    """Synchronize a plain file tree, with every directory synced bottom-up.

    Only real directories and regular files are accepted. Symlinks and special
    entries are rejected rather than followed. This queues the complete tree for
    durable storage; callers should issue ``directory_durability_barrier`` on the
    transaction parent before publishing or advancing to the next rename phase.
    """
    root_path = Path(root)
    files, directories = _snapshot_plain_tree(root_path)
    for file_path, identity in files:
        _sync_verified_path(
            file_path,
            identity,
            expect_directory=False,
            full_macos_barrier=False,
        )
    for directory_path, identity in reversed(directories):
        _sync_verified_path(
            directory_path,
            identity,
            expect_directory=True,
            full_macos_barrier=False,
        )


def sync_package_paths(package_root: Path, relative_paths: Iterable[str]) -> None:
    """Synchronize selected package children and their namespace ancestry.

    This is the explicit incremental alternative to ``sync_directory_tree`` for
    controller-owned immutable asset transactions. Paths must be package-relative
    and already exist. Any symlink, special entry, escape, or missing component is
    rejected before the recovery journal may be published.
    """
    root = Path(package_root)
    root_stat = root.lstat()
    _require_mode(root, root_stat, expect_directory=True)
    root = root.resolve(strict=True)

    files: set[Path] = set()
    trees: set[Path] = set()
    ancestors: set[Path] = set()
    for relative in relative_paths:
        candidate = _resolve_plain_package_child(root, relative)
        candidate_stat = candidate.lstat()
        if stat.S_ISREG(candidate_stat.st_mode):
            files.add(candidate)
        elif stat.S_ISDIR(candidate_stat.st_mode):
            trees.add(candidate)
        else:
            raise PersistenceDurabilityError(
                f"Incremental durability refuses symbolic links or special entries: {candidate}"
            )

        parent = candidate.parent
        while True:
            ancestors.add(parent)
            if parent == root:
                break
            parent = parent.parent

    # A selected directory covers any explicitly selected descendant.
    minimal_trees = {
        candidate
        for candidate in trees
        if not any(candidate != other and candidate.is_relative_to(other) for other in trees)
    }
    files = {
        candidate
        for candidate in files
        if not any(candidate.is_relative_to(tree) for tree in minimal_trees)
    }

    for candidate in sorted(files):
        sync_regular_file(candidate)
    for candidate in sorted(minimal_trees):
        sync_directory_tree(candidate)
    for directory in sorted(
        ancestors,
        key=lambda candidate: (-len(candidate.relative_to(root).parts), candidate.as_posix()),
    ):
        _sync_directory_metadata(directory)


def directory_durability_barrier(path: Path) -> None:
    """Durably order a directory's earlier file and namespace operations.

    ``fsync`` persists the directory metadata on POSIX. On macOS, a subsequent
    ``F_FULLFSYNC`` is a strict transaction milestone that also asks the storage
    device to drain its write cache. Unsupported or failed barriers are surfaced
    to the caller rather than silently weakening the durability contract.
    """
    directory = Path(path)
    before = directory.lstat()
    _require_mode(directory, before, expect_directory=True)
    _sync_verified_path(
        directory,
        (before.st_dev, before.st_ino),
        expect_directory=True,
        full_macos_barrier=True,
    )


def directory_descriptor_durability_barrier(
    descriptor: int,
    display_path: Path,
) -> None:
    """Durably order namespace operations through an already pinned directory.

    The caller retains descriptor ownership. Unlike the path-based barrier, this
    variant cannot be redirected to a replacement directory between a dirfd-based
    rename and its durability confirmation.
    """
    path = Path(display_path)
    before = os.fstat(descriptor)
    _require_mode(path, before, expect_directory=True)
    identity = before.st_dev, before.st_ino
    os.fsync(descriptor)
    if _IS_MACOS:
        _full_fsync(descriptor)
    after = os.fstat(descriptor)
    _require_mode(path, after, expect_directory=True)
    if (after.st_dev, after.st_ino) != identity:
        raise PersistenceDurabilityError(
            f"Durability sync descriptor changed during synchronization: {path}"
        )


def _sync_directory_metadata(path: Path) -> None:
    """Queue one directory's namespace metadata without a device-wide barrier."""
    directory = Path(path)
    before = directory.lstat()
    _require_mode(directory, before, expect_directory=True)
    _sync_verified_path(
        directory,
        (before.st_dev, before.st_ino),
        expect_directory=True,
        full_macos_barrier=False,
    )


def _resolve_plain_package_child(root: Path, relative: str) -> Path:
    if not isinstance(relative, str):
        raise PersistenceDurabilityError(
            "Incremental durability paths must be package-relative strings."
        )
    try:
        resolved = resolve_within_root(
            root,
            relative,
            must_exist=True,
        )
    except UnsafePackagePathError as exc:
        raise PersistenceDurabilityError(str(exc)) from exc

    lexical = root.joinpath(*relative.replace("\\", "/").split("/"))
    if resolved != lexical:
        raise PersistenceDurabilityError(
            f"Incremental durability refuses symbolic-link paths: {relative}"
        )

    current = root
    parts = lexical.relative_to(root).parts
    for index, part in enumerate(parts):
        current /= part
        current_stat = current.lstat()
        if index < len(parts) - 1 and not stat.S_ISDIR(current_stat.st_mode):
            raise PersistenceDurabilityError(
                f"Incremental durability requires plain directory ancestry: {current}"
            )
        if stat.S_ISLNK(current_stat.st_mode):
            raise PersistenceDurabilityError(
                f"Incremental durability refuses symbolic-link paths: {relative}"
            )
    return lexical


def _snapshot_plain_tree(root: Path) -> tuple[list[_PathIdentity], list[_PathIdentity]]:
    root_stat = root.lstat()
    _require_mode(root, root_stat, expect_directory=True)
    files: list[_PathIdentity] = []
    directories: list[_PathIdentity] = [(root, (root_stat.st_dev, root_stat.st_ino))]

    def visit(directory: Path) -> None:
        with os.scandir(directory) as iterator:
            children = sorted(
                ((entry.name, entry.stat(follow_symlinks=False)) for entry in iterator),
                key=lambda item: item[0],
            )
        for name, child_stat in children:
            child = directory / name
            identity = (child_stat.st_dev, child_stat.st_ino)
            if stat.S_ISREG(child_stat.st_mode):
                files.append((child, identity))
                continue
            if stat.S_ISDIR(child_stat.st_mode):
                directories.append((child, identity))
                visit(child)
                continue
            raise PersistenceDurabilityError(
                f"Durability sync refuses symbolic links or special entries: {child}"
            )

    visit(root)
    return files, directories


def _sync_verified_path(
    path: Path,
    identity: _Identity,
    *,
    expect_directory: bool,
    full_macos_barrier: bool,
) -> None:
    flags = os.O_RDONLY | _required_os_flag("O_NOFOLLOW")
    if expect_directory:
        flags |= _required_os_flag("O_DIRECTORY")
    close_on_exec = getattr(os, "O_CLOEXEC", None)
    if isinstance(close_on_exec, int):
        flags |= close_on_exec

    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        _require_mode(path, opened, expect_directory=expect_directory)
        if (opened.st_dev, opened.st_ino) != identity:
            raise PersistenceDurabilityError(
                f"Durability sync path changed while it was being opened: {path}"
            )
        os.fsync(descriptor)
        if full_macos_barrier and _IS_MACOS:
            _full_fsync(descriptor)
        after = path.lstat()
        _require_mode(path, after, expect_directory=expect_directory)
        if (after.st_dev, after.st_ino) != identity:
            raise PersistenceDurabilityError(
                f"Durability sync path changed during synchronization: {path}"
            )
    finally:
        _close_descriptor(descriptor)


def _full_fsync(descriptor: int) -> None:
    if fcntl is None:
        raise PersistenceDurabilityError(
            "macOS F_FULLFSYNC is unavailable; durability cannot be guaranteed."
        )
    command = getattr(fcntl, "F_FULLFSYNC", None)
    if not isinstance(command, int):
        raise PersistenceDurabilityError(
            "macOS F_FULLFSYNC is unavailable; durability cannot be guaranteed."
        )
    fcntl.fcntl(descriptor, command)


def _required_os_flag(name: str) -> int:
    value = getattr(os, name, None)
    if not isinstance(value, int):
        raise PersistenceDurabilityError(
            f"{name} is unavailable; no-follow durability cannot be guaranteed."
        )
    return value


def _require_mode(
    path: Path,
    value: os.stat_result,
    *,
    expect_directory: bool,
) -> None:
    valid = stat.S_ISDIR(value.st_mode) if expect_directory else stat.S_ISREG(value.st_mode)
    if valid:
        return
    expected = "directory" if expect_directory else "regular file"
    raise PersistenceDurabilityError(
        f"Durability sync requires a {expected} without following links: {path}"
    )


def _close_descriptor(descriptor: int) -> None:
    try:
        os.close(descriptor)
    except OSError:
        pass
