from __future__ import annotations

import ctypes
import errno
import os
import sys

_DARWIN_AT_FDCWD = -2
_DARWIN_RENAME_EXCL = 0x00000004
_LINUX_AT_FDCWD = -100
_LINUX_RENAME_NOREPLACE = 0x00000001


def rename_no_replace(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    source_dir_fd: int | None = None,
    destination_dir_fd: int | None = None,
) -> None:
    """Atomically rename an entry only while the destination is absent.

    The operation works for files and directories. On supported POSIX systems,
    optional directory descriptors keep relative names anchored to directories
    that the caller has already opened and validated. Platforms without a true
    no-replace rename fail closed rather than falling back to a racy existence
    check followed by a replacing rename.
    """
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    if b"\x00" in source_bytes or b"\x00" in destination_bytes:
        raise ValueError("embedded null byte")

    if sys.platform == "darwin":
        _renameatx_no_replace(
            source_bytes,
            destination_bytes,
            source_dir_fd=(
                _DARWIN_AT_FDCWD if source_dir_fd is None else source_dir_fd
            ),
            destination_dir_fd=(
                _DARWIN_AT_FDCWD
                if destination_dir_fd is None
                else destination_dir_fd
            ),
            destination=destination,
        )
        return

    if sys.platform.startswith("linux"):
        _renameat2_no_replace(
            source_bytes,
            destination_bytes,
            source_dir_fd=(
                _LINUX_AT_FDCWD if source_dir_fd is None else source_dir_fd
            ),
            destination_dir_fd=(
                _LINUX_AT_FDCWD
                if destination_dir_fd is None
                else destination_dir_fd
            ),
            destination=destination,
        )
        return

    if os.name == "nt":  # pragma: no cover - release target is macOS
        if source_dir_fd is not None or destination_dir_fd is not None:
            raise OSError(
                errno.ENOTSUP,
                "directory-relative no-replace rename is unavailable",
                destination,
            )
        # Windows rename already rejects an existing destination.
        os.rename(source, destination)
        return

    raise OSError(  # pragma: no cover - fail-closed portability guard
        errno.ENOTSUP,
        "atomic no-replace rename is unavailable",
        destination,
    )


def _renameatx_no_replace(
    source: bytes,
    destination_bytes: bytes,
    *,
    source_dir_fd: int,
    destination_dir_fd: int,
    destination: str | os.PathLike[str],
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename_exclusive = libc.renameatx_np
    except AttributeError as exc:  # pragma: no cover - old unsupported macOS
        raise OSError(
            errno.ENOTSUP,
            "atomic no-replace rename is unavailable",
            destination,
        ) from exc
    rename_exclusive.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename_exclusive.restype = ctypes.c_int
    ctypes.set_errno(0)
    result = rename_exclusive(
        source_dir_fd,
        source,
        destination_dir_fd,
        destination_bytes,
        _DARWIN_RENAME_EXCL,
    )
    _raise_rename_error(result, destination)


def _renameat2_no_replace(
    source: bytes,
    destination_bytes: bytes,
    *,
    source_dir_fd: int,
    destination_dir_fd: int,
    destination: str | os.PathLike[str],
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename_no_replace = libc.renameat2
    except AttributeError as exc:  # pragma: no cover - old libc/kernel
        raise OSError(
            errno.ENOTSUP,
            "atomic no-replace rename is unavailable",
            destination,
        ) from exc
    rename_no_replace.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename_no_replace.restype = ctypes.c_int
    ctypes.set_errno(0)
    result = rename_no_replace(
        source_dir_fd,
        source,
        destination_dir_fd,
        destination_bytes,
        _LINUX_RENAME_NOREPLACE,
    )
    _raise_rename_error(result, destination)


def _raise_rename_error(
    result: int,
    destination: str | os.PathLike[str],
) -> None:
    if result == 0:
        return
    error_number = ctypes.get_errno() or errno.EIO
    raise OSError(
        error_number,
        os.strerror(error_number),
        destination,
    )
