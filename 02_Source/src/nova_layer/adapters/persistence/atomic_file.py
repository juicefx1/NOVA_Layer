from __future__ import annotations

import errno
import os
from pathlib import Path

_LINK_UNSUPPORTED_ERRNOS = {
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EPERM,
}


def publish_no_clobber(temporary: Path, destination: Path) -> None:
    """Publish a sibling temporary file without replacing committed bytes.

    Hard links provide the strongest portable no-clobber operation. Some external
    and network filesystems do not support them, so controller-generated UUID
    destinations may fall back to an exclusive placeholder followed by atomic
    replacement of that placeholder. The fallback requires the project's normal
    single-writer contract.
    """
    try:
        os.link(temporary, destination)
        return
    except OSError as exc:
        if exc.errno not in _LINK_UNSUPPORTED_ERRNOS:
            raise

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(destination, flags, 0o600)
    reservation: os.stat_result | None = None
    try:
        try:
            reservation = os.fstat(descriptor)
        finally:
            os.close(descriptor)
    except Exception:
        _remove_reservation(destination, reservation)
        raise

    try:
        assert reservation is not None
        if not _matches_reservation(destination, reservation):
            raise FileExistsError(
                errno.EEXIST,
                "Reserved destination changed before publication",
                destination,
            )
        os.replace(temporary, destination)
    except Exception:
        _remove_reservation(destination, reservation)
        raise


def _matches_reservation(destination: Path, reservation: os.stat_result) -> bool:
    try:
        current = os.stat(destination, follow_symlinks=False)
    except OSError:
        return False
    return (current.st_dev, current.st_ino) == (reservation.st_dev, reservation.st_ino)


def _remove_reservation(
    destination: Path,
    reservation: os.stat_result | None,
) -> None:
    if reservation is not None and not _matches_reservation(destination, reservation):
        return
    try:
        destination.unlink(missing_ok=True)
    except OSError:
        pass
