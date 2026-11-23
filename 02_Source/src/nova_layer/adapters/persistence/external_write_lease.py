from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageBusyError,
    ProjectPackageLease,
    ProjectPackageLeaseError,
)


class ExternalWriteLeaseError(RuntimeError):
    """Raised when an external output cannot be locked safely."""


class ExternalWriteBusyError(ExternalWriteLeaseError):
    """Raised when another operation already owns the same output slot."""


@contextmanager
def external_write_lease_scope(target_path: Path) -> Iterator[None]:
    """Fail-fast exclusive lease for one external file or directory slot.

    The mature package lease implementation also provides the required stable
    sibling lock inode, in-process registry, fork handling, and POSIX ``flock``
    semantics for an output path that may not exist yet.
    """

    try:
        lease = ProjectPackageLease.acquire(target_path)
    except ProjectPackageBusyError as exc:
        raise ExternalWriteBusyError(
            f"External output is already being written: {target_path}"
        ) from exc
    except ProjectPackageLeaseError as exc:
        raise ExternalWriteLeaseError(
            f"Could not lock external output {target_path}: {exc}"
        ) from exc
    try:
        yield
    finally:
        if not lease.release():
            raise ExternalWriteLeaseError(f"Could not release external output lock: {target_path}")
