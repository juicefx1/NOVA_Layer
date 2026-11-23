from __future__ import annotations

from pathlib import Path
from typing import Protocol

from nova_layer.object_workflow.domain.models import Project


class ProjectStoreError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ProjectStoreSession(Protocol):
    """Opaque, store-owned lease for one canonical project package slot."""

    @property
    def package_path(self) -> Path: ...

    def matches(self, package_path: Path) -> bool: ...

    def close(self) -> bool:
        """Release ownership; false means ownership may remain and must be retried."""
        ...


class ProjectStore(Protocol):
    def acquire_session(self, package_path: Path) -> ProjectStoreSession: ...

    def save(
        self,
        project: Project,
        package_path: Path,
        assets: dict[str, bytes],
        *,
        session: ProjectStoreSession | None = None,
    ) -> None: ...

    def load(
        self,
        package_path: Path,
        *,
        session: ProjectStoreSession | None = None,
    ) -> tuple[Project, dict[str, bytes]]: ...
