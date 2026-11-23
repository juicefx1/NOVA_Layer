from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION = "2.0"
SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS = frozenset(
    {CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION}
)
OBJECT_WORKFLOW_WRITE_SCHEMA_VERSION = CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION

type ProjectManifest = dict[str, Any]
type ProjectManifestMigration = Callable[[ProjectManifest], ProjectManifest]
type ProjectMigrationTransition = tuple[str, ProjectManifestMigration]

_SCHEMA_VERSION_PATTERN = re.compile(
    r"(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})"
)
_FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR = 2


class ObjectWorkflowMigrationError(ValueError):
    """A registered migration violated its deterministic version contract."""


class UnsupportedObjectWorkflowSchemaError(ObjectWorkflowMigrationError):
    """The manifest has no explicitly registered path to the current schema."""


@dataclass(frozen=True, slots=True)
class ObjectWorkflowMigrationResult:
    manifest: ProjectManifest
    original_version: str
    final_version: str
    applied_steps: tuple[str, ...]


class ObjectWorkflowMigrationRegistry:
    """Deterministic, fail-closed migrations for Object Workflow manifests.

    Production intentionally registers no 1.x transition: those versions belong
    to NOVA's separate main-project bounded context. The registry makes future
    Object Workflow migrations explicit without weakening that boundary today.
    """

    def __init__(
        self,
        *,
        transitions: Mapping[str, ProjectMigrationTransition] | None = None,
        current_version: str = CURRENT_OBJECT_WORKFLOW_SCHEMA_VERSION,
        supported_versions: frozenset[str] = SUPPORTED_OBJECT_WORKFLOW_SCHEMA_VERSIONS,
    ) -> None:
        current_order = _version_tuple(current_version)
        if current_order[0] < _FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR:
            raise ObjectWorkflowMigrationError(
                "Object Workflow registry cannot target NOVA's legacy main-project "
                f"schema family: {current_version!r}"
            )
        if current_version not in supported_versions:
            raise ObjectWorkflowMigrationError(
                f"current Object Workflow schema {current_version!r} must be in the "
                "supported-version set"
            )
        for supported_version in supported_versions:
            supported_order = _version_tuple(supported_version)
            if supported_order[0] < _FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR:
                raise ObjectWorkflowMigrationError(
                    "Object Workflow registry cannot support NOVA's legacy "
                    f"main-project schema family: {supported_version!r}"
                )

        self._current_version = current_version
        self._supported_versions = frozenset(supported_versions)
        self._transitions = dict(transitions or {})
        for source_version, (next_version, _migration) in self._transitions.items():
            source_order = _version_tuple(source_version)
            next_order = _version_tuple(next_version)
            if (
                source_order[0] < _FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR
                or next_order[0] < _FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR
            ):
                raise ObjectWorkflowMigrationError(
                    "Object Workflow migrations cannot cross NOVA's legacy "
                    "main-project schema boundary"
                )
            if (
                source_version not in self._supported_versions
                or next_version not in self._supported_versions
            ):
                raise ObjectWorkflowMigrationError(
                    "Object Workflow migration endpoints must both be explicitly "
                    "supported"
                )

    def migrate(self, manifest: ProjectManifest) -> ObjectWorkflowMigrationResult:
        if not isinstance(manifest, dict):
            raise ObjectWorkflowMigrationError(
                "Object Workflow project manifest root must be an object."
            )
        original_version = _require_schema_version(manifest)
        original_order = _version_tuple(original_version)
        current_order = _version_tuple(self._current_version)
        if original_order[0] < _FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR:
            raise UnsupportedObjectWorkflowSchemaError(
                f"schema_version {original_version!r} belongs to NOVA's legacy "
                "main-project schema family and cannot be loaded as an Object "
                "Workflow project"
            )
        if original_order > current_order:
            raise UnsupportedObjectWorkflowSchemaError(
                f"Object Workflow schema {original_version} is newer than supported "
                f"schema {self._current_version}. Open it with a "
                "newer NOVA Layer version."
            )
        if original_version not in self._supported_versions:
            raise UnsupportedObjectWorkflowSchemaError(
                "no safe Object Workflow migration path exists from schema "
                f"{original_version} to {self._current_version}"
            )

        working = deepcopy(manifest)
        version = original_version
        applied: list[str] = []
        visited: set[str] = set()
        while version != self._current_version:
            if version in visited:
                raise ObjectWorkflowMigrationError(
                    f"Object Workflow migration cycle detected at schema {version}."
                )
            visited.add(version)
            transition = self._transitions.get(version)
            if transition is None:
                raise UnsupportedObjectWorkflowSchemaError(
                    "no safe Object Workflow migration path exists from schema "
                    f"{version} to {self._current_version}"
                )

            next_version, migration = transition
            next_order = _version_tuple(next_version)
            version_order = _version_tuple(version)
            if (
                next_order[0] < _FIRST_OBJECT_WORKFLOW_SCHEMA_MAJOR
                or next_version not in self._supported_versions
                or next_order <= version_order
                or next_order > current_order
            ):
                raise ObjectWorkflowMigrationError(
                    f"invalid Object Workflow migration transition: {version} → "
                    f"{next_version}"
                )
            try:
                migrated = migration(deepcopy(working))
            except Exception as exc:
                raise ObjectWorkflowMigrationError(
                    f"Object Workflow migration {version} → {next_version} failed: {exc}"
                ) from exc
            if not isinstance(migrated, dict):
                raise ObjectWorkflowMigrationError(
                    f"Object Workflow migration {version} → {next_version} did not "
                    "produce an object"
                )
            if migrated.get("schema_version") != next_version:
                raise ObjectWorkflowMigrationError(
                    f"Object Workflow migration {version} → {next_version} did not "
                    "produce the expected schema_version"
                )
            working = migrated
            applied.append(f"{version} → {next_version}")
            version = next_version

        return ObjectWorkflowMigrationResult(
            manifest=working,
            original_version=original_version,
            final_version=version,
            applied_steps=tuple(applied),
        )


def _require_schema_version(manifest: ProjectManifest) -> str:
    value = manifest.get("schema_version")
    if not isinstance(value, str) or _SCHEMA_VERSION_PATTERN.fullmatch(value) is None:
        raise UnsupportedObjectWorkflowSchemaError(
            "Object Workflow project requires a major.minor string schema_version; "
            f"received {value!r}"
        )
    return value


def _version_tuple(value: object) -> tuple[int, int]:
    match = (
        _SCHEMA_VERSION_PATTERN.fullmatch(value)
        if isinstance(value, str)
        else None
    )
    if match is None:
        raise ObjectWorkflowMigrationError(f"invalid schema version: {value!r}")
    return int(match.group(1)), int(match.group(2))
