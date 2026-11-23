from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pytest

from nova_layer.adapters.persistence.json_store import (
    JsonProjectStore,
    ProjectStoreError,
    RecoveryJournalPolicy,
)
from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease
from nova_layer.app.project_controller import ProjectController
from nova_layer.domain.models import Project, ProjectColorSettings


class RecordingProjectStore(JsonProjectStore):
    """Observe the controller's source-package durability contract."""

    def __init__(self, *, failures_remaining: int = 0) -> None:
        super().__init__()
        self.failures_remaining = failures_remaining
        self.pre_recovery_sync_calls: list[tuple[str, ...] | None] = []

    def save(
        self,
        project: Project,
        package_path: Path,
        *,
        lease: ProjectPackageLease | None = None,
        pre_recovery_sync_paths: Iterable[str] | None = None,
        recovery_policy: RecoveryJournalPolicy = RecoveryJournalPolicy.REPLACE_LEGACY,
    ) -> Path:
        materialized_paths = (
            None if pre_recovery_sync_paths is None else tuple(pre_recovery_sync_paths)
        )
        self.pre_recovery_sync_calls.append(materialized_paths)
        if self.failures_remaining:
            self.failures_remaining -= 1
            raise ProjectStoreError("simulated pre-baseline save failure")
        return super().save(
            project,
            package_path,
            lease=lease,
            pre_recovery_sync_paths=materialized_paths,
            recovery_policy=recovery_policy,
        )


def _write_external_package(tmp_path: Path, *, legacy: bool) -> Path:
    project = Project(name="External Project")
    package = tmp_path / ("Legacy.nova" if legacy else project.package_name)
    if not legacy:
        JsonProjectStore().save(project, package)
        return package

    package.mkdir()
    manifest = project.model_dump(mode="json")
    manifest["schema_version"] = "1.0"
    manifest.pop("color_settings", None)
    (package / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return package


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
def test_opened_package_establishes_baseline_before_metadata_fast_path(
    tmp_path: Path,
    legacy: bool,
) -> None:
    package = _write_external_package(tmp_path, legacy=legacy)
    store = RecordingProjectStore()
    controller = ProjectController(store=store)

    assert controller.open_project(package) is not None
    assert controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))
    assert controller.update_project_color_settings(ProjectColorSettings(backend="legacy"))

    assert store.pre_recovery_sync_calls == [None, ()]
    assert controller.shutdown()


def test_created_package_uses_metadata_fast_path_after_durable_create(
    tmp_path: Path,
) -> None:
    store = RecordingProjectStore()
    controller = ProjectController(store=store)

    assert controller.create_project("Created Project", tmp_path) is not None
    assert controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))

    assert store.pre_recovery_sync_calls == [None, ()]
    assert controller.shutdown()


def test_failed_full_baseline_save_does_not_enable_metadata_fast_path(
    tmp_path: Path,
) -> None:
    package = _write_external_package(tmp_path, legacy=False)
    store = RecordingProjectStore(failures_remaining=1)
    controller = ProjectController(store=store)

    assert controller.open_project(package) is not None
    assert not controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))
    assert controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))
    assert controller.update_project_color_settings(ProjectColorSettings(backend="legacy"))

    assert store.pre_recovery_sync_calls == [None, None, ()]
    assert controller.shutdown()
