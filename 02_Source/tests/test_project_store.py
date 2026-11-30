from __future__ import annotations

from pathlib import Path

from test_domain import make_project

from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.domain.models import ProjectColorSettings

_SAVE_PUBLISH_PURPOSE = "project_save_publish"


def test_project_store_roundtrip_without_color_settings(tmp_path: Path) -> None:
    project = make_project()
    assert project.color_settings is None
    package = tmp_path / project.package_name
    store = JsonProjectStore()
    store.save(project, package)
    restored = store.load(package)
    assert restored.schema_version == "1.9"
    assert restored.color_settings is None
    assert restored.name == project.name
    assert len(restored.sequences[0].shots) == len(project.sequences[0].shots)
    assert not (package / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_project_store_roundtrip_with_color_settings(tmp_path: Path) -> None:
    project = make_project()
    project.color_settings = ProjectColorSettings(
        backend="ocio",
        config_kind="env",
        config_value="OCIO",
        input_color_space="scene_linear",
        pin_display_view=True,
    )
    package = tmp_path / project.package_name
    store = JsonProjectStore()
    store.save(project, package)
    restored = store.load(package)
    assert restored.color_settings is not None
    assert restored.color_settings.model_dump() == project.color_settings.model_dump()


def test_load_cleans_only_exact_inactive_package_temporary(tmp_path: Path) -> None:
    project = make_project()
    package = tmp_path / project.package_name
    store = JsonProjectStore(orphan_grace_seconds=0)
    store.save(project, package)
    exact = package.with_name(f"{package.name}.{'a' * 32}.tmp")
    near_miss = package.with_name(f"{package.name}.{'b' * 31}.tmp")
    exact_lease = ActiveDirectoryLease.create(exact, purpose=_SAVE_PUBLISH_PURPOSE)
    near_lease = ActiveDirectoryLease.create(near_miss, purpose=_SAVE_PUBLISH_PURPOSE)
    exact_lease.release(remove_marker=False)
    near_lease.release(remove_marker=False)

    assert store.load(package).id == project.id

    assert not exact.exists()
    assert near_miss.is_dir()


def test_load_preserves_active_and_young_package_temporaries(tmp_path: Path) -> None:
    project = make_project()
    package = tmp_path / project.package_name
    immediate = JsonProjectStore(orphan_grace_seconds=0)
    immediate.save(project, package)
    active = package.with_name(f"{package.name}.{'c' * 32}.tmp")
    lease = ActiveDirectoryLease.create(active, purpose=_SAVE_PUBLISH_PURPOSE)

    assert immediate.load(package).id == project.id
    assert active.is_dir()

    lease.release(remove_marker=False)
    conservative = JsonProjectStore(orphan_grace_seconds=60)
    assert conservative.load(package).id == project.id
    assert active.is_dir()

    assert immediate.load(package).id == project.id
    assert not active.exists()


def test_recovery_journal_defers_package_temporary_cleanup(tmp_path: Path) -> None:
    project = make_project()
    package = tmp_path / project.package_name
    store = JsonProjectStore(orphan_grace_seconds=0)
    store.save(project, package)
    orphan = package.with_name(f"{package.name}.{'d' * 32}.tmp")
    lease = ActiveDirectoryLease.create(orphan, purpose=_SAVE_PUBLISH_PURPOSE)
    lease.release(remove_marker=False)
    recovery = store.recovery_path(package)
    recovery.write_bytes((package / "manifest.json").read_bytes())

    assert store.load(package).id == project.id
    assert orphan.is_dir()

    store.discard_recovery(package)
    assert not orphan.exists()


def test_save_never_writes_through_legacy_recovery_temporary_symlink(
    tmp_path: Path,
) -> None:
    project = make_project()
    package = tmp_path / project.package_name
    store = JsonProjectStore()
    recovery = store.recovery_path(package)
    legacy_temporary = recovery.with_name(f"{recovery.name}.tmp")
    valuable = tmp_path / "valuable.txt"
    valuable.write_text("do not replace", encoding="utf-8")
    try:
        legacy_temporary.symlink_to(valuable)
    except OSError:
        return

    store.save(project, package)

    assert valuable.read_text(encoding="utf-8") == "do not replace"
    assert legacy_temporary.is_symlink()
    assert not list(tmp_path.glob(f".{recovery.name}.*.tmp"))


def test_load_cleans_only_exact_old_regular_recovery_temporary(
    tmp_path: Path,
) -> None:
    project = make_project()
    package = tmp_path / project.package_name
    store = JsonProjectStore(orphan_grace_seconds=0)
    store.save(project, package)
    recovery = store.recovery_path(package)
    exact = tmp_path / f".{recovery.name}.{'a' * 32}.tmp"
    near_miss = tmp_path / f".{recovery.name}.{'b' * 31}.tmp"
    valuable = tmp_path / "valuable-recovery.txt"
    linked = tmp_path / f".{recovery.name}.{'c' * 32}.tmp"
    exact.write_text("orphaned snapshot", encoding="utf-8")
    near_miss.write_text("preserve near miss", encoding="utf-8")
    valuable.write_text("preserve target", encoding="utf-8")
    try:
        linked.symlink_to(valuable)
    except OSError:
        return

    assert store.load(package).id == project.id

    assert not exact.exists()
    assert near_miss.read_text(encoding="utf-8") == "preserve near miss"
    assert linked.is_symlink()
    assert valuable.read_text(encoding="utf-8") == "preserve target"
