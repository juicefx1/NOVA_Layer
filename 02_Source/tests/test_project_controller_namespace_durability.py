from __future__ import annotations

from pathlib import Path

import pytest

import nova_layer.app.project_controller as project_controller_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    DETACHED_DIRECTORY_LOCK_SUFFIX,
    ActiveDirectoryLease,
)
from nova_layer.adapters.persistence.durability import PersistenceDurabilityError
from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.app.project_controller import ProjectController
from nova_layer.domain.models import (
    ArtistIntent,
    ExtractionPreview,
    MediaReference,
    Project,
    Sequence,
    Shot,
    SmartLayer,
    SmartLayerRender,
)


def _controller_with_render(
    tmp_path: Path,
) -> tuple[ProjectController, SmartLayer, Path, Path]:
    controller = ProjectController()
    assert controller.create_project("Render Durability", tmp_path) is not None
    project = controller.project
    package = controller.package_path
    assert project is not None
    assert package is not None

    image_reference = "renders/v0001/frame_000000.png"
    layer = SmartLayer(
        artist_intent=ArtistIntent(master_frame=0),
        renders=[
            SmartLayerRender(
                version=1,
                frame_start=0,
                frame_end=0,
                frames=[
                    ExtractionPreview(
                        frame_number=0,
                        image_reference=image_reference,
                        mask_reference="masks/master.png",
                    )
                ],
            )
        ],
        render_version_counter=1,
    )
    shot = Shot(
        media=MediaReference(
            relative_path="media/source.mov",
            fingerprint="sha256:namespace-durability",
            frame_count=1,
            frame_rate=24.0,
            width=2,
            height=2,
        ),
        range_start=0,
        range_end=0,
        master_frame=0,
        smart_layers=[layer],
    )
    project.sequences = [Sequence(shots=[shot])]
    render_path = package / "renders" / "v0001"
    render_path.mkdir()
    (render_path / "frame_000000.png").write_bytes(b"render")
    assert controller.save_current_project()
    return controller, layer, render_path, package / "renders"


def test_render_delete_barriers_exact_render_namespace_after_leased_removal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, layer, render_path, renders_root = _controller_with_render(tmp_path)
    events: list[tuple[str, Path]] = []
    real_remove_directory = ActiveDirectoryLease.remove_directory

    def remove_render(
        self: ActiveDirectoryLease,
        path: Path | None = None,
    ) -> bool:
        assert path is not None
        if Path(path) == render_path:
            events.append(("leased-remove", Path(path)))
        return real_remove_directory(self, path)

    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", remove_render)
    monkeypatch.setattr(
        project_controller_module,
        "directory_durability_barrier",
        lambda path: events.append(("barrier", Path(path))),
    )

    assert controller.delete_smart_layer_render(1)

    assert events == [("leased-remove", render_path), ("barrier", renders_root)]
    assert not layer.renders
    assert controller.shutdown()


def test_render_maintenance_collects_valid_inactive_detached_marker(
    tmp_path: Path,
) -> None:
    controller, _layer, render_path, _renders_root = _controller_with_render(tmp_path)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    lease = ActiveDirectoryLease.attach_existing(render_path)
    lease.release(marker_directory=render_path)
    markers = list(
        render_path.glob(f"{ACTIVE_DIRECTORY_LOCK_NAME}.*{DETACHED_DIRECTORY_LOCK_SUFFIX}")
    )
    assert len(markers) == 1

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert not list(render_path.glob(f"{ACTIVE_DIRECTORY_LOCK_NAME}.*-tombstone"))
    assert (render_path / "frame_000000.png").read_bytes() == b"render"
    assert controller.shutdown()


def test_render_delete_leased_removal_failure_skips_barrier_after_logical_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, layer, render_path, _renders_root = _controller_with_render(tmp_path)
    barriers: list[Path] = []
    deleted: list[int] = []
    controller.render_deleted.connect(deleted.append)

    def fail_removal(
        self: ActiveDirectoryLease,
        _path: Path | None = None,
    ) -> bool:
        self.release(remove_marker=False)
        raise OSError("simulated render cleanup failure")

    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", fail_removal)
    monkeypatch.setattr(
        project_controller_module,
        "directory_durability_barrier",
        lambda path: barriers.append(Path(path)),
    )

    assert controller.delete_smart_layer_render(1)

    assert not layer.renders
    assert render_path.is_dir()
    assert barriers == []
    assert deleted == [1]
    assert controller.shutdown()


def test_render_delete_barrier_failure_preserves_success_and_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, layer, render_path, renders_root = _controller_with_render(tmp_path)
    barriers: list[Path] = []
    deleted: list[int] = []
    controller.render_deleted.connect(deleted.append)

    def fail_barrier(path: Path) -> None:
        barriers.append(Path(path))
        raise PersistenceDurabilityError("simulated render namespace barrier failure")

    monkeypatch.setattr(
        project_controller_module,
        "directory_durability_barrier",
        fail_barrier,
    )

    assert controller.delete_smart_layer_render(1)

    assert not layer.renders
    assert not render_path.exists()
    assert barriers == [renders_root]
    assert deleted == [1]
    assert controller.shutdown()


def test_render_maintenance_collects_only_marked_unreferenced_version(
    tmp_path: Path,
) -> None:
    controller, layer, render_path, _renders_root = _controller_with_render(tmp_path)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    deletion_lease = ActiveDirectoryLease.attach_existing(
        render_path,
        purpose="render_deletion",
    )
    layer.renders.clear()
    assert controller.save_current_project()
    deletion_lease.release(remove_marker=False)

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert not render_path.exists()
    assert controller.shutdown()


def test_render_maintenance_preserves_markerless_unreferenced_version(
    tmp_path: Path,
) -> None:
    controller, layer, render_path, _renders_root = _controller_with_render(tmp_path)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    layer.renders.clear()
    assert controller.save_current_project()

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert (render_path / "frame_000000.png").read_bytes() == b"render"
    assert controller.shutdown()


def test_render_maintenance_preserves_unreferenced_version_with_wrong_purpose(
    tmp_path: Path,
) -> None:
    controller, layer, render_path, _renders_root = _controller_with_render(tmp_path)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    unrelated_lease = ActiveDirectoryLease.attach_existing(
        render_path,
        purpose="unrelated_operation",
    )
    layer.renders.clear()
    assert controller.save_current_project()
    unrelated_lease.release(remove_marker=False)

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert (render_path / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    assert (render_path / "frame_000000.png").read_bytes() == b"render"
    assert controller.shutdown()


def test_render_maintenance_detaches_stale_marker_from_referenced_version(
    tmp_path: Path,
) -> None:
    controller, _layer, render_path, _renders_root = _controller_with_render(tmp_path)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    stale_lease = ActiveDirectoryLease.attach_existing(render_path)
    assert controller.save_current_project()
    stale_lease.release(remove_marker=False)
    assert (render_path / ACTIVE_DIRECTORY_LOCK_NAME).is_file()

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert not (render_path / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert not list(render_path.glob(f"{ACTIVE_DIRECTORY_LOCK_NAME}.*-tombstone"))
    assert (render_path / "frame_000000.png").read_bytes() == b"render"
    assert controller.shutdown()


@pytest.mark.parametrize("removed", [True, False], ids=["removed", "preserved"])
def test_orphan_sweep_barriers_only_after_successful_removal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    removed: bool,
) -> None:
    store = JsonProjectStore()
    project = Project(name="Orphan Sweep")
    package = tmp_path / project.package_name
    store.save(project, package)
    renders_root = package / "renders"
    candidate = renders_root / f".staging_v0001_{'a' * 32}"
    candidate.mkdir()
    removals: list[Path] = []
    barriers: list[Path] = []

    def remove_candidate(path: Path, *, minimum_age_seconds: float) -> bool:
        assert minimum_age_seconds == 0
        removals.append(Path(path))
        return removed

    monkeypatch.setattr(
        project_controller_module,
        "remove_inactive_leased_directory",
        remove_candidate,
    )
    monkeypatch.setattr(
        project_controller_module,
        "directory_durability_barrier",
        lambda path: barriers.append(Path(path)),
    )
    controller = ProjectController(store=store)

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert removals == [candidate]
    assert barriers == ([renders_root] if removed else [])
    assert controller.shutdown()


def test_orphan_barrier_failure_does_not_block_open_and_stops_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    project = Project(name="Open With Orphans")
    package = tmp_path / project.package_name
    store.save(project, package)
    renders_root = package / "renders"
    candidates = [
        renders_root / f".staging_v{version:04d}_{token * 32}"
        for version, token in ((1, "b"), (2, "c"))
    ]
    for candidate in candidates:
        candidate.mkdir()
    removals: list[Path] = []
    barriers: list[Path] = []

    def report_removed(path: Path, *, minimum_age_seconds: float) -> bool:
        del minimum_age_seconds
        removals.append(Path(path))
        return True

    def fail_barrier(path: Path) -> None:
        barriers.append(Path(path))
        raise PersistenceDurabilityError("simulated orphan namespace barrier failure")

    monkeypatch.setattr(
        project_controller_module,
        "remove_inactive_leased_directory",
        report_removed,
    )
    monkeypatch.setattr(
        project_controller_module,
        "directory_durability_barrier",
        fail_barrier,
    )
    controller = ProjectController(store=store)

    assert controller.open_project(package) is not None

    assert len(removals) == 1
    assert removals[0] in candidates
    assert barriers == [renders_root]
    assert controller.shutdown()
