from __future__ import annotations

import json
from pathlib import Path
from threading import Event, Thread

import pytest

import nova_layer.export_render as export_render_module
from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageBusyError,
    ProjectPackageLease,
)
from nova_layer.app.project_controller import ProjectController
from nova_layer.domain.models import (
    ArtistIntent,
    MediaReference,
    Project,
    Sequence,
    Shot,
    SmartLayer,
    SmartLayerRender,
)
from nova_layer.export.smart_layer import ExportFormat, SmartLayerExportResult
from nova_layer.host.session import HeadlessHostSession, HostSessionError


def _write_project(store: JsonProjectStore, package: Path, name: str) -> Project:
    project = Project(
        name=name,
        sequences=[
            Sequence(
                shots=[
                    Shot(
                        media=MediaReference(
                            relative_path="media/source.mov",
                            fingerprint="test:fingerprint",
                            frame_count=1,
                            frame_rate=24.0,
                            width=2,
                            height=2,
                        ),
                        range_start=0,
                        range_end=0,
                        master_frame=0,
                    )
                ]
            )
        ],
    )
    store.save(project, package)
    return project


def _assert_available(package: Path) -> None:
    lease = ProjectPackageLease.acquire(package)
    lease.release()


def test_store_one_shot_operations_release_the_package_lease(tmp_path: Path) -> None:
    store = JsonProjectStore()
    package = tmp_path / "one-shot.nova"
    project = Project(name="One Shot")

    store.save(project, package)
    _assert_available(package)

    loaded = store.load(package)
    assert loaded.id == project.id
    _assert_available(package)

    recovery_path = store.recovery_path(package)
    recovery_path.write_text(
        json.dumps(project.model_dump(mode="json")),
        encoding="utf-8",
    )
    assert store.load_recovery(package).id == project.id
    _assert_available(package)

    store.discard_recovery(package)
    assert not recovery_path.exists()
    _assert_available(package)


def test_controllers_exclude_each_other_until_owner_shutdown(tmp_path: Path) -> None:
    store = JsonProjectStore()
    package = tmp_path / "controller.nova"
    _write_project(store, package, "Controller")
    first = ProjectController()
    second = ProjectController()
    errors: list[str] = []
    second.error_occurred.connect(errors.append)

    assert first.open_project(package) is not None
    assert second.open_project(package) is None
    assert errors and "already open" in errors[-1].lower()

    assert first.shutdown(timeout_ms=1_000)
    assert second.open_project(package) is not None


def test_headless_sessions_exclude_each_other_until_owner_close(tmp_path: Path) -> None:
    store = JsonProjectStore()
    package = tmp_path / "headless.nova"
    _write_project(store, package, "Headless")
    first = HeadlessHostSession()
    second = HeadlessHostSession()

    try:
        assert first.open_project(package).name == "Headless"
        with pytest.raises(HostSessionError, match="already open"):
            second.open_project(package)

        first.close()
        assert second.open_project(package).name == "Headless"
    finally:
        first.close()
        second.close()


def test_headless_session_can_open_valid_project_without_a_shot(tmp_path: Path) -> None:
    store = JsonProjectStore()
    package = tmp_path / "empty.nova"
    project = Project(name="Empty")
    store.save(project, package)
    session = HeadlessHostSession()

    try:
        opened = session.open_project(package)
        assert opened.id == project.id
        assert session.status()["shot"] is None
        with pytest.raises(ProjectPackageBusyError):
            ProjectPackageLease.acquire(package)
    finally:
        session.close()

    _assert_available(package)


def test_controller_and_headless_reload_reuse_their_session_lease(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    controller_package = tmp_path / "controller-reload.nova"
    headless_package = tmp_path / "headless-reload.nova"
    _write_project(store, controller_package, "Controller Reload")
    _write_project(store, headless_package, "Headless Reload")
    controller = ProjectController()
    session = HeadlessHostSession()

    try:
        assert controller.open_project(controller_package) is not None
        controller_lease = controller._package_lease
        assert controller_lease is not None
        assert controller.open_project(controller_package) is not None
        assert controller._package_lease is controller_lease

        assert session.open_project(headless_package).name == "Headless Reload"
        session_lease = session._package_lease
        assert session_lease is not None
        assert session.reload().name == "Headless Reload"
        assert session._package_lease is session_lease
    finally:
        session.close()


def test_failed_controller_switch_preserves_current_project_and_lease(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    current_package = tmp_path / "current.nova"
    locked_package = tmp_path / "locked.nova"
    _write_project(store, current_package, "Current")
    _write_project(store, locked_package, "Locked")
    controller = ProjectController()

    assert controller.open_project(current_package) is not None
    current_project = controller.project
    current_lease = controller._package_lease
    assert current_project is not None
    assert current_lease is not None

    blocker = ProjectPackageLease.acquire(locked_package)
    try:
        assert controller.open_project(locked_package) is None
        assert controller.project is current_project
        assert controller.package_path == current_package.resolve()
        assert controller._package_lease is current_lease
        assert current_lease.active
        with pytest.raises(ProjectPackageBusyError):
            ProjectPackageLease.acquire(current_package)
    finally:
        blocker.release()


def test_failed_headless_switch_preserves_current_project_and_lease(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    current_package = tmp_path / "headless-current.nova"
    locked_package = tmp_path / "headless-locked.nova"
    _write_project(store, current_package, "Headless Current")
    _write_project(store, locked_package, "Headless Locked")
    session = HeadlessHostSession()

    assert session.open_project(current_package) is not None
    current_project = session.project
    current_lease = session._package_lease
    assert current_project is not None
    assert current_lease is not None

    blocker = ProjectPackageLease.acquire(locked_package)
    try:
        with pytest.raises(HostSessionError, match="already open"):
            session.open_project(locked_package)
        assert session.project is current_project
        assert session.package_path == str(current_package.resolve())
        assert session._package_lease is current_lease
        assert current_lease.active
        with pytest.raises(ProjectPackageBusyError):
            ProjectPackageLease.acquire(current_package)
    finally:
        blocker.release()
        session.close()


def test_successful_controller_switch_releases_previous_package(tmp_path: Path) -> None:
    store = JsonProjectStore()
    first_package = tmp_path / "first.nova"
    second_package = tmp_path / "second.nova"
    _write_project(store, first_package, "First")
    _write_project(store, second_package, "Second")
    controller = ProjectController()

    assert controller.open_project(first_package) is not None
    first_lease = controller._package_lease
    assert first_lease is not None
    assert controller.open_project(second_package) is not None
    assert not first_lease.active
    assert controller.package_path == second_package.resolve()

    _assert_available(first_package)
    with pytest.raises(ProjectPackageBusyError):
        ProjectPackageLease.acquire(second_package)


def test_successful_headless_switch_releases_previous_package(tmp_path: Path) -> None:
    store = JsonProjectStore()
    first_package = tmp_path / "headless-first.nova"
    second_package = tmp_path / "headless-second.nova"
    _write_project(store, first_package, "Headless First")
    _write_project(store, second_package, "Headless Second")
    session = HeadlessHostSession()

    try:
        assert session.open_project(first_package) is not None
        first_lease = session._package_lease
        assert first_lease is not None
        assert session.open_project(second_package) is not None
        assert not first_lease.active
        assert session.package_path == str(second_package.resolve())

        _assert_available(first_package)
        with pytest.raises(ProjectPackageBusyError):
            ProjectPackageLease.acquire(second_package)
    finally:
        session.close()


def test_direct_render_export_holds_lease_for_the_complete_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "render-export.nova"
    output = tmp_path / "output"
    exported_path = output / "exported"
    project = _write_project(store, package, "Render Export")
    shot = project.sequences[0].shots[0]
    shot.smart_layers = [
        SmartLayer(
            artist_intent=ArtistIntent(master_frame=0),
            renders=[
                SmartLayerRender(
                    version=1,
                    frame_start=0,
                    frame_end=0,
                    frames=[],
                )
            ],
        )
    ]
    store.save(project, package)
    callback_reached = False

    def fake_export_smart_layer_assets(**_kwargs: object) -> SmartLayerExportResult:
        nonlocal callback_reached
        callback_reached = True
        with pytest.raises(ProjectPackageBusyError):
            ProjectPackageLease.acquire(package)
        return SmartLayerExportResult(
            path=exported_path,
            format=ExportFormat.PNG_SEQUENCE,
            file_count=0,
        )

    monkeypatch.setattr(
        export_render_module,
        "export_smart_layer_assets",
        fake_export_smart_layer_assets,
    )

    result = export_render_module.export_render_from_project(package, output)

    assert callback_reached
    assert result == exported_path
    _assert_available(package)


def test_shutdown_timeout_retains_lease_then_successful_retry_releases_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "shutdown.nova"
    _write_project(store, package, "Shutdown")
    controller = ProjectController()
    assert controller.open_project(package) is not None

    monkeypatch.setattr(controller._jobs, "shutdown", lambda *, timeout_ms: False)
    assert controller.shutdown(timeout_ms=0) is False
    with pytest.raises(ProjectPackageBusyError):
        ProjectPackageLease.acquire(package)

    monkeypatch.setattr(controller._jobs, "shutdown", lambda *, timeout_ms: True)
    assert controller.shutdown(timeout_ms=1_000) is True
    _assert_available(package)


def test_shutdown_release_failure_retains_controller_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nova_layer.adapters.persistence.project_package_lease as lease_module

    store = JsonProjectStore()
    package = tmp_path / "shutdown-release-failure.nova"
    _write_project(store, package, "Shutdown Release Failure")
    controller = ProjectController()
    assert controller.open_project(package) is not None
    lease = controller._package_lease
    assert lease is not None

    with monkeypatch.context() as patcher:
        patcher.setattr(lease_module, "_unlock_descriptor", lambda _fd: False)
        patcher.setattr(lease_module, "_close_descriptor", lambda _fd: False)

        assert controller.shutdown(timeout_ms=1_000) is False
        assert controller._package_lease is lease
        assert lease_module._process_owners[lease._key] == lease.token
        assert lease_module._release_quarantine[lease.token] is lease

    with pytest.raises(ProjectPackageBusyError, match="this process"):
        ProjectPackageLease.acquire(package)

    assert controller.shutdown(timeout_ms=1_000) is True
    assert controller._package_lease is None
    _assert_available(package)


def test_headless_close_waits_for_concurrent_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    package = tmp_path / "headless-save-close.nova"
    _write_project(store, package, "Headless Save Close")
    session = HeadlessHostSession(store=store)
    session.open_project(package)
    lease = session._package_lease
    assert lease is not None

    save_entered = Event()
    allow_save = Event()
    close_started = Event()
    close_finished = Event()
    results: list[object] = []
    errors: list[BaseException] = []
    original_save = store.save

    def blocking_save(*args: object, **kwargs: object) -> None:
        save_entered.set()
        if not allow_save.wait(timeout=5.0):
            raise TimeoutError("Timed out waiting to finish the headless save.")
        original_save(*args, **kwargs)  # type: ignore[arg-type]

    def save_session() -> None:
        try:
            results.append(session.save())
        except BaseException as exc:  # noqa: BLE001 - forwarded to test thread
            errors.append(exc)

    def close_session() -> None:
        close_started.set()
        try:
            results.append(session.close())
        except BaseException as exc:  # noqa: BLE001 - forwarded to test thread
            errors.append(exc)
        finally:
            close_finished.set()

    monkeypatch.setattr(store, "save", blocking_save)
    save_thread = Thread(target=save_session)
    close_thread = Thread(target=close_session)
    save_thread.start()
    try:
        assert save_entered.wait(timeout=5.0)
        close_thread.start()
        assert close_started.wait(timeout=5.0)
        assert not close_finished.wait(timeout=0.1)
    finally:
        allow_save.set()
        save_thread.join(timeout=5.0)
        if close_thread.ident is not None:
            close_thread.join(timeout=5.0)
        if save_thread.is_alive() or close_thread.is_alive():
            raise AssertionError("Headless save/close worker did not finish.")

    assert not errors
    assert results[-1] is True
    assert session.project is None
    assert session.package_path is None
    assert not lease.active
    _assert_available(package)
