from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread

import pytest

from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.adapters.mock_precision_extraction import (
    MockPrecisionExtractionEngine,
)
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import ProjectStoreSession


class _RecordingStore(JsonProjectStore):
    def __init__(self) -> None:
        super().__init__()
        self.acquire_attempts: list[Path] = []

    def acquire_session(self, package_path: Path) -> ProjectStoreSession:
        self.acquire_attempts.append(package_path.resolve(strict=False))
        return super().acquire_session(package_path)


class _BlockingLoadStore(_RecordingStore):
    def __init__(self) -> None:
        super().__init__()
        self.load_entered = Event()
        self.allow_load = Event()

    def load(
        self,
        package_path: Path,
        *,
        session: ProjectStoreSession | None = None,
    ) -> tuple[Project, dict[str, bytes]]:
        self.load_entered.set()
        if not self.allow_load.wait(timeout=5.0):
            raise TimeoutError("test did not release the blocked project load")
        return super().load(package_path, session=session)


def _service(*, store: JsonProjectStore) -> ObjectWorkflowService:
    return ObjectWorkflowService(
        store=store,
        inference=MockCoreInferenceEngine(),
        extraction=MockPrecisionExtractionEngine(),
    )


def _seed_package(package_path: Path, *, name: str = "Seed") -> None:
    JsonProjectStore().save(Project(name=name), package_path, {})


def _assert_package_available(package_path: Path) -> None:
    lease = ProjectPackageLease.acquire(package_path)
    assert lease.release()


def _assert_shutdown_error(action: Callable[[], object]) -> None:
    with pytest.raises(ApplicationError) as caught:
        action()
    assert caught.value.code == "SERVICE_SHUT_DOWN"


def test_create_project_after_shutdown_is_rejected_without_state_mutation() -> None:
    store = _RecordingStore()
    service = _service(store=store)
    active = service.create_project("Before shutdown")

    service.shutdown()
    try:
        _assert_shutdown_error(lambda: service.create_project("After shutdown"))

        assert service.project is active
        assert service.active_package_path is None
        assert store.acquire_attempts == []
    finally:
        service.shutdown()


def test_load_project_after_shutdown_does_not_acquire_or_retain_package(
    tmp_path: Path,
) -> None:
    package_path = tmp_path / "load-after-shutdown.nova"
    _seed_package(package_path)
    store = _RecordingStore()
    service = _service(store=store)

    service.shutdown()
    try:
        _assert_shutdown_error(lambda: service.load_project(package_path))

        assert service.project is None
        assert service.active_package_path is None
        assert store.acquire_attempts == []
        _assert_package_available(package_path)
    finally:
        service.shutdown()


def test_save_project_after_shutdown_does_not_acquire_or_create_package(
    tmp_path: Path,
) -> None:
    package_path = tmp_path / "save-after-shutdown.nova"
    store = _RecordingStore()
    service = _service(store=store)
    active = service.create_project("Draft")

    service.shutdown()
    try:
        _assert_shutdown_error(lambda: service.save_project(package_path))

        assert service.project is active
        assert service.active_package_path is None
        assert store.acquire_attempts == []
        assert not package_path.exists()
        _assert_package_available(package_path)
    finally:
        service.shutdown()


@pytest.mark.parametrize(
    "start_operation",
    [
        pytest.param(
            lambda service: service.start_generate_hypothesis(),
            id="generate-hypothesis",
        ),
        pytest.param(
            lambda service: service.start_generate_extraction(),
            id="generate-extraction",
        ),
    ],
)
def test_async_mutation_after_shutdown_reports_lifecycle_error_first(
    start_operation: Callable[[ObjectWorkflowService], object],
) -> None:
    store = _RecordingStore()
    service = _service(store=store)
    active = service.create_project("Before shutdown")
    operations_before = list(active.operations)

    service.shutdown()
    try:
        _assert_shutdown_error(lambda: start_operation(service))

        assert service.project is active
        assert active.operations == operations_before
        assert store.acquire_attempts == []
    finally:
        service.shutdown()


def test_load_linearized_before_concurrent_shutdown_releases_its_session(
    tmp_path: Path,
) -> None:
    package_path = tmp_path / "concurrent-load.nova"
    _seed_package(package_path, name="Concurrent")
    store = _BlockingLoadStore()
    service = _service(store=store)
    loaded_projects: list[Project] = []
    errors: list[BaseException] = []
    shutdown_started = Event()
    shutdown_finished = Event()

    def load_project() -> None:
        try:
            loaded_projects.append(service.load_project(package_path))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the test thread
            errors.append(exc)

    def shut_down() -> None:
        shutdown_started.set()
        service.shutdown()
        shutdown_finished.set()

    load_thread = Thread(target=load_project)
    shutdown_thread = Thread(target=shut_down)
    try:
        load_thread.start()
        assert store.load_entered.wait(timeout=5.0)

        shutdown_thread.start()
        assert shutdown_started.wait(timeout=5.0)
        assert not shutdown_finished.is_set()

        store.allow_load.set()
        load_thread.join(timeout=5.0)
        shutdown_thread.join(timeout=5.0)

        assert not load_thread.is_alive()
        assert not shutdown_thread.is_alive()
        assert errors == []
        assert [project.name for project in loaded_projects] == ["Concurrent"]
        assert store.acquire_attempts == [package_path.resolve(strict=False)]
        _assert_package_available(package_path)
    finally:
        store.allow_load.set()
        if load_thread.ident is not None:
            load_thread.join(timeout=5.0)
        if shutdown_thread.ident is not None:
            shutdown_thread.join(timeout=5.0)
        service.shutdown()

