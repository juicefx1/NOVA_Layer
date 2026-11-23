from __future__ import annotations

from pathlib import Path
from threading import Event, Thread

import pytest

from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageBusyError,
    ProjectPackageLease,
)
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import ProjectStoreError


def _service(*, store: JsonProjectStore | None = None) -> ObjectWorkflowService:
    return ObjectWorkflowService(
        store=store or JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
    )


def _seed_package(package_path: Path, *, name: str) -> None:
    JsonProjectStore().save(Project(name=name), package_path, {})


def _assert_package_owned(package_path: Path) -> None:
    try:
        unexpected = ProjectPackageLease.acquire(package_path)
    except ProjectPackageBusyError:
        return
    unexpected.release()
    pytest.fail(f"expected an active session lease for {package_path}")


def _assert_package_available(package_path: Path) -> None:
    available = ProjectPackageLease.acquire(package_path)
    assert available.release()


def test_services_exclude_each_other_until_owner_shutdown(tmp_path: Path) -> None:
    package = tmp_path / "shared.nova"
    _seed_package(package, name="Shared")
    first = _service()
    second = _service()

    try:
        opened = first.load_project(package)
        second_local = second.create_project("Second Local")
        _assert_package_owned(package)

        with pytest.raises(ApplicationError) as caught:
            second.load_project(package)

        assert caught.value.code == "PACKAGE_BUSY"
        assert second.project is second_local
        assert second.active_package_path is None

        first.shutdown()
        assert second.load_project(package).id == opened.id
        _assert_package_owned(package)
    finally:
        first.shutdown()
        second.shutdown()

    _assert_package_available(package)


def test_unsaved_project_replacement_releases_loaded_package(tmp_path: Path) -> None:
    package = tmp_path / "replaced.nova"
    _seed_package(package, name="Loaded")
    first = _service()
    second = _service()

    try:
        first.load_project(package)
        _assert_package_owned(package)

        replacement = first.create_project("Unsaved Replacement")

        assert first.project is replacement
        assert first.active_package_path is None
        assert second.load_project(package).name == "Loaded"
    finally:
        first.shutdown()
        second.shutdown()

    _assert_package_available(package)


def test_successful_load_switch_transfers_session_ownership(tmp_path: Path) -> None:
    first_package = tmp_path / "first.nova"
    second_package = tmp_path / "second.nova"
    _seed_package(first_package, name="First")
    _seed_package(second_package, name="Second")
    service = _service()
    observer = _service()

    try:
        service.load_project(first_package)
        service.load_project(second_package)

        assert service.active_package_path == second_package.resolve()
        _assert_package_available(first_package)
        _assert_package_owned(second_package)
        assert observer.load_project(first_package).name == "First"
        with pytest.raises(ApplicationError) as caught:
            observer.load_project(second_package)
        assert caught.value.code == "PACKAGE_BUSY"
        assert observer.active_package_path == first_package.resolve()
    finally:
        service.shutdown()
        observer.shutdown()


def test_failed_load_preserves_previous_project_and_ownership(tmp_path: Path) -> None:
    current_package = tmp_path / "current.nova"
    invalid_package = tmp_path / "invalid.nova"
    _seed_package(current_package, name="Current")
    invalid_package.mkdir()
    (invalid_package / "manifest.json").write_text("not-json", encoding="utf-8")
    service = _service()
    observer = _service()

    try:
        current = service.load_project(current_package)

        with pytest.raises(ApplicationError):
            service.load_project(invalid_package)

        assert service.project is current
        assert service.active_package_path == current_package.resolve()
        _assert_package_owned(current_package)
        _assert_package_available(invalid_package)
        with pytest.raises(ApplicationError) as caught:
            observer.load_project(current_package)
        assert caught.value.code == "PACKAGE_BUSY"
    finally:
        service.shutdown()
        observer.shutdown()


def test_failed_save_as_preserves_previous_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_package = tmp_path / "current.nova"
    destination = tmp_path / "failed-save-as.nova"
    _seed_package(current_package, name="Current")
    store = JsonProjectStore()
    service = _service(store=store)
    observer = _service()
    original_save = store.save

    def fail_destination_save(*args: object, **kwargs: object) -> None:
        assert isinstance(args[1], (str, Path))
        target = Path(args[1])
        if target.resolve(strict=False) == destination.resolve(strict=False):
            raise ProjectStoreError("SAVE_FAILED", "forced Save As failure")
        original_save(*args, **kwargs)  # type: ignore[arg-type]

    try:
        current = service.load_project(current_package)
        monkeypatch.setattr(store, "save", fail_destination_save)

        with pytest.raises(ApplicationError) as caught:
            service.save_project(destination)

        assert caught.value.code == "SAVE_FAILED"
        assert service.project is current
        assert service.active_package_path == current_package.resolve()
        _assert_package_owned(current_package)
        _assert_package_available(destination)
        with pytest.raises(ApplicationError) as observer_error:
            observer.load_project(current_package)
        assert observer_error.value.code == "PACKAGE_BUSY"
    finally:
        service.shutdown()
        observer.shutdown()


def test_save_as_holds_source_until_commit_then_transfers_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_package = tmp_path / "source.nova"
    destination = tmp_path / "destination.nova"
    _seed_package(source_package, name="Source")
    store = JsonProjectStore()
    service = _service(store=store)
    save_entered = Event()
    allow_save = Event()
    original_save = store.save
    results: list[Path] = []
    errors: list[BaseException] = []

    def blocking_save(*args: object, **kwargs: object) -> None:
        assert isinstance(args[1], (str, Path))
        target = Path(args[1])
        if target.resolve(strict=False) == destination.resolve(strict=False):
            save_entered.set()
            if not allow_save.wait(timeout=5.0):
                raise TimeoutError("test did not release Save As")
        original_save(*args, **kwargs)  # type: ignore[arg-type]

    def save_as() -> None:
        try:
            results.append(service.save_project(destination))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the test thread
            errors.append(exc)

    worker = Thread(target=save_as)
    try:
        service.load_project(source_package)
        monkeypatch.setattr(store, "save", blocking_save)
        worker.start()
        assert save_entered.wait(timeout=5.0)

        # Source ownership cannot be dropped while the durable destination
        # commit is still capable of failing. The destination must also be
        # reserved for the whole write transaction.
        _assert_package_owned(source_package)
        _assert_package_owned(destination)

        allow_save.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive()
        assert not errors
        assert results == [destination]
        assert service.active_package_path == destination.resolve()
        _assert_package_available(source_package)
        _assert_package_owned(destination)
    finally:
        allow_save.set()
        if worker.ident is not None:
            worker.join(timeout=5.0)
        service.shutdown()

    _assert_package_available(source_package)
    _assert_package_available(destination)


def test_save_to_current_package_reuses_session_ownership(tmp_path: Path) -> None:
    package = tmp_path / "same-target.nova"
    _seed_package(package, name="Same Target")
    service = _service()
    observer = _service()

    try:
        current = service.load_project(package)

        assert service.save_project(package) == package
        assert service.project is current
        assert service.active_package_path == package.resolve()
        _assert_package_owned(package)
        with pytest.raises(ApplicationError) as caught:
            observer.load_project(package)
        assert caught.value.code == "PACKAGE_BUSY"
    finally:
        service.shutdown()
        observer.shutdown()


def test_store_rejects_session_created_by_another_store(tmp_path: Path) -> None:
    package = tmp_path / "foreign-session.nova"
    _seed_package(package, name="Foreign Session")
    owner = JsonProjectStore()
    other = JsonProjectStore()
    session = owner.acquire_session(package)

    try:
        with pytest.raises(ProjectStoreError) as caught:
            other.load(package, session=session)

        assert caught.value.code == "PACKAGE_SESSION_INVALID"
    finally:
        assert session.close()


def test_store_rejects_session_for_another_package(tmp_path: Path) -> None:
    covered_package = tmp_path / "covered.nova"
    other_package = tmp_path / "other.nova"
    _seed_package(covered_package, name="Covered")
    _seed_package(other_package, name="Other")
    store = JsonProjectStore()
    session = store.acquire_session(covered_package)

    try:
        with pytest.raises(ProjectStoreError) as caught:
            store.load(other_package, session=session)

        assert caught.value.code == "PACKAGE_SESSION_INVALID"
    finally:
        assert session.close()


@pytest.mark.parametrize("operation", ("load", "save"))
def test_store_rejects_closed_session(
    tmp_path: Path,
    operation: str,
) -> None:
    package = tmp_path / f"closed-{operation}.nova"
    _seed_package(package, name="Committed")
    store = JsonProjectStore()
    session = store.acquire_session(package)
    assert session.close()

    with pytest.raises(ProjectStoreError) as caught:
        if operation == "load":
            store.load(package, session=session)
        else:
            store.save(Project(name="Replacement"), package, {}, session=session)

    assert caught.value.code == "PACKAGE_SESSION_INVALID"

    loaded, _assets = store.load(package)
    assert loaded.name == "Committed"
