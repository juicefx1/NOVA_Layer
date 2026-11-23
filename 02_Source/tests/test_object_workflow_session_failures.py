from __future__ import annotations

from pathlib import Path

import pytest

from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.project_store import (
    ProjectStoreError,
    ProjectStoreSession,
)


class _ScriptedSession:
    def __init__(self, package_path: Path, *, close_results: list[bool] | None = None) -> None:
        self._package_path = package_path.resolve(strict=False)
        self._close_results = list(close_results or [True])
        self.close_calls = 0
        self.closed = False

    @property
    def package_path(self) -> Path:
        return self._package_path

    def matches(self, package_path: Path) -> bool:
        return self._package_path == package_path.resolve(strict=False)

    def close(self) -> bool:
        self.close_calls += 1
        result = self._close_results.pop(0) if self._close_results else True
        if result:
            self.closed = True
        return result


class _ScriptedStore:
    def __init__(self, projects: dict[Path, Project]) -> None:
        self._projects = {
            path.resolve(strict=False): project.model_copy(deep=True)
            for path, project in projects.items()
        }
        self._close_results: dict[Path, list[bool]] = {}
        self._uncertain_save_targets: set[Path] = set()
        self.sessions: dict[Path, list[_ScriptedSession]] = {}

    def script_close_results(self, package_path: Path, *results: bool) -> None:
        self._close_results[package_path.resolve(strict=False)] = list(results)

    def mark_save_commit_unknown(self, package_path: Path) -> None:
        self._uncertain_save_targets.add(package_path.resolve(strict=False))

    def acquire_session(self, package_path: Path) -> ProjectStoreSession:
        canonical = package_path.resolve(strict=False)
        session = _ScriptedSession(
            canonical,
            close_results=self._close_results.get(canonical),
        )
        self.sessions.setdefault(canonical, []).append(session)
        return session

    def save(
        self,
        project: Project,
        package_path: Path,
        assets: dict[str, bytes],
        *,
        session: ProjectStoreSession | None = None,
    ) -> None:
        del assets
        canonical = package_path.resolve(strict=False)
        assert session is not None and session.matches(canonical)
        self._projects[canonical] = project.model_copy(deep=True)
        if canonical in self._uncertain_save_targets:
            raise ProjectStoreError(
                "SAVE_COMMIT_UNKNOWN",
                "the replacement is visible but durability is unknown",
            )

    def load(
        self,
        package_path: Path,
        *,
        session: ProjectStoreSession | None = None,
    ) -> tuple[Project, dict[str, bytes]]:
        canonical = package_path.resolve(strict=False)
        assert session is not None and session.matches(canonical)
        return self._projects[canonical].model_copy(deep=True), {}

    def session_for(self, package_path: Path) -> _ScriptedSession:
        return self.sessions[package_path.resolve(strict=False)][-1]


def _service(store: _ScriptedStore) -> ObjectWorkflowService:
    return ObjectWorkflowService(
        store=store,
        inference=MockCoreInferenceEngine(),
    )


def test_load_preparation_failure_releases_candidate_and_preserves_current_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_path = tmp_path / "current.nova"
    candidate_path = tmp_path / "candidate.nova"
    store = _ScriptedStore(
        {
            current_path: Project(name="Current"),
            candidate_path: Project(name="Candidate"),
        }
    )
    service = _service(store)

    try:
        current = service.load_project(current_path)

        def fail_migration(project: Project) -> None:
            del project
            raise RuntimeError("forced migration failure")

        monkeypatch.setattr(
            "nova_layer.object_workflow.application.service."
            "migrate_project_generation_history",
            fail_migration,
        )

        with pytest.raises(ApplicationError, match="forced migration failure") as caught:
            service.load_project(candidate_path)

        assert caught.value.code == "LOAD_FAILED"
        candidate_session = store.session_for(candidate_path)
        assert candidate_session.close_calls == 1
        assert candidate_session.closed
        assert service.project is current
        assert service.active_package_path == current_path.resolve(strict=False)
        assert store.session_for(current_path).close_calls == 0
    finally:
        service.shutdown()


def test_load_switch_commits_candidate_when_previous_session_release_is_unconfirmed(
    tmp_path: Path,
) -> None:
    previous_path = tmp_path / "previous.nova"
    replacement_path = tmp_path / "replacement.nova"
    store = _ScriptedStore(
        {
            previous_path: Project(name="Previous"),
            replacement_path: Project(name="Replacement"),
        }
    )
    store.script_close_results(previous_path, False, True)
    service = _service(store)

    try:
        service.load_project(previous_path)
        replacement = service.load_project(replacement_path)

        previous_session = store.session_for(previous_path)
        replacement_session = store.session_for(replacement_path)
        assert replacement.name == "Replacement"
        assert service.project is replacement
        assert service.active_package_path == replacement_path.resolve(strict=False)
        assert previous_session.close_calls == 1
        assert not previous_session.closed
        assert replacement_session.close_calls == 0

        service.shutdown()

        assert previous_session.close_calls == 2
        assert previous_session.closed
        assert replacement_session.close_calls == 1
        assert replacement_session.closed
    finally:
        service.shutdown()


def test_create_project_retires_unconfirmed_previous_session_and_becomes_unsaved(
    tmp_path: Path,
) -> None:
    previous_path = tmp_path / "previous.nova"
    store = _ScriptedStore({previous_path: Project(name="Previous")})
    store.script_close_results(previous_path, False, False, True)
    service = _service(store)

    try:
        service.load_project(previous_path)

        replacement = service.create_project("Unsaved Replacement")

        previous_session = store.session_for(previous_path)
        assert replacement.name == "Unsaved Replacement"
        assert service.project is replacement
        assert service.active_package_path is None
        assert previous_session.close_calls >= 1
        assert not previous_session.closed

        # A failed close remains tracked and is retried by later shutdown calls.
        service.shutdown()
        service.shutdown()
        assert previous_session.close_calls == 3
        assert previous_session.closed
    finally:
        service.shutdown()


def test_save_as_commit_unknown_binds_destination_and_retires_source(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.nova"
    destination_path = tmp_path / "destination.nova"
    store = _ScriptedStore({source_path: Project(name="Source")})
    store.script_close_results(source_path, False, True)
    store.mark_save_commit_unknown(destination_path)
    service = _service(store)

    try:
        source = service.load_project(source_path)

        with pytest.raises(ApplicationError) as caught:
            service.save_project(destination_path)

        assert caught.value.code == "SAVE_COMMIT_UNKNOWN"
        source_session = store.session_for(source_path)
        destination_session = store.session_for(destination_path)
        assert service.project is source
        assert service.active_package_path == destination_path.resolve(strict=False)
        assert destination_session.close_calls == 0
        assert source_session.close_calls == 1
        assert not source_session.closed

        service.shutdown()

        assert destination_session.close_calls == 1
        assert destination_session.closed
        assert source_session.close_calls == 2
        assert source_session.closed
    finally:
        service.shutdown()
