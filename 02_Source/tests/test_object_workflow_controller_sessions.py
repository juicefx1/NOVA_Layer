from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import nova_layer.object_workflow.adapters.json_project_store as json_store_module
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageBusyError,
    ProjectPackageLease,
)
from nova_layer.app.object_workflow_controller import ObjectWorkflowController
from nova_layer.object_workflow.adapters.image_codec import write_rgba_png
from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.adapters.mock_precision_extraction import (
    MockPrecisionExtractionEngine,
)
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.application.workspace_manager import WorkspaceManager
from nova_layer.object_workflow.domain.models import Project, SourceImage, WorkflowState
from nova_layer.object_workflow.ports.project_store import (
    ProjectStoreError,
    ProjectStoreSession,
)


def _service(*, store: JsonProjectStore | None = None) -> ObjectWorkflowService:
    return ObjectWorkflowService(
        store=store or JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
    )


def _workspace(path: Path) -> WorkspaceManager:
    workspace = WorkspaceManager(path)
    workspace.load()
    return workspace


def _controller(
    service: ObjectWorkflowService,
    workspace: WorkspaceManager,
    root: Path,
) -> ObjectWorkflowController:
    return ObjectWorkflowController(
        service,
        workspace=workspace,
        plugins_root=root / "no_plugins",
        enable_plugins=False,
        enable_batch=False,
    )


def _seed_package(package_path: Path, *, name: str) -> None:
    JsonProjectStore().save(Project(name=name), package_path, {})


def _seed_package_with_malformed_active_source(package_path: Path) -> None:
    relative_path = "assets/source/malformed.png"
    malformed_bytes = b"this is not a PNG"
    source = SourceImage(
        original_filename="malformed.png",
        relative_asset_path=relative_path,
        media_type="image/png",
        width=1,
        height=1,
        byte_size=len(malformed_bytes),
        content_fingerprint=hashlib.sha256(malformed_bytes).hexdigest(),
    )
    project = Project(
        name="Malformed Source",
        workflow_state=WorkflowState.SOURCE_READY,
        source_images=[source],
        active_source_image_id=source.id,
    )
    JsonProjectStore().save(project, package_path, {relative_path: malformed_bytes})


def _seed_package_with_malformed_active_output(
    package_path: Path,
    *,
    asset_kind: str,
) -> None:
    source_path = package_path.with_name(f"{package_path.stem}-source.png")
    write_rgba_png(
        source_path,
        2,
        2,
        bytes((80, 120, 160, 255)) * 4,
    )
    producer = ObjectWorkflowService(
        store=JsonProjectStore(),
        inference=MockCoreInferenceEngine(),
        extraction=MockPrecisionExtractionEngine(),
    )
    try:
        producer.create_project(f"Malformed {asset_kind}")
        producer.load_source(source_path)
        producer.create_artist_intent(
            {
                "schema": "nova.intent.guidance.v1",
                "payload": {
                    "signals": [
                        {"type": "positive_point", "x": 0.5, "y": 0.5},
                    ]
                },
            }
        )
        candidate_set = producer.generate_candidates()
        hypothesis = producer.select_candidate(candidate_set.candidates[0].id)
        if asset_kind == "mask":
            relative_path = hypothesis.mask_relative_path
        elif asset_kind == "extraction":
            producer.confirm_hypothesis()
            relative_path = producer.generate_extraction().relative_asset_path
        else:  # pragma: no cover - constrained by the parametrized tests below
            raise AssertionError(f"unsupported asset kind: {asset_kind}")
        producer.save_project(package_path)
    finally:
        producer.shutdown()

    package_path.joinpath(relative_path).write_bytes(
        f"this is not a valid {asset_kind} PNG".encode()
    )


def test_restore_active_project_reports_busy_and_preserves_workspace_reference(
    tmp_path: Path,
) -> None:
    package = tmp_path / "busy-active.nova"
    _seed_package(package, name="Busy Active")
    owner = _service()
    contender = _service()
    workspace = _workspace(tmp_path / "workspace.json")
    workspace.set_active_project(package)
    controller = _controller(contender, workspace, tmp_path)
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    try:
        owner.load_project(package)

        assert controller.restore_active_project() is False

        assert workspace.active_project() == str(package)
        assert str(package) in workspace.recent_projects()
        assert contender.project is None
        assert errors and errors[-1].startswith("PACKAGE_BUSY:")
    finally:
        controller.shutdown()
        owner.shutdown()


def test_reopen_last_project_reports_busy_instead_of_false_success(tmp_path: Path) -> None:
    package = tmp_path / "busy-recent.nova"
    _seed_package(package, name="Busy Recent")
    owner = _service()
    contender = _service()
    workspace = _workspace(tmp_path / "workspace.json")
    workspace.record_recent_project(package)
    controller = _controller(contender, workspace, tmp_path)
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    try:
        owner.load_project(package)

        assert controller.reopen_last_project() is False

        assert workspace.active_project() is None
        assert workspace.recent_projects() == [str(package)]
        assert contender.project is None
        assert errors and errors[-1].startswith("PACKAGE_BUSY:")
    finally:
        controller.shutdown()
        owner.shutdown()


@pytest.mark.parametrize("entrypoint", ("active", "recent"))
def test_workspace_restore_recovers_backup_when_canonical_is_missing(
    tmp_path: Path,
    entrypoint: str,
) -> None:
    package = tmp_path / "interrupted.nova"
    backup = package.with_name(f"{package.name}.backup")
    _seed_package(package, name="Recovered Project")
    package.rename(backup)
    service = _service()
    workspace = _workspace(tmp_path / "workspace.json")
    if entrypoint == "active":
        workspace.set_active_project(package)
    else:
        workspace.record_recent_project(package)
    controller = _controller(service, workspace, tmp_path)

    try:
        restored = (
            controller.restore_active_project()
            if entrypoint == "active"
            else controller.reopen_last_project()
        )

        assert restored is True
        assert service.project is not None
        assert service.project.name == "Recovered Project"
        assert service.active_package_path == package.resolve(strict=False)
        assert workspace.active_project() == str(package.resolve(strict=False))
        assert package.is_dir()
        assert not backup.exists()
    finally:
        controller.shutdown()


@pytest.mark.parametrize("entrypoint", ("active", "recent"))
def test_workspace_restore_recovery_unknown_keeps_reference_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
) -> None:
    package = tmp_path / "uncertain-startup.nova"
    backup = package.with_name(f"{package.name}.backup")
    _seed_package(package, name="Retry Recovery")
    package.rename(backup)
    service = _service()
    workspace = _workspace(tmp_path / "workspace.json")
    if entrypoint == "active":
        workspace.set_active_project(package)
    else:
        workspace.record_recent_project(package)
    controller = _controller(service, workspace, tmp_path)
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)
    real_barrier = json_store_module.directory_descriptor_durability_barrier
    injected = False

    def fail_first_publish_barrier(descriptor: int, display_path: Path) -> None:
        nonlocal injected
        if (
            not injected
            and Path(display_path) == package.parent
            and package.is_dir()
            and not backup.exists()
        ):
            injected = True
            raise OSError("simulated startup recovery uncertainty")
        real_barrier(descriptor, display_path)

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_first_publish_barrier,
    )

    try:
        restored = (
            controller.restore_active_project()
            if entrypoint == "active"
            else controller.reopen_last_project()
        )

        assert restored is False
        assert injected
        assert service.project is None
        expected_active = str(package) if entrypoint == "active" else None
        assert workspace.active_project() == expected_active
        assert str(package) in workspace.recent_projects()
        assert errors and errors[-1].startswith("RECOVERY_PUBLISH_UNKNOWN:")

        monkeypatch.setattr(
            json_store_module,
            "directory_descriptor_durability_barrier",
            real_barrier,
        )
        restored = (
            controller.restore_active_project()
            if entrypoint == "active"
            else controller.reopen_last_project()
        )

        assert restored is True
        assert service.project is not None
        assert service.project.name == "Retry Recovery"
        assert service.active_package_path == package.resolve(strict=False)
        assert workspace.active_project() == str(package.resolve(strict=False))
    finally:
        controller.shutdown()


def test_create_unsaved_project_clears_previous_workspace_active_project(
    tmp_path: Path,
) -> None:
    package = tmp_path / "previous.nova"
    _seed_package(package, name="Previous")
    service = _service()
    workspace = _workspace(tmp_path / "workspace.json")
    controller = _controller(service, workspace, tmp_path)
    observer = _service()

    try:
        assert controller.load_project(package) is True
        assert workspace.active_project() == str(package)

        controller.create_project("Unsaved Replacement")

        assert workspace.active_project() is None
        assert service.active_package_path is None
        assert service.project is not None
        assert service.project.name == "Unsaved Replacement"
        assert observer.load_project(package).name == "Previous"
    finally:
        controller.shutdown()
        observer.shutdown()


def test_save_commit_unknown_syncs_workspace_to_service_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.nova"
    destination = tmp_path / "uncertain-destination.nova"
    _seed_package(source, name="Source")
    store = JsonProjectStore()
    service = _service(store=store)
    workspace = _workspace(tmp_path / "workspace.json")
    controller = _controller(service, workspace, tmp_path)
    original_save = store.save
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    def save_then_report_unknown(
        project: Project,
        package_path: Path,
        assets: dict[str, bytes],
        *,
        session: ProjectStoreSession | None = None,
    ) -> None:
        original_save(project, package_path, assets, session=session)
        if package_path.resolve(strict=False) == destination.resolve(strict=False):
            raise ProjectStoreError(
                "SAVE_COMMIT_UNKNOWN",
                "replacement is visible but durability confirmation failed",
            )

    try:
        assert controller.load_project(source) is True
        monkeypatch.setattr(store, "save", save_then_report_unknown)

        controller.save_project(destination)

        canonical_destination = destination.resolve(strict=False)
        assert service.active_package_path == canonical_destination
        assert workspace.active_project() == str(canonical_destination)
        assert destination.joinpath("manifest.json").is_file()
        assert errors and errors[-1].startswith("SAVE_COMMIT_UNKNOWN:")
    finally:
        controller.shutdown()


def test_recovery_publish_unknown_preserves_controller_source_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "recovery-source.nova"
    destination = tmp_path / "uncertain-recovery.nova"
    _seed_package(source, name="Recovery Source")
    store = JsonProjectStore()
    service = _service(store=store)
    workspace = _workspace(tmp_path / "workspace.json")
    controller = _controller(service, workspace, tmp_path)
    original_save = store.save
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    def report_recovery_unknown(
        project: Project,
        package_path: Path,
        assets: dict[str, bytes],
        *,
        session: ProjectStoreSession | None = None,
    ) -> None:
        if package_path.resolve(strict=False) == destination.resolve(strict=False):
            raise ProjectStoreError(
                "RECOVERY_PUBLISH_UNKNOWN",
                "recovered package publication is not confirmed",
            )
        original_save(project, package_path, assets, session=session)

    try:
        assert controller.load_project(source) is True
        monkeypatch.setattr(store, "save", report_recovery_unknown)

        controller.save_project(destination)

        canonical_source = source.resolve(strict=False)
        assert service.active_package_path == canonical_source
        assert workspace.active_project() == str(canonical_source)
        assert not destination.exists()
        assert errors and errors[-1].startswith("RECOVERY_PUBLISH_UNKNOWN:")
    finally:
        controller.shutdown()


def test_malformed_active_source_load_preserves_prior_controller_session(
    tmp_path: Path,
) -> None:
    prior_package = tmp_path / "prior.nova"
    malformed_package = tmp_path / "malformed.nova"
    _seed_package(prior_package, name="Prior")
    _seed_package_with_malformed_active_source(malformed_package)
    service = _service()
    workspace = _workspace(tmp_path / "workspace.json")
    controller = _controller(service, workspace, tmp_path)
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    try:
        assert controller.load_project(prior_package) is True
        prior_project = service.project
        assert prior_project is not None

        assert controller.load_project(malformed_package) is False

        # Decoding the active visualization is part of preparing a usable
        # controller project. Its failure must not publish the candidate or
        # release the previously usable package session.
        assert errors and errors[-1].startswith("IMAGE_DECODE_FAILED:")
        assert (
            service.project is prior_project,
            service.active_package_path,
            workspace.active_project(),
        ) == (
            True,
            prior_package.resolve(strict=False),
            str(prior_package),
        )
    finally:
        controller.shutdown()


@pytest.mark.parametrize("asset_kind", ("mask", "extraction"))
def test_malformed_active_output_load_preserves_prior_controller_session(
    tmp_path: Path,
    asset_kind: str,
) -> None:
    prior_package = tmp_path / "prior-output.nova"
    malformed_package = tmp_path / f"malformed-{asset_kind}.nova"
    _seed_package(prior_package, name="Prior Output")
    _seed_package_with_malformed_active_output(
        malformed_package,
        asset_kind=asset_kind,
    )
    service = _service()
    workspace = _workspace(tmp_path / "output-workspace.json")
    controller = _controller(service, workspace, tmp_path)
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    try:
        assert controller.load_project(prior_package) is True
        prior_project = service.project
        assert prior_project is not None

        assert controller.load_project(malformed_package) is False

        assert errors and errors[-1].startswith("IMAGE_DECODE_FAILED:")
        assert service.project is prior_project
        assert service.active_package_path == prior_package.resolve(strict=False)
        assert workspace.active_project() == str(prior_package)

        # The rejected candidate must not retain its package lease; the prior
        # package remains protected by the still-active controller session.
        candidate_lease = ProjectPackageLease.acquire(malformed_package)
        assert candidate_lease.release()
        try:
            unexpected_prior_lease = ProjectPackageLease.acquire(prior_package)
        except ProjectPackageBusyError:
            pass
        else:
            unexpected_prior_lease.release()
            pytest.fail("prior project session was released after rejected load")
    finally:
        controller.shutdown()


@pytest.mark.parametrize("operation", ("save", "load"))
def test_controller_records_canonical_package_path_through_symlinked_parent(
    tmp_path: Path,
    operation: str,
) -> None:
    canonical_parent = tmp_path / "canonical"
    canonical_parent.mkdir()
    alias_parent = tmp_path / "alias"
    try:
        alias_parent.symlink_to(canonical_parent, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    canonical_package = canonical_parent / f"{operation}.nova"
    aliased_package = alias_parent / f"{operation}.nova"
    if operation == "load":
        _seed_package(canonical_package, name="Aliased Load")

    service = _service()
    workspace = _workspace(tmp_path / f"{operation}-workspace.json")
    controller = _controller(service, workspace, tmp_path)

    try:
        if operation == "save":
            controller.create_project("Aliased Save")
            controller.save_project(aliased_package)
        else:
            assert controller.load_project(aliased_package) is True

        expected = canonical_package.resolve(strict=False)
        assert service.active_package_path == expected
        assert workspace.active_project() == str(expected)
        assert workspace.recent_projects()[0] == str(expected)
    finally:
        controller.shutdown()
