from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from numpy.typing import NDArray
from test_media_flow import FakeMediaReader

from nova_layer.adapters.capabilities.mock import (
    MockPropagationCapability,
    MockSegmentationCapability,
)
from nova_layer.app.job_service import ProcessingJobService
from nova_layer.app.project_controller import ProjectController
from nova_layer.domain.models import BoundingRegion, CapabilityProvenance, GuidancePoint
from nova_layer.ports.capabilities import SegmentationResult


class _MutatingSegmentation:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def predict(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        points: Sequence[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> SegmentationResult:
        del image
        points[0].x = 0.9
        assert bounding_region is not None
        bounding_region.x = 0.6
        if self.fail:
            raise RuntimeError("provider failed after mutating its prompt")
        return SegmentationResult(
            mask_reference="",
            mask=np.full((height, width), 255, dtype=np.uint8),
            confidence=0.8,
            provenance=CapabilityProvenance(
                capability="interactive_segmentation",
                adapter="mutating-test",
                adapter_version="1",
            ),
        )


def _persisted_artist_intent(controller: ProjectController) -> dict[str, object]:
    package = controller.package_path
    assert package is not None
    payload = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    return payload["sequences"][0]["shots"][0]["smart_layers"][0]["artist_intent"]


@pytest.mark.parametrize("fail", [False, True])
def test_segmentation_capability_cannot_mutate_authoritative_artist_intent(
    tmp_path: Path,
    fail: bool,
) -> None:
    controller = ProjectController(
        media_reader=FakeMediaReader(),
        segmentation=_MutatingSegmentation(fail=fail),
    )
    assert controller.create_project("Isolated prompt", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    point = GuidancePoint(x=0.2, y=0.3, polarity="positive")
    region = BoundingRegion(x=0.1, y=0.2, width=0.2, height=0.3)
    assert controller.update_artist_guidance([point], region)
    persisted_before = _persisted_artist_intent(controller)

    try:
        result = controller.generate_hypothesis()

        assert (result is None) is fail
        shot = controller.active_shot
        assert shot is not None
        intent = shot.smart_layers[0].artist_intent
        assert intent.points[0].x == 0.2
        assert intent.bounding_region is not None
        assert intent.bounding_region.x == 0.1
        persisted_after = _persisted_artist_intent(controller)
        assert persisted_after == persisted_before
        assert len(shot.smart_layers[0].frame_results) == (0 if fail else 1)
    finally:
        assert controller.shutdown()


def test_hypothesis_discards_results_after_guidance_change(tmp_path: Path, qtbot: object) -> None:
    entered, release = Event(), Event()

    class SlowSegmentation(MockSegmentationCapability):
        def predict(self, **kwargs: object) -> object:
            entered.set()
            assert release.wait(5)
            return super().predict(**kwargs)

    controller = ProjectController(media_reader=FakeMediaReader(), segmentation=SlowSegmentation())
    assert controller.create_project("Original", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    assert controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None
    )
    failures: list[str] = []
    proposals: list[int] = []
    controller.error_occurred.connect(failures.append)
    controller.hypothesis_ready.connect(lambda frame, mask, score: proposals.append(frame))
    try:
        assert controller.start_hypothesis()
        qtbot.waitUntil(entered.is_set, timeout=5000)
        shot = controller.active_shot
        assert shot is not None
        shot.smart_layers[0].artist_intent.points = [
            GuidancePoint(x=0.2, y=0.3, polarity="positive")
        ]
        release.set()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)
        assert proposals == []
        assert any("state changed during processing" in error for error in failures)
        shot = controller.active_shot
        assert shot is not None
        assert shot.smart_layers[0].frame_results == []
        package = controller.package_path
        assert package is not None
        assert list((package / "masks").glob("*.png")) == []
    finally:
        release.set()
        assert controller.shutdown()


def test_state_switches_are_rejected_while_stateful_job_runs(tmp_path: Path, qtbot: object) -> None:
    entered, release = Event(), Event()

    class SlowSegmentation(MockSegmentationCapability):
        def predict(self, **kwargs: object) -> object:
            entered.set()
            assert release.wait(5)
            return super().predict(**kwargs)

    controller = ProjectController(media_reader=FakeMediaReader(), segmentation=SlowSegmentation())
    assert controller.create_project("Original", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    assert controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None
    )
    package = controller.package_path
    project = controller.project
    shot = controller.active_shot
    decoder = controller._frame_decoder
    assert package is not None
    assert project is not None
    assert shot is not None
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)
    try:
        assert controller.start_hypothesis()
        qtbot.waitUntil(entered.is_set, timeout=5000)

        assert controller.create_project("Blocked", tmp_path) is None
        assert controller.open_project(package) is None
        assert controller.import_media(tmp_path / "replacement.mov") is None
        assert not controller.relink_media(tmp_path / "replacement.mov")
        assert controller.validate_media_link() is None
        assert not controller.restore_recovery()
        assert not controller.discard_recovery()

        assert controller.project is project
        assert controller.package_path == package
        assert controller.active_shot is shot
        assert controller._frame_decoder is decoder
        assert len(errors) == 7
        assert all("active processing job" in message for message in errors)
    finally:
        release.set()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)
        assert controller.shutdown()


def test_project_mutation_and_save_are_rejected_while_job_runs(
    tmp_path: Path,
    qtbot: object,
) -> None:
    entered, release = Event(), Event()

    class SlowSegmentation(MockSegmentationCapability):
        def predict(self, **kwargs: object) -> object:
            entered.set()
            assert release.wait(5)
            return super().predict(**kwargs)

    controller = ProjectController(media_reader=FakeMediaReader(), segmentation=SlowSegmentation())
    assert controller.create_project("Locked mutation", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    initial_point = GuidancePoint(x=0.5, y=0.5, polarity="positive")
    assert controller.update_artist_guidance([initial_point], None)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    model_before = project.model_dump(mode="json")
    manifest_before = (package / "manifest.json").read_bytes()
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)
    try:
        assert controller.start_hypothesis()
        qtbot.waitUntil(entered.is_set, timeout=5000)

        assert not controller.update_artist_guidance(
            [GuidancePoint(x=0.2, y=0.3, polarity="positive")], None
        )
        assert not controller.save_current_project()
        assert project.model_dump(mode="json") == model_before
        assert (package / "manifest.json").read_bytes() == manifest_before
        assert len(errors) == 2
        assert all("active processing job" in message for message in errors)

        release.set()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)
        shot = controller.active_shot
        assert shot is not None
        assert len(shot.smart_layers[0].frame_results) == 1
    finally:
        release.set()
        assert controller.shutdown()


def test_cancel_after_worker_completion_before_gui_delivery(qapp: object) -> None:
    service = ProcessingJobService()
    completed: list[object] = []
    cancelled: list[str] = []
    service.completed.connect(completed.append)
    service.cancelled.connect(cancelled.append)
    assert service.start("queued_result", lambda cancel, report: "must not commit")
    # Do not pump Qt events until the worker has queued completion and cancellation
    # has been requested, reproducing the delivery race deterministically.
    assert service.thread_pool.waitForDone(5000)
    assert service.cancel()
    qapp.processEvents()
    assert completed == []
    assert cancelled == ["queued_result"]
    assert not service.is_running
    assert service.shutdown()


def test_successful_propagation_does_not_report_a_missing_master_mask(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader(frame_count=5))
    assert controller.create_project("Propagation", tmp_path)
    assert controller.import_media(tmp_path / "source.mov")
    assert controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None
    )
    assert controller.generate_hypothesis()
    assert controller.accept_hypothesis()
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)
    try:
        assert controller.propagate_confirmed_identity()
        assert controller.last_propagation_diagnostics.complete
        assert errors == []
    finally:
        assert controller.shutdown()


def test_propagation_discards_results_after_guidance_change(tmp_path: Path, qtbot: object) -> None:
    entered, release = Event(), Event()

    class SlowPropagation(MockPropagationCapability):
        def propagate(self, **kwargs: object) -> object:
            entered.set()
            assert release.wait(5)
            return super().propagate(**kwargs)

    controller = ProjectController(
        media_reader=FakeMediaReader(frame_count=5),
        propagation=SlowPropagation(),
    )
    assert controller.create_project("Stale propagation", tmp_path)
    assert controller.import_media(tmp_path / "source.mov")
    assert controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None
    )
    assert controller.generate_hypothesis()
    assert controller.accept_hypothesis()
    errors: list[str] = []
    validation_events: list[object] = []
    controller.error_occurred.connect(errors.append)
    controller.validation_ready.connect(validation_events.append)
    try:
        assert controller.start_propagation()
        qtbot.waitUntil(entered.is_set, timeout=5000)
        shot = controller.active_shot
        assert shot is not None
        shot.smart_layers[0].artist_intent.points = [
            GuidancePoint(x=0.2, y=0.3, polarity="positive")
        ]
        release.set()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)

        shot = controller.active_shot
        assert shot is not None
        layer = shot.smart_layers[0]
        assert [result.direction for result in layer.frame_results] == ["master"]
        assert layer.temporal_observations == []
        assert validation_events == []
        assert any("state changed during processing" in error for error in errors)
        assert list((controller.package_path / "masks").glob("frame_*.png")) == []
    finally:
        release.set()
        assert controller.shutdown()


@pytest.mark.parametrize("late", [True, False])
def test_cancelled_render_result_cleans_staging(tmp_path, qtbot, qapp, late):
    from uuid import uuid4

    from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease
    from nova_layer.app.project_controller import SmartLayerRenderJobOutput

    controller = ProjectController()
    staging = tmp_path / "staging"
    lease = ActiveDirectoryLease.create(staging)
    (staging / "frame.png").write_bytes(b"uncommitted")
    entered, release = Event(), Event()

    def operation(cancel, report):
        entered.set()
        assert release.wait(5)
        return SmartLayerRenderJobOutput(
            uuid4(),
            uuid4(),
            1,
            1,
            staging,
            (),
            staging_lease=lease,
        )

    try:
        assert controller._jobs.start("smart_layer_render", operation)
        qtbot.waitUntil(entered.is_set, timeout=5000)
        if not late:
            assert controller.cancel_processing()
        release.set()
        assert controller._jobs.thread_pool.waitForDone(5000)
        if late:
            assert controller.cancel_processing()
        qapp.processEvents()
        assert not staging.exists()
        assert not lease.active
        assert not controller._jobs.is_running
    finally:
        release.set()
        assert controller.shutdown()


def test_export_blocks_project_switch_until_snapshot_finishes(tmp_path, qtbot, monkeypatch):
    from hashlib import sha256
    from types import SimpleNamespace

    from test_phase_10d_export_jobs import _attach_render

    import nova_layer.app.project_controller as module

    controller = ProjectController()
    assert controller.create_project("Original export", tmp_path)
    _attach_render(controller)
    package = controller.package_path
    shot = controller.active_shot
    render = shot.smart_layers[0].renders[0]
    render.checksums = {
        frame.image_reference: sha256((package / frame.image_reference).read_bytes()).hexdigest()
        for frame in render.frames
    }
    original_id = controller.project.id
    entered, release = Event(), Event()
    execute = controller._execute_smart_layer_export
    captured = []

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return execute(*args, **kwargs)

    def export(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(path=tmp_path / "output")

    monkeypatch.setattr(controller, "_execute_smart_layer_export", delayed)
    monkeypatch.setattr(module, "export_smart_layer_assets", export)
    try:
        assert controller.start_smart_layer_export(tmp_path)
        qtbot.waitUntil(entered.is_set, timeout=5000)
        assert controller.create_project("Other project", tmp_path) is None
        assert controller.project.name == "Original export"
        release.set()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)
        assert len(captured) == 1
        assert captured[0]["package_path"] == package
        assert captured[0]["project"] == {"id": str(original_id), "name": "Original export"}
        assert captured[0]["shot"]["id"] == str(shot.id)
        assert controller.create_project("Other project", tmp_path)
        assert controller.project.name == "Other project"
    finally:
        release.set()
        assert controller.shutdown()
