from dataclasses import FrozenInstanceError
from uuid import uuid4

import pytest
from test_render_commit_validation import candidate as candidate
from test_render_readiness import ready_input as ready_input

from nova_layer.app.render_operation import (
    RenderOperationError,
    layer_frame_sources,
    prepare_render_operation,
)
from nova_layer.domain.models import LifecycleState, Project, Sequence, TemporalIdentityObservation


@pytest.fixture
def preparation(ready_input):
    layer = ready_input["layer"]
    layer.temporal_observations = [TemporalIdentityObservation(
        frame_number=n, mask_reference=f"mask{n}.png", lifecycle_state=LifecycleState.CANDIDATE,
        confidence=1, visible=True, area_ratio=0.5, provenance=layer.frame_results[0].provenance,
    ) for n in range(2, 5)]
    project = Project(name="Prepared", sequences=[Sequence(shots=[ready_input["shot"]])])
    return dict(project=project, shot_id=ready_input["shot"].id, layer_id=layer.id,
                session_key=(123, "/package.nova"), mask_exists=lambda _: True,
                provider_probe=lambda: (True, "available"))


def test_preparation_is_read_only_and_immutable(preparation):
    project = preparation["project"]
    before = project.model_dump_json()
    operation = prepare_render_operation(**preparation)
    assert project.model_dump_json() == before
    assert operation.clip.sources == ((2, "mask2.png"), (3, "mask3.png"), (4, "mask4.png"))
    operation.validate_current(project, preparation["session_key"])
    with pytest.raises(FrozenInstanceError):
        operation.layer_version = 999


@pytest.mark.parametrize("field", ["shot_id", "layer_id"])
def test_unknown_target_is_rejected(preparation, field):
    preparation[field] = uuid4()
    with pytest.raises(RenderOperationError, match="missing or ambiguous"):
        prepare_render_operation(**preparation)


def test_ambiguous_target_is_rejected(preparation):
    shot = preparation["project"].sequences[0].shots[0]
    shot.smart_layers.append(shot.smart_layers[0].model_copy(deep=True))
    with pytest.raises(RenderOperationError, match="ambiguous"):
        prepare_render_operation(**preparation)


def test_explicit_second_layer_is_selected(preparation):
    shot = preparation["project"].sequences[0].shots[0]
    shot.smart_layers.insert(0, shot.smart_layers[0].model_copy(update={"id": uuid4()}))
    assert prepare_render_operation(**preparation).layer_id == shot.smart_layers[1].id


def test_duplicate_temporal_mask_blocks_render_preparation(preparation):
    layer = preparation["project"].sequences[0].shots[0].smart_layers[0]
    layer.temporal_observations.append(
        layer.temporal_observations[0].model_copy(update={"mask_reference": "other-mask.png"})
    )
    assert [number for number, _ in layer_frame_sources(layer)].count(2) == 2

    with pytest.raises(RenderOperationError, match="exactly one ordered entry"):
        prepare_render_operation(**preparation)


def test_single_frame_preview_does_not_pick_one_of_duplicate_masks(tmp_path, qapp):
    from test_alpha_recipe_persistence import make_controller

    from nova_layer.domain.models import CapabilityProvenance, LifecycleState

    controller = make_controller(tmp_path)
    try:
        shot = controller.active_shot
        assert shot is not None and shot.smart_layers
        layer = shot.smart_layers[0]
        provenance = CapabilityProvenance(capability="test", adapter="test", adapter_version="1")
        from nova_layer.domain.models import TemporalIdentityObservation

        layer.temporal_observations = [
            TemporalIdentityObservation(
                frame_number=0, lifecycle_state=LifecycleState.CANDIDATE,
                confidence=1, visible=True, area_ratio=0.5,
                mask_reference=reference, provenance=provenance,
            )
            for reference in ("mask-a.png", "mask-b.png")
        ]
        errors: list[str] = []
        controller.error_occurred.connect(errors.append)

        assert controller.confirmed_mask_reference_for_frame(0) is None
        assert not controller.start_background_removal_preview(0)
        assert errors and "No unique confirmed mask" in errors[-1]
    finally:
        assert controller.shutdown()


@pytest.mark.parametrize("change", ["name", "range", "guidance", "validation", "recipe"])
def test_project_changes_invalidate_operation(preparation, change):
    operation = prepare_render_operation(**preparation)
    project = preparation["project"]
    shot = project.sequences[0].shots[0]
    layer = shot.smart_layers[0]
    if change == "name":
        project.name = "changed"
    elif change == "range":
        shot.range_end = 5
    elif change == "guidance":
        layer.artist_intent.correction_ids.append(uuid4())
    elif change == "validation":
        layer.frame_results.clear()
    else:
        layer.alpha_extraction_recipe = layer.alpha_extraction_recipe.model_copy(
            update={"mode": "color_affinity"},
        )
    with pytest.raises(RenderOperationError, match="state or editing session changed"):
        operation.validate_current(project, preparation["session_key"])


@pytest.mark.parametrize("session", [(124, "/package.nova"), (123, "/other.nova")])
def test_identical_project_different_session_is_rejected(preparation, session):
    operation = prepare_render_operation(**preparation)
    with pytest.raises(RenderOperationError):
        operation.validate_current(preparation["project"], session)


def test_probe_mutation_cannot_produce_valid_preparation(preparation):
    def probe():
        preparation["project"].name = "changed during probe"
        return True, "available"

    preparation["provider_probe"] = probe
    with pytest.raises(RenderOperationError):
        prepare_render_operation(**preparation)


def test_missing_model_is_not_replaced_by_fallback(preparation):
    preparation["provider_probe"] = lambda: (False, "MODEL_MISSING")
    with pytest.raises(RenderOperationError, match="MODEL_MISSING"):
        prepare_render_operation(**preparation)


@pytest.mark.parametrize("change", [None, "before", "during", "session", "cancel", "sink_error"])
def test_prepared_execution_checks_live_context_and_keeps_output_unpublished(preparation, change):
    from threading import Event

    import numpy as np
    from test_alpha_clip_service import Engine

    from nova_layer.app.render_operation import execute_prepared_alpha
    from nova_layer.app.video_extraction_service import VideoExtractionError, VideoExtractionService

    operation = prepare_render_operation(**preparation)
    project = preparation["project"]
    before = project.model_dump_json()
    engine, staged, cancel = Engine(), [], Event()
    if change == "before":
        project.name = "changed before execution"
    contexts = []

    def current_context():
        contexts.append(True)
        return project, ((999, "/other.nova") if change == "session" and staged
                         else preparation["session_key"])

    def stage(output):
        staged.append(output.frame_number)
        if change == "during":
            project.name = "changed during execution"
        if change == "cancel":
            cancel.set()
        if change == "sink_error":
            raise OSError("disk full")
        return f"frame{output.frame_number}.png"

    def execute():
        return execute_prepared_alpha(
            operation, VideoExtractionService(engine), current_context=current_context,
            read_frame=lambda _: np.zeros((2, 3, 3), np.uint8),
            read_mask=lambda _: np.full((2, 3), 255, np.uint8),
            stage_frame=stage, should_cancel=cancel.is_set, report_progress=lambda *_: None,
        )

    if change is None:
        result = execute()
        assert result.operation is operation
        assert [f.frame_number for f in result.extraction.frames] == [2, 3, 4]
        assert project.model_dump_json() == before
        assert len(contexts) == 2
    else:
        error = (OSError if change == "sink_error" else
                 VideoExtractionError if change == "cancel" else RenderOperationError)
        with pytest.raises(error):
            execute()
        if change == "before":
            assert not engine.requests and not staged
        # Staged frames may exist after failure; the transaction owner must remove them.
    assert not project.sequences[0].shots[0].smart_layers[0].renders


@pytest.mark.parametrize("mutate_project", [True, False])
def test_controller_rejects_stale_or_mismatched_prepared_output(
    tmp_path, qapp, mutate_project,
):
    from test_full_range_propagation_decode import CountingMediaReader, _confirm_shot

    from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease
    from nova_layer.app.project_controller import ProjectController, SmartLayerRenderJobOutput
    from nova_layer.domain.models import ExtractionPreview, ValidationState

    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    try:
        assert controller.create_project("Prepared", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        _confirm_shot(controller, 6)
        assert controller.propagate_confirmed_identity()
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(5, ValidationState.ACCEPTED)
        operation = controller._prepare_render_operation(check_provider=False)
        assert operation is not None
        staging = tmp_path / "prepared-staging"
        lease = ActiveDirectoryLease.create(staging)
        output = SmartLayerRenderJobOutput(
            operation.shot_id, operation.layer_id, operation.layer_version, 1, staging,
            tuple(ExtractionPreview(frame_number=n, image_reference=f"frame{n}.png",
                                    mask_reference="wrong-mask.png")
                  for n, _ in operation.clip.sources),
            staging_lease=lease, prepared_operation=operation,
            frame_range=(operation.clip.frame_start, operation.clip.frame_end),
            requested_recipe=operation.clip.recipe,
        )
        if mutate_project:
            controller.project.name = "Newer state"
        errors = []
        controller.error_occurred.connect(errors.append)
        assert not controller._commit_smart_layer_render(output)
        expected = "state or editing session changed" if mutate_project else "prepared request"
        assert any(expected in error for error in errors)
        assert not staging.exists()
        assert not controller.active_shot.smart_layers[0].renders
    finally:
        assert controller.shutdown()


@pytest.mark.parametrize("mode", ["mask_refine", "color_affinity"])
def test_execution_stale_failure_cleans_controller_staging(tmp_path, qtbot, monkeypatch, mode):
    from test_full_range_propagation_decode import CountingMediaReader, _confirm_shot

    import nova_layer.app.render_operation as module
    from nova_layer.app.project_controller import ProjectController
    from nova_layer.domain.models import ValidationState

    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    try:
        assert controller.create_project("Stale Execution", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        _confirm_shot(controller, 6)
        assert controller.propagate_confirmed_identity()
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(5, ValidationState.ACCEPTED)
        assert controller.set_alpha_extraction_mode(mode)
        original = module.extract_alpha_clip

        def mutate_after_extraction(*args, **kwargs):
            result = original(*args, **kwargs)
            controller.project.name = "Out-of-band edit"
            return result

        monkeypatch.setattr(module, "extract_alpha_clip", mutate_after_extraction)
        with qtbot.waitSignal(controller.processing_failed, timeout=10000) as failed:
            assert controller.start_smart_layer_render()
        assert "state or editing session changed" in failed.args[1]
        assert not controller.active_shot.smart_layers[0].renders
        renders_root = controller.package_path / "renders"
        assert not list(renders_root.glob(".staging_*"))
        assert not (renders_root / "v0001").exists()
    finally:
        assert controller.shutdown()
