from pathlib import Path
from threading import Event

import pytest
from pydantic import ValidationError
from test_media_flow import FakeMediaReader

from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.app.alpha_extraction import extraction_record, recipe_options
from nova_layer.app.project_controller import ProjectController, ProjectSaveOutcome
from nova_layer.domain.models import AlphaExtractionRecipe, SmartLayerRender


def make_controller(tmp_path):
    controller = ProjectController(media_reader=FakeMediaReader(frame_count=1))
    assert controller.create_project("Recipe", tmp_path)
    assert controller.import_media(tmp_path / "source.mov")
    assert controller.update_artist_guidance([], None) is not None
    return controller


def test_recipe_round_trip_and_project_switch(tmp_path, qapp):
    controller = make_controller(tmp_path)
    try:
        recipe = AlphaExtractionRecipe(mode="color_affinity", matting_unknown_radius=3)
        assert controller.set_alpha_extraction_recipe(recipe)
        path = controller.package_path
        assert controller.open_project(path)
        assert controller.alpha_extraction_recipe == recipe
        assert controller.alpha_extraction_mode == "color_affinity"
        assert controller.create_project("Other", tmp_path)
        assert controller.import_media(tmp_path / "other.mov")
        assert controller.update_artist_guidance([], None)
        assert controller.alpha_extraction_recipe == AlphaExtractionRecipe()
        assert controller.open_project(path)
        assert controller.alpha_extraction_recipe == recipe
    finally:
        controller.shutdown()


def test_failed_save_restores_recipe(tmp_path, qapp, monkeypatch):
    controller = make_controller(tmp_path)
    try:
        before = controller.alpha_extraction_recipe
        monkeypatch.setattr(controller, "_save_current", lambda **_: ProjectSaveOutcome(False))
        assert not controller.set_alpha_extraction_mode("color_affinity")
        assert controller.alpha_extraction_recipe == before
    finally:
        controller.shutdown()


def test_failed_recipe_save_restores_production_ready_state(tmp_path, qapp, monkeypatch):
    from nova_layer.domain.models import MaturityState

    controller = make_controller(tmp_path)
    try:
        layer = controller.active_shot.smart_layers[0]
        layer.object_identity.maturity_state = MaturityState.PRODUCTION_READY
        before_version = layer.version
        monkeypatch.setattr(controller, "_save_current", lambda **_: ProjectSaveOutcome(False))

        assert not controller.set_alpha_extraction_mode("color_affinity")
        assert layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY
        assert layer.version == before_version
        assert layer.alpha_extraction_recipe == AlphaExtractionRecipe()
    finally:
        assert controller.shutdown()


def test_recipe_change_is_blocked_during_job(tmp_path, qtbot):
    controller = make_controller(tmp_path)
    release = Event()
    try:
        assert controller._jobs.start("recipe-test", lambda *_: release.wait(5))
        assert not controller.set_alpha_extraction_recipe(
            AlphaExtractionRecipe(matting_unknown_radius=2)
        )
        assert controller.alpha_extraction_recipe.matting_unknown_radius == 8
    finally:
        release.set()
        controller.shutdown()


def test_legacy_render_recipe_remains_unknown(tmp_path, qapp):
    controller = make_controller(tmp_path)
    try:
        project = controller.project.model_dump(mode="json")
        project["schema_version"] = "1.1"
        layer = project["sequences"][0]["shots"][0]["smart_layers"][0]
        layer.pop("alpha_extraction_recipe")
        layer["renders"] = [dict(version=1, frame_start=0, frame_end=0, frames=[])]
        import json

        restored = JsonProjectStore()._load_project_json(json.dumps(project))
        restored_layer = restored.sequences[0].shots[0].smart_layers[0]
        assert restored_layer.alpha_extraction_recipe == AlphaExtractionRecipe()
        assert restored_layer.renders[0].alpha_extraction is None
        assert restored.schema_version == "1.8"
    finally:
        controller.shutdown()


def test_recipe_record_is_frozen_and_excludes_model_paths():
    recipe = AlphaExtractionRecipe(mode="neural_onnx", matting_unknown_radius=4)
    record = extraction_record(recipe, {
        "provider_id": "local.matting", "provider_version": "1.1.0",
        "algorithm": "vitmatte", "model_fingerprint": "sha256:test",
        "onnx_model": "/private/model.onnx",
    })
    render = SmartLayerRender(
        version=1, frame_start=0, frame_end=0, frames=[], alpha_extraction=record,
    )
    assert "/private" not in render.model_dump_json()
    assert render.alpha_extraction.recipe == recipe
    with pytest.raises(ValidationError):
        record.recipe.mode = "mask_refine"
    assert recipe_options(recipe)["extraction_settings"]["matting_unknown_radius"] == 4


@pytest.mark.parametrize("radius", [-1, 65])
def test_invalid_recipe_radius(radius):
    with pytest.raises(ValidationError):
        AlphaExtractionRecipe(matting_unknown_radius=radius)


def test_stale_recipe_cannot_commit_staged_render(tmp_path, qapp):
    from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease
    from nova_layer.app.project_controller import SmartLayerRenderJobOutput

    controller = make_controller(tmp_path)
    try:
        shot = controller.active_shot
        layer = shot.smart_layers[0]
        original_recipe = layer.alpha_extraction_recipe
        staging = controller.package_path / "renders" / ".staging_recipe_test"
        lease = ActiveDirectoryLease.create(staging)
        output = SmartLayerRenderJobOutput(
            shot.id, layer.id, layer.version, 1, staging, (),
            staging_lease=lease, requested_recipe=original_recipe,
        )
        # Simulate an out-of-band edit without a package save replacing staging.
        layer.alpha_extraction_recipe = AlphaExtractionRecipe(mode="color_affinity")
        assert not controller._commit_smart_layer_render(output)
        assert not layer.renders
        assert not staging.exists()
    finally:
        controller.shutdown()


def test_actual_render_records_settings_and_preserves_history(tmp_path, qtbot):
    from test_media_flow import IntermediatePropagation

    from nova_layer.domain.models import GuidancePoint, MaturityState, ValidationState

    controller = ProjectController(
        media_reader=FakeMediaReader(frame_count=5), propagation=IntermediatePropagation(),
    )
    try:
        assert controller.create_project("Rendered Recipe", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        assert controller.update_artist_guidance(
            [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None,
        )
        assert controller.generate_hypothesis()
        assert controller.accept_hypothesis()
        controller.propagate_confirmed_identity()
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(4, ValidationState.ACCEPTED)
        with qtbot.waitSignal(controller.smart_layer_render_ready, timeout=10000) as ready:
            assert controller.start_smart_layer_render()
        assert ready.args[0].alpha_extraction.algorithm == "direct_mask_rgba_v1"
        recipe = AlphaExtractionRecipe(mode="color_affinity", matting_unknown_radius=3)
        assert controller.set_alpha_extraction_recipe(recipe)
        with qtbot.waitSignal(controller.smart_layer_render_ready, timeout=10000) as ready:
            assert controller.start_smart_layer_render()
        render = ready.args[0]
        assert render.alpha_extraction.recipe == recipe
        assert render.alpha_extraction.provider_id == "local.matting"
        layer = controller.active_shot.smart_layers[0]
        assert controller.promote_to_production_ready()
        assert layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY
        promoted_version = layer.version
        assert controller.set_alpha_extraction_mode("neural_onnx")
        assert layer.object_identity.maturity_state is MaturityState.VALIDATED
        assert layer.version == promoted_version + 1
        package_path = controller.package_path
        assert controller.shutdown()
        restored = JsonProjectStore().load(package_path)
        layer = restored.sequences[0].shots[0].smart_layers[0]
        assert layer.alpha_extraction_recipe.mode == "neural_onnx"
        assert layer.renders[0].alpha_extraction.algorithm == "direct_mask_rgba_v1"
        assert layer.renders[1].alpha_extraction.recipe == recipe
    finally:
        controller.shutdown()


def test_damaged_render_cannot_be_promoted_from_controller(tmp_path, qtbot):
    from test_media_flow import IntermediatePropagation

    from nova_layer.domain.models import GuidancePoint, MaturityState, ValidationState

    controller = ProjectController(
        media_reader=FakeMediaReader(frame_count=5), propagation=IntermediatePropagation(),
    )
    try:
        assert controller.create_project("Damaged Render", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        assert controller.update_artist_guidance(
            [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None,
        )
        assert controller.generate_hypothesis()
        assert controller.accept_hypothesis()
        controller.propagate_confirmed_identity()
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(4, ValidationState.ACCEPTED)
        with qtbot.waitSignal(controller.smart_layer_render_ready, timeout=10000) as ready:
            assert controller.start_smart_layer_render()
        render = ready.args[0]
        layer = controller.active_shot.smart_layers[0]
        original_version = layer.version
        target = Path(controller.package_path) / render.frames[0].image_reference
        target.write_bytes(b"damaged render")

        with qtbot.waitSignal(controller.error_occurred) as error:
            assert not controller.promote_to_production_ready()
        assert "integrity verification" in error.args[0]
        assert layer.object_identity.maturity_state is MaturityState.VALIDATED
        assert layer.version == original_version
    finally:
        controller.shutdown()


def test_missing_model_recipe_survives_reopen(tmp_path, qapp, monkeypatch):
    import nova_layer.app.alpha_extraction as module

    monkeypatch.setattr(module, "probe_neural_matting_availability", lambda: (
        "unavailable", "MODEL_MISSING: configure the recorded model",
    ))
    controller = make_controller(tmp_path)
    try:
        assert controller.set_alpha_extraction_mode("neural_onnx")
        assert controller.open_project(controller.package_path)
        assert controller.alpha_extraction_mode == "neural_onnx"
        available, message = controller.background_removal_provider_available()
        assert not available
        assert "MODEL_MISSING" in message
    finally:
        controller.shutdown()
