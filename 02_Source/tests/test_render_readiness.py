import pytest
from test_render_commit_validation import candidate as candidate

from nova_layer.app.render_readiness import check_render_readiness
from nova_layer.domain.models import (
    CapabilityProvenance,
    FrameResult,
    MaturityState,
    ValidationState,
)


@pytest.fixture
def ready_input(candidate):
    layer, shot = candidate["layer"], candidate["shot"]
    shot.media.source_path = "source.mov"
    layer.object_identity.confirmed_subject_reference = "master.png"
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    layer.frame_results = [FrameResult(
        frame_number=n, direction=direction, mask_reference=f"mask{n}.png", confidence=1,
        validation_state=ValidationState.ACCEPTED,
        provenance=CapabilityProvenance(capability="test", adapter="test", adapter_version="1"),
    ) for n, direction in [(2, "backward"), (2, "master"), (4, "forward")]]
    return dict(project_available=True, package_available=True, shot=shot, layer=layer,
                sources=[(n, f"mask{n}.png") for n in range(2, 5)],
                mask_exists=lambda _: True, provider_probe=lambda: (True, "available"))


def test_ready_does_not_mutate_domain(ready_input):
    before = ready_input["shot"].model_dump_json()
    assert check_render_readiness(**ready_input).ready
    assert ready_input["shot"].model_dump_json() == before


@pytest.mark.parametrize("field, value", [("project_available", False),
                                         ("package_available", False), ("shot", None),
                                         ("layer", None), ("sources", [])])
def test_missing_input_blocks_before_provider_probe(ready_input, field, value):
    ready_input[field] = value
    ready_input["provider_probe"] = lambda: pytest.fail("provider must not run")
    assert not check_render_readiness(**ready_input).ready


@pytest.mark.parametrize("state", [ValidationState.PENDING, ValidationState.REJECTED,
                                   ValidationState.CORRECTION_REQUIRED])
def test_validation_required_even_when_maturity_says_validated(ready_input, state):
    ready_input["layer"].frame_results[0].validation_state = state
    assert not check_render_readiness(**ready_input).ready


@pytest.mark.parametrize("numbers", [[2, 4], [2, 3, 4, 4], [4, 3, 2], [1, 2, 3, 4]])
def test_incomplete_duplicate_unordered_or_extra_sources_block(ready_input, numbers):
    ready_input["sources"] = [(n, "mask.png") for n in numbers]
    assert not check_render_readiness(**ready_input).ready


def test_missing_mask_blocks_before_probe(ready_input):
    ready_input["mask_exists"] = lambda _: False
    ready_input["provider_probe"] = lambda: pytest.fail("provider must not run")
    result = check_render_readiness(**ready_input)
    assert not result.ready
    assert "Mask file missing" in result.reason


def test_provider_failure_is_preserved(ready_input):
    ready_input["provider_probe"] = lambda: (False, "MODEL_MISSING")
    result = check_render_readiness(**ready_input)
    assert not result.ready and result.reason == "MODEL_MISSING"


def test_layer_must_belong_to_shot(ready_input):
    ready_input["layer"] = ready_input["layer"].model_copy(deep=True)
    assert not check_render_readiness(**ready_input).ready


@pytest.mark.parametrize("change", ["old_start", "old_end", "old_master", "duplicate",
                                    "missing_role", "old_guidance"])
def test_three_accepted_records_are_not_enough_without_current_anchors(ready_input, change):
    layer = ready_input["layer"]
    if change == "old_start":
        layer.frame_results[0].frame_number = 1
    elif change == "old_end":
        layer.frame_results[2].frame_number = 5
    elif change == "old_master":
        layer.frame_results[1].frame_number = 3
    elif change == "duplicate":
        layer.frame_results.append(layer.frame_results[1].model_copy(deep=True))
    elif change == "missing_role":
        layer.frame_results[2].direction = "master"
    else:
        layer.artist_intent.master_frame = 3
    ready_input["provider_probe"] = lambda: pytest.fail("provider must not run")
    result = check_render_readiness(**ready_input)
    assert not result.ready
    assert "Master" in result.reason


@pytest.mark.parametrize("master", [2, 3, 4])
def test_valid_anchor_positions_including_shared_endpoint(ready_input, master):
    ready_input["shot"].master_frame = master
    ready_input["layer"].artist_intent.master_frame = master
    ready_input["layer"].frame_results[1].frame_number = master
    ready_input["layer"].frame_results[1].mask_reference = f"mask{master}.png"
    assert check_render_readiness(**ready_input).ready


@pytest.mark.parametrize("master_only", [False, True])
def test_single_frame_range_accepts_shared_master(ready_input, master_only):
    ready_input["shot"].range_end = 2
    ready_input["layer"].frame_results[2].frame_number = 2
    ready_input["layer"].frame_results[2].mask_reference = "mask2.png"
    ready_input["sources"] = [(2, "mask2.png")]
    if master_only:
        ready_input["layer"].frame_results = [ready_input["layer"].frame_results[1]]
    assert check_render_readiness(**ready_input).ready


@pytest.mark.parametrize("master, redundant_role", [(2, "backward"), (4, "forward")])
def test_master_at_endpoint_does_not_require_duplicate_record(ready_input, master, redundant_role):
    ready_input["shot"].master_frame = master
    layer = ready_input["layer"]
    layer.artist_intent.master_frame = master
    layer.frame_results[1].frame_number = master
    layer.frame_results[1].mask_reference = f"mask{master}.png"
    layer.frame_results = [item for item in layer.frame_results if item.direction != redundant_role]
    assert check_render_readiness(**ready_input).ready


@pytest.mark.parametrize("frame", [2, 4])
def test_accepted_anchor_source_mismatch_blocks_before_provider_probe(ready_input, frame):
    ready_input["sources"] = [
        (number, "wrong-mask.png" if number == frame else f"mask{number}.png")
        for number in range(2, 5)
    ]
    ready_input["provider_probe"] = lambda: pytest.fail("provider must not run")

    result = check_render_readiness(**ready_input)

    assert not result.ready
    assert "mask source differs from the accepted" in result.reason


@pytest.mark.parametrize("failure", ["rejected", "old_anchor"])
def test_direct_render_uses_validation_without_matting_probe(tmp_path, qapp, monkeypatch, failure):
    from test_full_range_propagation_decode import CountingMediaReader, _confirm_shot

    from nova_layer.app.project_controller import ProjectController

    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    try:
        assert controller.create_project("Readiness", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        _confirm_shot(controller, 6)
        assert controller.propagate_confirmed_identity()
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(5, ValidationState.ACCEPTED)
        monkeypatch.setattr(controller, "background_removal_provider_available",
                            lambda: pytest.fail("direct mask render does not require matting"))
        assert controller._render_readiness(check_provider=False).ready
        layer = controller.active_shot.smart_layers[0]
        if failure == "rejected":
            layer.frame_results[0].validation_state = ValidationState.REJECTED
        else:
            layer.frame_results[0].frame_number = 1
        assert not controller.start_smart_layer_render()
        assert not layer.renders
        assert not controller._jobs.is_running
    finally:
        assert controller.shutdown()
