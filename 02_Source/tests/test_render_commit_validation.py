from uuid import uuid4

import pytest

from nova_layer.app.render_commit_validation import validate_render_commit
from nova_layer.domain.models import (
    AlphaExtractionRecipe,
    ArtistIntent,
    ExtractionPreview,
    MediaReference,
    Shot,
    SmartLayer,
)


@pytest.fixture
def candidate():
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=2))
    shot = Shot(
        media=MediaReference(relative_path="source.mov", fingerprint="test", frame_count=10,
                             frame_rate=24, width=10, height=10),
        range_start=2, range_end=4, master_frame=2, smart_layers=[layer],
    )
    return dict(
        shot=shot, layer=layer, shot_id=shot.id, layer_id=layer.id,
        layer_version=layer.version, requested_recipe=layer.alpha_extraction_recipe,
        frames=[ExtractionPreview(frame_number=n, image_reference=f"frame{n}.png",
                                  mask_reference=f"mask{n}.png") for n in range(2, 5)],
        frame_range=(2, 4),
    )


def test_valid_proposal_does_not_mutate_domain(candidate):
    before = candidate["shot"].model_dump_json()
    assert validate_render_commit(**candidate) is None
    assert candidate["shot"].model_dump_json() == before


@pytest.mark.parametrize("field, value", [
    ("shot_id", uuid4()), ("layer_id", uuid4()), ("layer_version", 999),
])
def test_changed_target_is_rejected(candidate, field, value):
    candidate[field] = value
    assert validate_render_commit(**candidate).code == "TARGET_CHANGED"


def test_detached_layer_is_rejected(candidate):
    candidate["layer"] = candidate["layer"].model_copy(deep=True)
    assert validate_render_commit(**candidate).code == "TARGET_CHANGED"


def test_explicit_second_layer_is_supported(candidate):
    candidate["shot"].smart_layers.insert(0, SmartLayer(artist_intent=ArtistIntent(master_frame=2)))
    assert validate_render_commit(**candidate) is None


def test_changed_recipe_is_rejected(candidate):
    candidate["layer"].alpha_extraction_recipe = AlphaExtractionRecipe(mode="color_affinity")
    assert validate_render_commit(**candidate).code == "RECIPE_CHANGED"


def test_changed_shot_range_is_rejected(candidate):
    candidate["shot"].range_end = 5
    assert validate_render_commit(**candidate).code == "RANGE_CHANGED"


@pytest.mark.parametrize("numbers", [[], [2, 4], [2, 3, 3], [4, 3, 2], [1, 2, 3], [3, 4, 5]])
def test_bad_frame_coverage_is_rejected(candidate, numbers):
    candidate["frames"] = [ExtractionPreview(
        frame_number=n, image_reference=f"f{i}.png", mask_reference="mask.png",
    ) for i, n in enumerate(numbers)]
    problem = validate_render_commit(**candidate)
    assert problem.code == ("EMPTY_RENDER" if not numbers else "INVALID_FRAME_COVERAGE")


@pytest.mark.parametrize("reference", ["", "../outside.png", "/outside.png", "dir/../f.png",
                                        "dir//f.png", "./f.png", "C:/f.png", "dir\\f.png",
                                        "frame3.png"])
def test_invalid_or_duplicate_staging_reference_is_rejected(candidate, reference):
    candidate["frames"][0].image_reference = reference
    assert validate_render_commit(**candidate).code == "INVALID_ASSET_REFERENCE"


def test_legacy_internal_output_keeps_ordered_partial_range_support(candidate):
    # Compatibility for older internal producers, not a public host API default.
    candidate["frame_range"] = None
    candidate["requested_recipe"] = None
    candidate["frames"] = candidate["frames"][:1]
    assert validate_render_commit(**candidate) is None


def test_bad_output_is_discarded_before_publishing(tmp_path, qapp):
    from test_alpha_recipe_persistence import make_controller

    from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease
    from nova_layer.app.project_controller import SmartLayerRenderJobOutput

    controller = make_controller(tmp_path)
    try:
        shot = controller.active_shot
        layer = shot.smart_layers[0]
        staging = tmp_path / "invalid-render-staging"
        lease = ActiveDirectoryLease.create(staging)
        output = SmartLayerRenderJobOutput(
            shot.id, layer.id, layer.version, 1, staging,
            (ExtractionPreview(frame_number=0, image_reference="../outside.png",
                               mask_reference="mask.png"),),
            staging_lease=lease, frame_range=(0, 0),
            requested_recipe=layer.alpha_extraction_recipe,
        )
        before = controller.project.model_dump_json()
        assert not controller._commit_smart_layer_render(output)
        assert controller.project.model_dump_json() == before
        assert not staging.exists()
        assert not (controller.package_path / "renders" / "v0001").exists()
    finally:
        controller.shutdown()
