from __future__ import annotations

import pytest

from nova_layer.app.maturity import (
    MaturityPromotionError,
    production_ready_blockers,
    promote_to_production_ready,
)
from nova_layer.domain.models import (
    AlphaExtractionRecipe,
    AlphaExtractionRecord,
    ArtistIntent,
    CapabilityProvenance,
    ExtractionPreview,
    FrameResult,
    GuidancePoint,
    MaturityState,
    MediaReference,
    Shot,
    SmartLayer,
    SmartLayerRender,
    ValidationState,
)


def _layer(*, maturity: MaturityState, with_frames: bool, with_render: bool) -> SmartLayer:
    provenance = CapabilityProvenance(
        capability="interactive_segmentation",
        adapter="test",
        adapter_version="1.0",
    )
    layer = SmartLayer(
        artist_intent=ArtistIntent(
            master_frame=1,
            points=[GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        )
    )
    layer.object_identity.maturity_state = maturity
    if with_frames:
        layer.frame_results = [
            FrameResult(
                frame_number=0,
                direction="backward",
                mask_reference="masks/0.png",
                confidence=0.9,
                validation_state=ValidationState.ACCEPTED,
                provenance=provenance,
            ),
            FrameResult(
                frame_number=1,
                direction="master",
                mask_reference="masks/1.png",
                confidence=0.95,
                validation_state=ValidationState.ACCEPTED,
                provenance=provenance,
            ),
            FrameResult(
                frame_number=2,
                direction="forward",
                mask_reference="masks/2.png",
                confidence=0.9,
                validation_state=ValidationState.ACCEPTED,
                provenance=provenance,
            ),
        ]
    if with_render:
        layer.renders = [
            SmartLayerRender(
                version=1,
                frame_start=0,
                frame_end=2,
                alpha_extraction=AlphaExtractionRecord(
                    recipe=layer.alpha_extraction_recipe, algorithm="direct_mask_rgba_v1",
                    provider_id="nova.compose_rgba", provider_version="1",
                ),
                frames=[
                    ExtractionPreview(
                        frame_number=number,
                        image_reference=f"renders/v0001/frame_{number:06d}.png",
                        mask_reference=f"masks/{number}.png",
                    )
                    for number in range(3)
                ],
                checksums={
                    f"renders/v0001/frame_{number:06d}.png": "0" * 64
                    for number in range(3)
                },
            )
        ]
    return layer


def test_production_ready_requires_validated_frames_and_render() -> None:
    layer = _layer(maturity=MaturityState.CONFIRMED, with_frames=True, with_render=True)
    assert production_ready_blockers(layer)
    with pytest.raises(MaturityPromotionError, match="validated"):
        promote_to_production_ready(layer)


def test_promote_to_production_ready_records_reasoning() -> None:
    layer = _layer(maturity=MaturityState.VALIDATED, with_frames=True, with_render=True)
    promote_to_production_ready(layer)
    assert layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY
    assert layer.version == 2
    assert layer.reasoning_history[-1].decision == "smart_layer_promoted_to_production_ready"
    assert production_ready_blockers(layer) == ()


@pytest.mark.parametrize("frame_count", [1, 2])
def test_short_shot_with_required_anchors_and_render_can_promote(frame_count: int) -> None:
    layer = _layer(maturity=MaturityState.VALIDATED, with_frames=True, with_render=True)
    layer.frame_results = [item for item in layer.frame_results if item.direction != "forward"]
    if frame_count == 1:
        master = next(item for item in layer.frame_results if item.direction == "master")
        master.frame_number = 0
        layer.frame_results = [master]
        layer.artist_intent.master_frame = 0
        layer.renders[0].frames[0].mask_reference = master.mask_reference
    layer.renders[0].frame_end = frame_count - 1
    layer.renders[0].frames = layer.renders[0].frames[:frame_count]
    layer.renders[0].checksums = {
        frame.image_reference: layer.renders[0].checksums[frame.image_reference]
        for frame in layer.renders[0].frames
    }
    shot = Shot(
        media=MediaReference(
            relative_path="source.mov", fingerprint="test", frame_count=frame_count,
            frame_rate=24, width=10, height=10,
        ),
        range_start=0, range_end=frame_count - 1,
        master_frame=frame_count - 1, smart_layers=[layer],
    )

    assert production_ready_blockers(layer, shot=shot) == ()
    promote_to_production_ready(layer, shot=shot)
    assert layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY


def test_stale_anchor_blocks_production_promotion_even_with_validated_maturity() -> None:
    layer = _layer(maturity=MaturityState.VALIDATED, with_frames=True, with_render=True)
    shot = Shot(
        media=MediaReference(
            relative_path="source.mov", fingerprint="test", frame_count=4,
            frame_rate=24, width=10, height=10,
        ),
        range_start=0, range_end=3, master_frame=1, smart_layers=[layer],
    )

    assert any(
        "current Start/Master/End" in item
        for item in production_ready_blockers(layer, shot=shot)
    )
    with pytest.raises(MaturityPromotionError, match="current Start/Master/End"):
        promote_to_production_ready(layer, shot=shot)


def test_detached_layer_cannot_be_promoted_with_another_shot() -> None:
    layer = _layer(maturity=MaturityState.VALIDATED, with_frames=True, with_render=True)
    shot = Shot(
        media=MediaReference(
            relative_path="source.mov", fingerprint="test", frame_count=3,
            frame_rate=24, width=10, height=10,
        ),
        range_start=0, range_end=2, master_frame=1,
    )

    assert "Selected Smart Layer does not belong to Shot." in production_ready_blockers(
        layer, shot=shot,
    )
    with pytest.raises(MaturityPromotionError, match="does not belong to Shot"):
        promote_to_production_ready(layer, shot=shot)
    assert layer.object_identity.maturity_state is MaturityState.VALIDATED


@pytest.mark.parametrize(
    "stale", [
        "range", "version", "recipe", "unknown_recipe", "missing_frame", "missing_checksum",
        "wrong_anchor_mask",
    ],
)
def test_historical_render_cannot_promote_current_smart_layer(stale: str) -> None:
    layer = _layer(maturity=MaturityState.VALIDATED, with_frames=True, with_render=True)
    shot = Shot(
        media=MediaReference(
            relative_path="source.mov", fingerprint="test", frame_count=3,
            frame_rate=24, width=10, height=10,
        ),
        range_start=0, range_end=2, master_frame=1, smart_layers=[layer],
    )
    if stale == "range":
        layer.renders[0].frame_end = 1
    elif stale == "version":
        layer.version += 1
    elif stale == "recipe":
        layer.alpha_extraction_recipe = AlphaExtractionRecipe(mode="color_affinity")
    elif stale == "missing_frame":
        layer.renders[0].frames.pop()
    elif stale == "missing_checksum":
        layer.renders[0].checksums.pop(next(iter(layer.renders[0].checksums)))
    elif stale == "wrong_anchor_mask":
        layer.renders[0].frames[1].mask_reference = "masks/old-master.png"
    else:
        layer.renders[0].alpha_extraction = None

    assert any(
        "No complete render matches" in item
        for item in production_ready_blockers(layer, shot=shot)
    )
    with pytest.raises(MaturityPromotionError, match="No complete render matches"):
        promote_to_production_ready(layer, shot=shot)


def test_promoted_layer_reports_out_of_band_recipe_change() -> None:
    layer = _layer(maturity=MaturityState.VALIDATED, with_frames=True, with_render=True)
    promote_to_production_ready(layer)
    assert production_ready_blockers(layer) == ()

    layer.alpha_extraction_recipe = AlphaExtractionRecipe(mode="color_affinity")

    assert any("No complete render matches" in item for item in production_ready_blockers(layer))
    with pytest.raises(MaturityPromotionError, match="No complete render matches"):
        promote_to_production_ready(layer)
