from __future__ import annotations

from nova_layer.app.render_readiness import validation_anchor_problem
from nova_layer.domain.models import (
    MaturityState,
    ReasoningDecision,
    ReasoningRecord,
    Shot,
    SmartLayer,
    SmartLayerRender,
    ValidationState,
)


class MaturityPromotionError(ValueError):
    """Raised when a Smart Layer cannot advance to production_ready."""


def production_ready_blockers(
    layer: SmartLayer, *, shot: Shot | None = None,
) -> tuple[str, ...]:
    blockers: list[str] = []
    maturity = layer.object_identity.maturity_state
    if maturity is MaturityState.PERSISTENT:
        blockers.append("Persistent Smart Layers cannot be re-promoted to production_ready.")
        return tuple(blockers)
    if maturity not in {MaturityState.VALIDATED, MaturityState.PRODUCTION_READY}:
        blockers.append("Smart Layer must be validated before production_ready promotion.")
    if shot is not None:
        if not any(item is layer for item in shot.smart_layers):
            blockers.append("Selected Smart Layer does not belong to Shot.")
        anchor_problem = validation_anchor_problem(shot, layer)
        if anchor_problem is not None:
            blockers.append(anchor_problem)
    elif not any(item.direction == "master" for item in layer.frame_results):
        blockers.append("Production readiness requires an accepted Master validation result.")
    if any(item.validation_state != ValidationState.ACCEPTED for item in layer.frame_results):
        blockers.append("Every validation-target frame must be accepted.")
    if not layer.renders:
        blockers.append("At least one Smart Layer render version is required.")
    elif current_render_for_production(layer, shot=shot) is None:
        blockers.append(
            "No complete render matches the current Smart Layer version, Shot range "
            "and alpha recipe, approved masks, and checksum metadata. "
            "Render the current range before production_ready promotion."
        )
    return tuple(blockers)


def current_render_for_production(
    layer: SmartLayer, *, shot: Shot | None = None,
) -> SmartLayerRender | None:
    """Find the latest complete render matching the current authoring state."""
    eligible_source_versions = {layer.version}
    if layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY:
        # Promotion itself increments the layer version after the render.
        eligible_source_versions.add(layer.version - 1)
    for render in sorted(layer.renders, key=lambda item: item.version, reverse=True):
        if (
            render.source_layer_version in eligible_source_versions
            and render.alpha_extraction is not None
            and render.alpha_extraction.recipe == layer.alpha_extraction_recipe
            and (
                shot is None
                or (render.frame_start, render.frame_end) == (shot.range_start, shot.range_end)
            )
            and len(render.frames) == render.frame_end - render.frame_start + 1
            and all(
                frame.frame_number == render.frame_start + index
                for index, frame in enumerate(render.frames)
            )
            and all(
                render.frame_start <= result.frame_number <= render.frame_end
                and render.frames[result.frame_number - render.frame_start].mask_reference
                == result.mask_reference
                for result in layer.frame_results
            )
            and len(render.checksums) == len(render.frames)
            and set(render.checksums) == {
                frame.image_reference for frame in render.frames
            }
        ):
            return render
    return None


def promote_to_production_ready(layer: SmartLayer, *, shot: Shot | None = None) -> SmartLayer:
    """Advance a validated Smart Layer with renders to production_ready maturity."""
    blockers = production_ready_blockers(layer, shot=shot)
    if blockers:
        raise MaturityPromotionError("; ".join(blockers))
    if layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY:
        return layer
    previous = layer.object_identity.maturity_state
    layer.object_identity.maturity_state = MaturityState.PRODUCTION_READY
    layer.version += 1
    layer.reasoning_history.append(
        ReasoningRecord(
            evidence_ids=[],
            decision=ReasoningDecision.SMART_LAYER_PROMOTED_TO_PRODUCTION_READY,
            confidence=layer.object_identity.confidence,
            previous_maturity=previous,
            resulting_maturity=MaturityState.PRODUCTION_READY,
            artist_confirmation_required=False,
        )
    )
    return layer
