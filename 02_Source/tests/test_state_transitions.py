from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from nova_layer.app.render_operation import layer_frame_sources
from nova_layer.domain.models import (
    ArtistIntent,
    CapabilityProvenance,
    EvidenceRecord,
    ExtractionPreview,
    FrameResult,
    LifecycleState,
    MaturityState,
    ReasoningDecision,
    ReasoningRecord,
    SmartLayer,
    SmartLayerRender,
    TemporalIdentityObservation,
    ValidationState,
)
from nova_layer.domain.state_transitions import (
    apply_frame_correction_transition,
    complete_validation,
    confirm_hypothesis,
    invalidate_for_master_change,
    invalidate_for_media_change,
    invalidate_for_range_change,
    mark_hypothesis_candidate,
    record_validation_decision,
    refresh_temporal_lifecycle,
    reject_hypothesis,
    set_identity_lifecycle_from_observations,
    update_frame_confidence_state,
)


def _provenance() -> CapabilityProvenance:
    return CapabilityProvenance(
        capability="interactive_segmentation",
        adapter="test",
        adapter_version="1",
    )


def _master_result(frame_number: int, *, accepted: bool = False) -> FrameResult:
    return FrameResult(
        frame_number=frame_number,
        direction="master",
        mask_reference=f"masks/master_{frame_number:06d}.png",
        confidence=0.9,
        validation_state=(
            ValidationState.ACCEPTED if accepted else ValidationState.PENDING
        ),
        evidence_ids=[uuid4()],
        provenance=_provenance(),
    )


def _observation(
    frame_number: int,
    *,
    confidence: float,
    visible: bool = True,
) -> TemporalIdentityObservation:
    return TemporalIdentityObservation(
        frame_number=frame_number,
        lifecycle_state=LifecycleState.TRACKED,
        confidence=confidence,
        visible=visible,
        area_ratio=1.0,
        provenance=_provenance(),
    )


def test_master_change_invalidates_active_identity_but_preserves_history() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    layer.object_identity.lifecycle_state = LifecycleState.TRACKED
    layer.object_identity.confirmed_subject_reference = "masks/master_000004.png"
    layer.object_identity.confidence = 0.9
    layer.frame_results.append(_master_result(4, accepted=True))
    evidence = EvidenceRecord(
        source_type="artist",
        frame_number=4,
        payload_reference="masks/master_000004.png",
        confidence=1.0,
    )
    render = SmartLayerRender(version=1, frame_start=0, frame_end=8, frames=[])
    layer.evidence_history.append(evidence)
    layer.renders.append(render)
    layer.extraction_previews.append(
        ExtractionPreview(
            frame_number=4,
            image_reference="renders/preview.png",
            mask_reference="masks/master_000004.png",
        )
    )

    reasoning = invalidate_for_master_change(layer, master_frame=6)

    assert layer.artist_intent.master_frame == 6
    assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
    assert layer.object_identity.lifecycle_state is LifecycleState.CANDIDATE
    assert layer.object_identity.confirmed_subject_reference is None
    assert layer.object_identity.confidence == 0.0
    assert layer.frame_results == []
    assert layer.extraction_previews == []
    assert layer.evidence_history == [evidence]
    assert layer.renders == [render]
    assert reasoning is layer.reasoning_history[-1]
    assert reasoning.previous_maturity is MaturityState.VALIDATED
    assert (
        reasoning.decision
        is ReasoningDecision.MASTER_FRAME_CHANGED_REQUIRES_NEW_HYPOTHESIS
    )


def test_media_change_revokes_current_approval_but_keeps_history() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.maturity_state = MaturityState.PRODUCTION_READY
    layer.object_identity.lifecycle_state = LifecycleState.TRACKED
    layer.object_identity.confirmed_subject_reference = "masks/master_000004.png"
    layer.frame_results.append(_master_result(4, accepted=True))
    layer.temporal_observations.append(_observation(4, confidence=0.9))
    layer.extraction_previews.append(
        ExtractionPreview(
            frame_number=4,
            image_reference="previews/master.png",
            mask_reference="masks/master_000004.png",
        )
    )
    evidence = EvidenceRecord(
        source_type="artist", frame_number=4,
        payload_reference="masks/master_000004.png", confidence=1.0,
    )
    render = SmartLayerRender(version=1, frame_start=0, frame_end=8, frames=[])
    layer.evidence_history.append(evidence)
    layer.renders.append(render)
    layer.artist_intent.correction_ids.append(evidence.id)
    original_version = layer.version

    reasoning = invalidate_for_media_change(layer)

    assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
    assert layer.object_identity.lifecycle_state is LifecycleState.CANDIDATE
    assert layer.object_identity.confirmed_subject_reference is None
    assert layer.frame_results == []
    assert layer.temporal_observations == []
    assert layer.extraction_previews == []
    assert layer.artist_intent.correction_ids == []
    assert layer.evidence_history == [evidence]
    assert layer.renders == [render]
    assert layer.version == original_version + 1
    assert reasoning is layer.reasoning_history[-1]
    assert reasoning.decision is ReasoningDecision.MEDIA_CHANGED_REQUIRES_NEW_HYPOTHESIS
    assert reasoning.artist_confirmation_required


def test_range_change_keeps_only_the_accepted_master() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    layer.object_identity.lifecycle_state = LifecycleState.TRACKED
    layer.object_identity.confirmed_subject_reference = "masks/master_000004.png"
    master = _master_result(4, accepted=True)
    propagated = FrameResult(
        frame_number=5,
        direction="forward",
        mask_reference="masks/frame_000005.png",
        confidence=0.8,
        provenance=_provenance(),
    )
    layer.frame_results = [master, propagated]

    reasoning = invalidate_for_range_change(layer, master_frame=4)

    assert reasoning is layer.reasoning_history[-1]
    assert layer.frame_results == [master]
    assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    assert layer.object_identity.lifecycle_state is LifecycleState.CONFIRMED
    assert reasoning.previous_maturity is MaturityState.VALIDATED
    assert reasoning.decision == "shot_range_changed_requires_repropagation"


def test_range_change_without_confirmed_identity_is_a_noop() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    frame_result = _master_result(4)
    layer.frame_results.append(frame_result)

    assert invalidate_for_range_change(layer, master_frame=4) is None
    assert layer.frame_results == [frame_result]
    assert layer.reasoning_history == []


def test_hypothesis_candidate_and_confirmation_update_coupled_fields() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    frame_result = _master_result(4)

    mark_hypothesis_candidate(layer, confidence=frame_result.confidence)
    reasoning = confirm_hypothesis(layer, frame_result=frame_result)

    assert frame_result.validation_state is ValidationState.ACCEPTED
    assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    assert layer.object_identity.lifecycle_state is LifecycleState.CONFIRMED
    assert (
        layer.object_identity.confirmed_subject_reference
        == frame_result.mask_reference
    )
    assert layer.object_identity.confidence == frame_result.confidence
    assert reasoning is layer.reasoning_history[-1]
    assert reasoning.previous_maturity is MaturityState.HYPOTHESIS
    assert reasoning.decision == "artist_accepted_object_hypothesis"


def test_rejecting_confirmed_hypothesis_revokes_inconsistent_identity() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    frame_result = _master_result(4)
    mark_hypothesis_candidate(layer, confidence=frame_result.confidence)
    confirm_hypothesis(layer, frame_result=frame_result)

    reasoning = reject_hypothesis(layer, frame_result=frame_result)

    assert frame_result.validation_state is ValidationState.REJECTED
    assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
    assert layer.object_identity.lifecycle_state is LifecycleState.CANDIDATE
    assert layer.object_identity.confirmed_subject_reference is None
    assert reasoning.previous_maturity is MaturityState.CONFIRMED
    assert reasoning.resulting_maturity is MaturityState.HYPOTHESIS
    assert reasoning.artist_confirmation_required


def test_validation_decision_and_completion_share_one_reasoning_record() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.maturity_state = MaturityState.CONFIRMED
    frame_result = _master_result(4)

    reasoning = record_validation_decision(
        layer,
        frame_result=frame_result,
        state=ValidationState.ACCEPTED,
    )
    complete_validation(layer, reasoning=reasoning)

    assert frame_result.validation_state is ValidationState.ACCEPTED
    assert layer.object_identity.maturity_state is MaturityState.VALIDATED
    assert reasoning is layer.reasoning_history[-1]
    assert reasoning.previous_maturity is MaturityState.CONFIRMED
    assert reasoning.resulting_maturity is MaturityState.VALIDATED
    assert not reasoning.artist_confirmation_required


def test_correction_request_revokes_validated_state_and_active_previews() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    frame_result = _master_result(4, accepted=True)
    render = SmartLayerRender(version=1, frame_start=0, frame_end=8, frames=[])
    layer.renders.append(render)
    layer.extraction_previews.append(
        ExtractionPreview(
            frame_number=4,
            image_reference="previews/frame_000004.png",
            mask_reference=frame_result.mask_reference,
        )
    )

    reasoning = record_validation_decision(
        layer,
        frame_result=frame_result,
        state=ValidationState.CORRECTION_REQUIRED,
    )

    assert frame_result.validation_state is ValidationState.CORRECTION_REQUIRED
    assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    assert layer.extraction_previews == []
    assert layer.renders == [render]
    assert reasoning.previous_maturity is MaturityState.VALIDATED
    assert reasoning.resulting_maturity is MaturityState.CONFIRMED
    assert reasoning.artist_confirmation_required


def test_frame_correction_downgrades_maturity_and_records_evidence() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    frame_result = _master_result(4, accepted=True)
    layer.temporal_observations = [
        TemporalIdentityObservation(
            frame_number=number, lifecycle_state=LifecycleState.CONFIRMED,
            confidence=0.9, visible=True, area_ratio=0.5,
            mask_reference=f"masks/old_{number}.png", provenance=_provenance(),
        )
        for number in (3, 4)
    ]
    layer.extraction_previews = [
        ExtractionPreview(
            frame_number=number, image_reference=f"previews/{number}.png",
            mask_reference=f"masks/old_{number}.png",
        )
        for number in (3, 4)
    ]
    historical_render = SmartLayerRender(version=1, frame_start=3, frame_end=4, frames=[])
    layer.renders.append(historical_render)
    artist_evidence = EvidenceRecord(
        source_type="artist",
        frame_number=4,
        payload_reference="masks/correction_000004.png",
        confidence=1.0,
    )
    capability_evidence = EvidenceRecord(
        source_type="capability",
        frame_number=4,
        payload_reference="masks/correction_000004.png",
        confidence=0.75,
        provenance=_provenance(),
    )

    reasoning = apply_frame_correction_transition(
        layer,
        frame_result=frame_result,
        mask_reference="masks/correction_000004.png",
        confidence=0.75,
        provenance=_provenance(),
        artist_evidence=artist_evidence,
        capability_evidence=capability_evidence,
    )

    assert frame_result.mask_reference == "masks/correction_000004.png"
    assert frame_result.confidence == 0.75
    assert frame_result.validation_state is ValidationState.PENDING
    assert frame_result.evidence_ids == [artist_evidence.id, capability_evidence.id]
    assert layer.evidence_history == [artist_evidence, capability_evidence]
    assert layer.artist_intent.correction_ids == [artist_evidence.id]
    assert layer_frame_sources(layer) == (
        (3, "masks/old_3.png"), (4, "masks/correction_000004.png"),
    )
    assert [item.frame_number for item in layer.extraction_previews] == [3]
    assert layer.renders == [historical_render]
    assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    assert layer.version == 2
    assert reasoning.previous_maturity is MaturityState.VALIDATED
    assert reasoning.resulting_maturity is MaturityState.CONFIRMED


def test_confidence_transition_preserves_final_artist_decisions() -> None:
    pending = _master_result(4)
    assert (
        update_frame_confidence_state(
            pending,
            confidence=0.2,
            correction_threshold=0.5,
        )
        is ValidationState.CORRECTION_REQUIRED
    )
    assert (
        update_frame_confidence_state(
            pending,
            confidence=0.8,
            correction_threshold=0.5,
        )
        is ValidationState.PENDING
    )
    pending.validation_state = ValidationState.ACCEPTED
    update_frame_confidence_state(
        pending,
        confidence=0.1,
        correction_threshold=0.5,
    )
    assert pending.validation_state is ValidationState.ACCEPTED
    assert pending.confidence == 0.1


def test_temporal_lifecycle_tracks_loss_and_directional_recovery() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.temporal_observations = [
        _observation(7, confidence=0.9),
        _observation(3, confidence=0.2),
        _observation(5, confidence=0.9),
        _observation(2, confidence=0.9),
        _observation(6, confidence=0.2),
    ]

    lifecycle = refresh_temporal_lifecycle(
        layer,
        master_frame=4,
        confidence_threshold=0.5,
    )

    by_frame = {item.frame_number: item.lifecycle_state for item in layer.temporal_observations}
    assert by_frame == {
        2: LifecycleState.RECOVERED,
        3: LifecycleState.TEMPORARILY_LOST,
        5: LifecycleState.TRACKED,
        6: LifecycleState.TEMPORARILY_LOST,
        7: LifecycleState.RECOVERED,
    }
    assert lifecycle is LifecycleState.RECOVERED
    assert layer.object_identity.lifecycle_state is LifecycleState.RECOVERED


def test_empty_propagation_lifecycle_defaults_to_tracked() -> None:
    layer = SmartLayer(artist_intent=ArtistIntent(master_frame=4))
    layer.object_identity.lifecycle_state = LifecycleState.CONFIRMED

    lifecycle = set_identity_lifecycle_from_observations(
        layer,
        observations=[],
        master_frame=4,
    )

    assert lifecycle is LifecycleState.TRACKED
    assert layer.object_identity.lifecycle_state is LifecycleState.TRACKED


def test_reasoning_decision_is_typed_but_serializes_as_legacy_string() -> None:
    record = ReasoningRecord(
        evidence_ids=[],
        decision=ReasoningDecision.ARTIST_ACCEPTED_OBJECT_HYPOTHESIS,
        confidence=0.9,
        previous_maturity=MaturityState.HYPOTHESIS,
        resulting_maturity=MaturityState.CONFIRMED,
        artist_confirmation_required=False,
    )

    assert record.decision is ReasoningDecision.ARTIST_ACCEPTED_OBJECT_HYPOTHESIS
    assert '"decision":"artist_accepted_object_hypothesis"' in record.model_dump_json()
    with pytest.raises(ValidationError, match="decision"):
        ReasoningRecord.model_validate(
            {
                **record.model_dump(mode="json"),
                "decision": "unregistered_free_form_decision",
            }
        )
