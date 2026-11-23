"""Authoritative Smart Layer state transitions.

Keep coupled identity fields and active-result invalidation rules together so
controllers do not need to reproduce partial state changes at each call site.
Persistence and UI signalling remain application-layer responsibilities.
"""

from __future__ import annotations

from nova_layer.domain.models import (
    CapabilityProvenance,
    EvidenceRecord,
    FrameResult,
    LifecycleState,
    MaskCorrection,
    MaturityState,
    ReasoningDecision,
    ReasoningRecord,
    SmartLayer,
    TemporalIdentityObservation,
    ValidationState,
)


def invalidate_for_master_change(
    layer: SmartLayer,
    *,
    master_frame: int,
) -> ReasoningRecord:
    """Require a new hypothesis while preserving historical evidence/renders."""
    layer.artist_intent.master_frame = master_frame
    return _invalidate_for_new_hypothesis(
        layer, ReasoningDecision.MASTER_FRAME_CHANGED_REQUIRES_NEW_HYPOTHESIS,
    )


def invalidate_for_media_change(layer: SmartLayer) -> ReasoningRecord:
    """Revoke active identity after content changes, retaining historical work."""
    reasoning = _invalidate_for_new_hypothesis(
        layer, ReasoningDecision.MEDIA_CHANGED_REQUIRES_NEW_HYPOTHESIS,
    )
    layer.artist_intent.correction_ids.clear()
    layer.version += 1
    return reasoning


def _invalidate_for_new_hypothesis(
    layer: SmartLayer, decision: ReasoningDecision,
) -> ReasoningRecord:
    previous = layer.object_identity.maturity_state
    layer.object_identity.confirmed_subject_reference = None
    layer.object_identity.maturity_state = MaturityState.HYPOTHESIS
    layer.object_identity.lifecycle_state = LifecycleState.CANDIDATE
    layer.object_identity.confidence = 0.0
    layer.frame_results.clear()
    layer.temporal_observations.clear()
    layer.temporal_skeleton_observations.clear()
    layer.skeleton_corrections.clear()
    layer.mask_corrections.clear()
    layer.skeleton_fusion_candidates.clear()
    layer.extraction_previews.clear()
    reasoning = ReasoningRecord(
        evidence_ids=[],
        decision=decision,
        confidence=0.0,
        previous_maturity=previous,
        resulting_maturity=MaturityState.HYPOTHESIS,
        artist_confirmation_required=True,
    )
    layer.reasoning_history.append(reasoning)
    return reasoning


def invalidate_for_range_change(
    layer: SmartLayer,
    *,
    master_frame: int,
) -> ReasoningRecord | None:
    """Clear range-bound results while retaining an accepted master identity."""
    if layer.object_identity.confirmed_subject_reference is None:
        return None
    previous = layer.object_identity.maturity_state
    master_cards = [
        item
        for item in layer.frame_results
        if item.direction == "master"
        and item.frame_number == master_frame
        and item.validation_state == ValidationState.ACCEPTED
    ]
    layer.frame_results = master_cards[:1]
    layer.temporal_observations.clear()
    layer.temporal_skeleton_observations.clear()
    layer.skeleton_corrections.clear()
    layer.mask_corrections.clear()
    layer.skeleton_fusion_candidates.clear()
    layer.extraction_previews.clear()
    layer.object_identity.maturity_state = MaturityState.CONFIRMED
    layer.object_identity.lifecycle_state = LifecycleState.CONFIRMED
    reasoning = ReasoningRecord(
        evidence_ids=[],
        decision=ReasoningDecision.SHOT_RANGE_CHANGED_REQUIRES_REPROPAGATION,
        confidence=layer.object_identity.confidence,
        previous_maturity=previous,
        resulting_maturity=MaturityState.CONFIRMED,
        artist_confirmation_required=True,
    )
    layer.reasoning_history.append(reasoning)
    return reasoning


def mark_hypothesis_candidate(layer: SmartLayer, *, confidence: float) -> None:
    """Move identity fields to a reviewable, not-yet-confirmed hypothesis."""
    layer.object_identity.lifecycle_state = LifecycleState.CANDIDATE
    layer.object_identity.maturity_state = MaturityState.HYPOTHESIS
    layer.object_identity.confidence = confidence


def confirm_hypothesis(
    layer: SmartLayer,
    *,
    frame_result: FrameResult,
) -> ReasoningRecord:
    """Accept the master result and synchronize the confirmed identity fields."""
    previous = layer.object_identity.maturity_state
    frame_result.validation_state = ValidationState.ACCEPTED
    layer.object_identity.maturity_state = MaturityState.CONFIRMED
    layer.object_identity.lifecycle_state = LifecycleState.CONFIRMED
    layer.object_identity.confirmed_subject_reference = frame_result.mask_reference
    reasoning = ReasoningRecord(
        evidence_ids=frame_result.evidence_ids,
        decision=ReasoningDecision.ARTIST_ACCEPTED_OBJECT_HYPOTHESIS,
        confidence=frame_result.confidence,
        previous_maturity=previous,
        resulting_maturity=MaturityState.CONFIRMED,
        artist_confirmation_required=False,
    )
    layer.reasoning_history.append(reasoning)
    return reasoning


def reject_hypothesis(
    layer: SmartLayer,
    *,
    frame_result: FrameResult,
) -> ReasoningRecord:
    """Reject a candidate and revoke any confirmation tied to that result."""
    previous = layer.object_identity.maturity_state
    frame_result.validation_state = ValidationState.REJECTED
    layer.object_identity.maturity_state = MaturityState.HYPOTHESIS
    layer.object_identity.lifecycle_state = LifecycleState.CANDIDATE
    layer.object_identity.confirmed_subject_reference = None
    reasoning = ReasoningRecord(
        evidence_ids=frame_result.evidence_ids,
        decision=ReasoningDecision.ARTIST_REJECTED_OBJECT_HYPOTHESIS,
        confidence=frame_result.confidence,
        previous_maturity=previous,
        resulting_maturity=MaturityState.HYPOTHESIS,
        artist_confirmation_required=True,
    )
    layer.reasoning_history.append(reasoning)
    return reasoning


def record_validation_decision(
    layer: SmartLayer,
    *,
    frame_result: FrameResult,
    state: ValidationState,
) -> ReasoningRecord:
    """Apply an artist validation decision and record its maturity context."""
    frame_result.validation_state = state
    decision = (
        ReasoningDecision.ARTIST_ACCEPTED_VALIDATION_FRAME
        if state is ValidationState.ACCEPTED
        else ReasoningDecision.ARTIST_REQUESTED_FRAME_CORRECTION
    )
    previous_maturity = layer.object_identity.maturity_state
    resulting_maturity = previous_maturity
    if (
        state is not ValidationState.ACCEPTED
        and previous_maturity is MaturityState.VALIDATED
    ):
        # Active previews represent the now-revoked validation. Versioned renders
        # and evidence remain historical and must not be deleted here.
        layer.object_identity.maturity_state = MaturityState.CONFIRMED
        layer.extraction_previews.clear()
        resulting_maturity = MaturityState.CONFIRMED
    reasoning = ReasoningRecord(
        evidence_ids=frame_result.evidence_ids,
        decision=decision,
        confidence=frame_result.confidence,
        previous_maturity=previous_maturity,
        resulting_maturity=resulting_maturity,
        artist_confirmation_required=state is not ValidationState.ACCEPTED,
    )
    layer.reasoning_history.append(reasoning)
    return reasoning


def complete_validation(
    layer: SmartLayer,
    *,
    reasoning: ReasoningRecord,
) -> None:
    """Synchronize identity and the triggering Reasoning record to VALIDATED."""
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    reasoning.resulting_maturity = MaturityState.VALIDATED


def apply_frame_correction_transition(
    layer: SmartLayer,
    *,
    frame_result: FrameResult,
    mask_reference: str,
    confidence: float,
    provenance: CapabilityProvenance,
    artist_evidence: EvidenceRecord,
    capability_evidence: EvidenceRecord,
) -> ReasoningRecord:
    """Install a recomputed frame result and require artist revalidation."""
    previous = layer.object_identity.maturity_state
    layer.evidence_history.extend([artist_evidence, capability_evidence])
    layer.artist_intent.correction_ids.append(artist_evidence.id)
    frame_result.mask_reference = mask_reference
    frame_result.confidence = confidence
    frame_result.evidence_ids = [artist_evidence.id, capability_evidence.id]
    frame_result.provenance = provenance
    frame_result.validation_state = ValidationState.PENDING
    for observation in layer.temporal_observations:
        if observation.frame_number == frame_result.frame_number:
            observation.mask_reference = mask_reference
            observation.mask_confidence = confidence
            observation.provenance = provenance
    layer.extraction_previews = [
        preview for preview in layer.extraction_previews
        if preview.frame_number != frame_result.frame_number
    ]
    reasoning = ReasoningRecord(
        evidence_ids=frame_result.evidence_ids,
        decision=ReasoningDecision(
            f"artist_correction_recomputed_{frame_result.direction}_region"
        ),
        confidence=confidence,
        previous_maturity=previous,
        resulting_maturity=MaturityState.CONFIRMED,
        artist_confirmation_required=True,
    )
    layer.reasoning_history.append(reasoning)
    layer.object_identity.maturity_state = MaturityState.CONFIRMED
    layer.version += 1
    return reasoning


def apply_interior_mask_correction_transition(
    layer: SmartLayer,
    *,
    correction: MaskCorrection,
    observation: TemporalIdentityObservation,
    fused_confidence: float,
    visible: bool,
    area_ratio: float,
    artist_evidence: EvidenceRecord,
    capability_evidence: EvidenceRecord,
) -> ReasoningRecord:
    """Replace one tracked mask without introducing an extra validation anchor."""
    previous = layer.object_identity.maturity_state
    layer.evidence_history.extend([artist_evidence, capability_evidence])
    layer.artist_intent.correction_ids.append(artist_evidence.id)
    layer.mask_corrections = [
        item for item in layer.mask_corrections if item.frame_number != correction.frame_number
    ]
    layer.mask_corrections.append(correction)
    layer.mask_corrections.sort(key=lambda item: item.frame_number)
    observation.mask_reference = correction.mask_reference
    observation.mask_confidence = correction.confidence
    observation.confidence = fused_confidence
    observation.provenance = correction.provenance
    observation.visible = visible
    observation.area_ratio = area_ratio
    _invalidate_temporal_validation(layer)
    reasoning = ReasoningRecord(
        evidence_ids=correction.evidence_ids,
        decision=ReasoningDecision.ARTIST_CORRECTION_RECOMPUTED_INTERIOR_REGION,
        confidence=correction.confidence,
        previous_maturity=previous,
        resulting_maturity=MaturityState.CONFIRMED,
        artist_confirmation_required=True,
    )
    layer.reasoning_history.append(reasoning)
    layer.object_identity.maturity_state = MaturityState.CONFIRMED
    layer.version += 1
    return reasoning


def remove_interior_mask_correction_transition(
    layer: SmartLayer,
    *,
    correction: MaskCorrection,
    observation: TemporalIdentityObservation,
    fused_confidence: float,
    artist_evidence: EvidenceRecord,
) -> ReasoningRecord:
    """Restore the pre-correction mask; retain the correction as historical evidence."""
    original = correction.replaced_observation
    if original is None or original.mask_reference is None:
        raise ValueError("Original tracked mask is unavailable for this correction.")
    previous = layer.object_identity.maturity_state
    layer.mask_corrections = [
        item for item in layer.mask_corrections if item.frame_number != correction.frame_number
    ]
    observation.mask_reference = original.mask_reference
    observation.mask_confidence = original.mask_confidence
    observation.confidence = fused_confidence
    observation.provenance = original.provenance
    observation.visible = original.visible
    observation.area_ratio = original.area_ratio
    layer.evidence_history.append(artist_evidence)
    _invalidate_temporal_validation(layer)
    reasoning = ReasoningRecord(
        evidence_ids=[artist_evidence.id, *correction.evidence_ids],
        decision=ReasoningDecision.ARTIST_REMOVED_INTERIOR_MASK_CORRECTION,
        confidence=fused_confidence,
        previous_maturity=previous,
        resulting_maturity=MaturityState.CONFIRMED,
        artist_confirmation_required=True,
    )
    layer.reasoning_history.append(reasoning)
    layer.object_identity.maturity_state = MaturityState.CONFIRMED
    layer.version += 1
    return reasoning


def _invalidate_temporal_validation(layer: SmartLayer) -> None:
    """Interior mask changes require fresh review of both range endpoints."""
    for result in layer.frame_results:
        if result.direction != "master":
            result.validation_state = ValidationState.PENDING
    layer.extraction_previews.clear()


def update_frame_confidence_state(
    frame_result: FrameResult,
    *,
    confidence: float,
    correction_threshold: float,
) -> ValidationState:
    """Refresh confidence while preserving final artist accept/reject decisions."""
    frame_result.confidence = confidence
    if frame_result.validation_state in {
        ValidationState.PENDING,
        ValidationState.CORRECTION_REQUIRED,
    }:
        frame_result.validation_state = (
            ValidationState.PENDING
            if confidence >= correction_threshold
            else ValidationState.CORRECTION_REQUIRED
        )
    return frame_result.validation_state


def set_identity_lifecycle_from_observations(
    layer: SmartLayer,
    *,
    observations: list[TemporalIdentityObservation],
    master_frame: int,
) -> LifecycleState:
    """Use the terminal forward/backward observation as current lifecycle."""
    forward = [item for item in observations if item.frame_number > master_frame]
    backward = [item for item in observations if item.frame_number < master_frame]
    if forward:
        lifecycle = max(forward, key=lambda item: item.frame_number).lifecycle_state
    elif backward:
        lifecycle = min(backward, key=lambda item: item.frame_number).lifecycle_state
    else:
        lifecycle = LifecycleState.TRACKED
    layer.object_identity.lifecycle_state = lifecycle
    return lifecycle


def refresh_temporal_lifecycle(
    layer: SmartLayer,
    *,
    master_frame: int,
    confidence_threshold: float,
) -> LifecycleState:
    """Recompute directional loss/recovery and synchronize Object Identity."""
    directions = (
        sorted(
            (
                item
                for item in layer.temporal_observations
                if item.frame_number < master_frame
            ),
            key=lambda item: item.frame_number,
            reverse=True,
        ),
        sorted(
            (
                item
                for item in layer.temporal_observations
                if item.frame_number > master_frame
            ),
            key=lambda item: item.frame_number,
        ),
    )
    for direction in directions:
        was_lost = False
        for observation in direction:
            trusted_visible = (
                observation.visible and observation.confidence >= confidence_threshold
            )
            if not trusted_visible:
                observation.lifecycle_state = LifecycleState.TEMPORARILY_LOST
                was_lost = True
            elif was_lost:
                observation.lifecycle_state = LifecycleState.RECOVERED
            else:
                observation.lifecycle_state = LifecycleState.TRACKED
    return set_identity_lifecycle_from_observations(
        layer,
        observations=layer.temporal_observations,
        master_frame=master_frame,
    )
