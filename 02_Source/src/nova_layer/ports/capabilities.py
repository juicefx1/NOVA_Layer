from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import (
    BoundingRegion,
    CapabilityProvenance,
    GuidancePoint,
    SkeletonGuidance,
)


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    mask_reference: str
    mask: NDArray[np.uint8]
    confidence: float
    provenance: CapabilityProvenance


SegmentationScoreSelectionReason = Literal["highest_model_score"]


@dataclass(frozen=True, slots=True)
class SegmentationCandidate:
    """One runtime candidate, kept in the provider's original output order."""

    runtime_index: int
    mask: NDArray[np.uint8]
    confidence: float


@dataclass(frozen=True, slots=True)
class SegmentationCandidateSet:
    """All segmentation candidates plus the adapter's legacy score selection."""

    candidates: tuple[SegmentationCandidate, ...]
    provenance: CapabilityProvenance
    score_selected_index: int
    score_selection_reason: SegmentationScoreSelectionReason

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("SegmentationCandidateSet requires at least one candidate")
        expected_indices = tuple(range(len(self.candidates)))
        actual_indices = tuple(candidate.runtime_index for candidate in self.candidates)
        if actual_indices != expected_indices:
            raise ValueError(
                "SegmentationCandidateSet candidates must preserve contiguous runtime order"
            )
        if not 0 <= self.score_selected_index < len(self.candidates):
            raise ValueError("score_selected_index must reference a candidate in this set")
        if self.score_selection_reason != "highest_model_score":
            raise ValueError("unsupported segmentation score selection reason")

    @property
    def score_selected_candidate(self) -> SegmentationCandidate:
        return self.candidates[self.score_selected_index]


@dataclass(frozen=True, slots=True)
class PropagationResult:
    frame_number: int
    mask_reference: str
    mask: NDArray[np.uint8]
    confidence: float
    provenance: CapabilityProvenance
    is_validation_target: bool = True
    visible: bool = True
    area_ratio: float = 1.0


@dataclass(frozen=True, slots=True)
class VideoFrame:
    frame_number: int
    image: NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class SkeletonTrackingResult:
    frame_number: int
    skeleton: SkeletonGuidance
    confidence: float
    provenance: CapabilityProvenance


@dataclass(frozen=True, slots=True)
class SkeletonDetectionResult:
    skeleton: SkeletonGuidance
    joint_confidences: dict[str, float]
    depth_confidences: dict[str, float]
    provenance: CapabilityProvenance
    joint_depths: dict[str, float] = field(default_factory=dict)


class InteractiveSegmentationCapability(Protocol):
    def predict(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        points: Sequence[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> SegmentationResult: ...


class TemporalPropagationCapability(Protocol):
    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
    ) -> list[PropagationResult]: ...


@runtime_checkable
class CorrectionAwareTemporalPropagationCapability(Protocol):
    """Optional extension for trackers that can condition on artist mask keyframes."""

    def propagate_with_corrections(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
        correction_masks: Mapping[int, NDArray[np.uint8]],
    ) -> list[PropagationResult]: ...


class SkeletonTrackingCapability(Protocol):
    @property
    def provenance(self) -> CapabilityProvenance: ...

    def track(
        self,
        *,
        master_frame: int,
        reference_skeleton: SkeletonGuidance,
        frames: Sequence[VideoFrame],
    ) -> list[SkeletonTrackingResult]: ...


class SkeletonDetectionCapability(Protocol):
    @property
    def provenance(self) -> CapabilityProvenance: ...

    def detect(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        artist_skeleton: SkeletonGuidance,
    ) -> SkeletonDetectionResult: ...
