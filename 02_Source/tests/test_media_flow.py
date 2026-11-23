from pathlib import Path

import numpy as np

from nova_layer.adapters.persistence.directory_lease import ACTIVE_DIRECTORY_LOCK_NAME
from nova_layer.adapters.persistence.mask_store import MaskStoreError
from nova_layer.app.project_controller import ProjectController, ProjectSaveOutcome
from nova_layer.benchmark_dataset import review_dataset_case
from nova_layer.benchmark_reference import MODEL_SEEDED_HUMAN_CORRECTED
from nova_layer.domain.models import (
    BoundingRegion,
    CapabilityProvenance,
    FrameResult,
    GuidancePoint,
    LifecycleState,
    MaskCorrection,
    MaturityState,
    MediaLinkState,
    ReasoningDecision,
    SkeletonBone,
    SkeletonGuidance,
    SkeletonJoint,
    SmartLayerRender,
    ValidationState,
)
from nova_layer.ports.capabilities import PropagationResult, VideoFrame
from nova_layer.ports.media import MediaInfo


class FakeMediaReader:
    def __init__(
        self, fingerprint: str = "sha256:fake", frame_count: int = 24,
        width: int = 320,
    ) -> None:
        self.fingerprint = fingerprint
        self.frame_count = frame_count
        self.width = width

    def inspect(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path.resolve(),
            fingerprint=self.fingerprint,
            frame_count=self.frame_count,
            frame_rate=24.0,
            width=self.width,
            height=180,
            time_base="1/12288",
            pixel_format="yuv420p",
        )

    def read_frame(self, path: Path, frame_number: int) -> np.ndarray:
        del path
        return np.full((180, 320, 3), frame_number, dtype=np.uint8)


class FailingSegmentation:
    def predict(self, **kwargs: object) -> object:
        del kwargs
        raise RuntimeError("simulated capability initialization failure")


class LowConfidencePropagation:
    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: list[int],
        reference_mask: str,
        reference_mask_data: np.ndarray,
        frames: list[VideoFrame],
    ) -> list[PropagationResult]:
        del master_frame, reference_mask, frames
        provenance = CapabilityProvenance(
            capability="temporal_propagation",
            adapter="low_confidence_test",
            adapter_version="1.0",
        )
        return [
            PropagationResult(
                frame_number=frame,
                mask_reference=f"masks/low_{frame:06d}.png",
                mask=reference_mask_data.copy(),
                confidence=0.2,
                provenance=provenance,
            )
            for frame in target_frames
        ]


class IntermediatePropagation:
    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: list[int],
        reference_mask: str,
        reference_mask_data: np.ndarray,
        frames: list[VideoFrame],
    ) -> list[PropagationResult]:
        del reference_mask
        provenance = CapabilityProvenance(
            capability="temporal_propagation",
            adapter="intermediate_test",
            adapter_version="1.0",
        )
        return [
            PropagationResult(
                frame_number=frame.frame_number,
                mask_reference=f"masks/full_{frame.frame_number:06d}.png",
                mask=reference_mask_data.copy(),
                confidence=0.9,
                provenance=provenance,
                is_validation_target=frame.frame_number in target_frames,
            )
            for frame in frames
            if frame.frame_number != master_frame
        ]


class RecordingCorrectionPropagation(IntermediatePropagation):
    def __init__(self) -> None:
        self.received_corrections: list[dict[int, np.ndarray]] = []

    def propagate_with_corrections(
        self,
        *,
        master_frame: int,
        target_frames: list[int],
        reference_mask: str,
        reference_mask_data: np.ndarray,
        frames: list[VideoFrame],
        correction_masks: dict[int, np.ndarray],
    ) -> list[PropagationResult]:
        self.received_corrections.append(
            {frame: mask.copy() for frame, mask in correction_masks.items()}
        )
        return super().propagate(
            master_frame=master_frame,
            target_frames=target_frames,
            reference_mask=reference_mask,
            reference_mask_data=reference_mask_data,
            frames=frames,
        )


def test_import_creates_single_sequence_and_shot(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    assert controller.create_project("Media Test", tmp_path) is not None

    shot = controller.import_media(tmp_path / "source.mov")

    assert shot is not None
    assert shot.range_start == 0
    assert shot.range_end == 23
    assert shot.master_frame == 11
    assert controller.project is not None
    assert len(controller.project.sequences) == 1
    assert (tmp_path / "Media_Test.nova" / "manifest.json").exists()


def test_shot_selection_is_validated_and_saved(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Range Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")

    assert controller.update_shot_selection(4, 20, 12)
    assert controller.active_shot is not None
    assert controller.active_shot.range_start == 4
    assert controller.active_shot.range_end == 20
    assert controller.active_shot.master_frame == 12
    assert not controller.update_shot_selection(10, 5, 7)


def test_frame_request_emits_rgb_frame(qtbot: object, tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Frame Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")

    with qtbot.waitSignal(controller.frame_ready) as blocker:  # type: ignore[attr-defined]
        assert controller.request_frame(7)

    frame_number, frame = blocker.args
    assert frame_number == 7
    assert frame.shape == (180, 320, 3)
    assert int(frame[0, 0, 0]) == 7


def test_artist_guidance_creates_smart_layer_and_persists(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Guidance Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    points = [
        GuidancePoint(x=0.4, y=0.5, polarity="positive"),
        GuidancePoint(x=0.8, y=0.2, polarity="negative"),
    ]
    region = BoundingRegion(x=0.2, y=0.1, width=0.6, height=0.7)

    layer = controller.update_artist_guidance(points, region)

    assert layer is not None
    assert layer.object_identity.maturity_state == MaturityState.HYPOTHESIS
    assert layer.artist_intent.points == points
    assert layer.artist_intent.bounding_region == region
    package = tmp_path / "Guidance_Test.nova"
    restored = controller._store.load(package, lease=controller._package_lease)
    restored_layer = restored.sequences[0].shots[0].smart_layers[0]
    assert restored_layer.object_identity.id == layer.object_identity.id
    assert restored_layer.artist_intent == layer.artist_intent


def test_skeleton_only_guidance_generates_object_hypothesis(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Skeleton Guidance Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    shoulder = SkeletonJoint(x=0.4, y=0.3, label="shoulder")
    wrist = SkeletonJoint(x=0.6, y=0.65, label="wrist")
    skeleton = SkeletonGuidance(
        joints=[shoulder, wrist],
        bones=[SkeletonBone(start_joint_id=shoulder.id, end_joint_id=wrist.id)],
    )
    layer = controller.update_artist_guidance([], None, skeleton)

    assert layer is not None
    hypothesis = controller.generate_hypothesis()
    assert hypothesis is not None
    assert hypothesis.confidence == 0.7
    assert layer.artist_intent.skeleton_guidance == skeleton
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    assert len(layer.temporal_skeleton_observations) == 23
    first_observation = layer.temporal_skeleton_observations[0]
    assert first_observation.frame_number == 0
    assert first_observation.provenance.capability == "skeleton_tracking"
    assert first_observation.skeleton.joints[0].x < shoulder.x
    identity_observation = layer.temporal_observations[0]
    assert identity_observation.skeleton_confidence is not None
    assert controller.active_shot is not None
    mask_confidence = max(
        0.55,
        0.95 - abs(identity_observation.frame_number - controller.active_shot.master_frame) * 0.01,
    )
    assert np.isclose(
        identity_observation.confidence,
        0.7 * mask_confidence + 0.3 * identity_observation.skeleton_confidence,
    )
    start_result = next(item for item in layer.frame_results if item.frame_number == 0)
    assert start_result.confidence == identity_observation.confidence
    restored = controller._store.load(
        tmp_path / "Skeleton_Guidance_Test.nova",
        lease=controller._package_lease,
    )
    restored_layer = restored.sequences[0].shots[0].smart_layers[0]
    assert restored_layer.temporal_skeleton_observations == layer.temporal_skeleton_observations


def test_skeleton_fusion_requires_artist_review_before_master_update(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Skeleton Fusion Test", tmp_path)
    shot = controller.import_media(tmp_path / "source.mov")
    assert shot is not None
    shoulder = SkeletonJoint(x=0.4, y=0.3, label="left_shoulder")
    wrist = SkeletonJoint(x=0.6, y=0.65, label="left_wrist")
    artist = SkeletonGuidance(
        joints=[shoulder, wrist],
        bones=[SkeletonBone(start_joint_id=shoulder.id, end_joint_id=wrist.id)],
    )
    layer = controller.update_artist_guidance([], None, artist)
    assert layer is not None
    detected = SkeletonGuidance(
        joints=[
            SkeletonJoint(x=0.45, y=0.34, label="left_shoulder"),
            SkeletonJoint(x=0.64, y=0.68, label="left_wrist"),
        ]
    )

    candidate = controller.propose_skeleton_fusion(
        frame_number=shot.master_frame,
        detected_skeleton=detected,
        joint_confidences={"left_shoulder": 0.9, "left_wrist": 0.85},
        depth_confidences={"left_shoulder": 0.8, "left_wrist": 0.9},
        joint_depths={"left_shoulder": 0.41, "left_wrist": 0.67},
        provenance=CapabilityProvenance(
            capability="skeleton_detection",
            adapter="test_depth_pose",
            adapter_version="1.0",
        ),
    )

    assert candidate is not None
    assert candidate.status == "pending"
    assert layer.artist_intent.skeleton_guidance == artist
    assert controller.review_skeleton_fusion(candidate.id, accept=True)
    assert candidate.status == "accepted"
    assert layer.artist_intent.skeleton_guidance == candidate.fused_skeleton
    assert layer.artist_intent.skeleton_guidance.joints[0].id == shoulder.id
    restored = controller._store.load(
        tmp_path / "Skeleton_Fusion_Test.nova",
        lease=controller._package_lease,
    )
    restored_candidate = (
        restored.sequences[0].shots[0].smart_layers[0].skeleton_fusion_candidates[0]
    )
    assert restored_candidate.status == "accepted"
    assert restored_candidate.depth_confidences == {
        "left_shoulder": 0.8,
        "left_wrist": 0.9,
    }
    assert restored_candidate.joint_depths == {
        "left_shoulder": 0.41,
        "left_wrist": 0.67,
    }


def test_automatic_pose_detection_creates_review_candidate(
    qtbot: object,
    tmp_path: Path,
) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Automatic Fusion Test", tmp_path)
    shot = controller.import_media(tmp_path / "source.mov")
    assert shot is not None
    shoulder = SkeletonJoint(x=0.4, y=0.3, label="left_shoulder")
    wrist = SkeletonJoint(x=0.6, y=0.65, label="left_wrist")
    artist = SkeletonGuidance(
        joints=[shoulder, wrist],
        bones=[SkeletonBone(start_joint_id=shoulder.id, end_joint_id=wrist.id)],
    )
    layer = controller.update_artist_guidance([], None, artist)
    assert layer is not None

    with qtbot.waitSignal(controller.skeleton_fusion_candidate_ready) as ready:  # type: ignore[attr-defined]
        assert controller.start_skeleton_fusion_detection(shot.master_frame)

    candidate = ready.args[0]
    assert candidate.status == "pending"
    assert candidate.provenance.adapter == "deterministic_depth_pose_mock"
    assert candidate.joint_confidences == {
        "left_shoulder": 0.88 * 0.82,
        "left_wrist": 0.88 * 0.82,
    }
    assert layer.artist_intent.skeleton_guidance == artist


def test_artist_skeleton_correction_replaces_tracked_pose_and_persists(
    qtbot: object,
    tmp_path: Path,
) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Skeleton Correction Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    shoulder = SkeletonJoint(x=0.4, y=0.3, label="shoulder")
    wrist = SkeletonJoint(x=0.6, y=0.65, label="wrist")
    reference = SkeletonGuidance(
        joints=[shoulder, wrist],
        bones=[SkeletonBone(start_joint_id=shoulder.id, end_joint_id=wrist.id)],
    )
    layer = controller.update_artist_guidance([], None, reference)
    assert layer is not None
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    tracked = next(item for item in layer.temporal_skeleton_observations if item.frame_number == 0)
    corrected_joints = [
        joint.model_copy(update={"x": min(1.0, joint.x + 0.05)})
        for joint in tracked.skeleton.joints
    ]
    corrected = tracked.skeleton.model_copy(update={"joints": corrected_joints})
    previous_version = layer.version

    correction = controller.apply_skeleton_correction(0, corrected)

    assert correction is not None
    assert layer.version == previous_version + 1
    assert layer.skeleton_corrections == [correction]
    corrected_observation = next(
        item for item in layer.temporal_skeleton_observations if item.frame_number == 0
    )
    assert corrected_observation.skeleton == corrected
    assert corrected_observation.confidence == 1.0
    identity = next(item for item in layer.temporal_observations if item.frame_number == 0)
    assert identity.mask_confidence is not None
    assert identity.skeleton_confidence == 1.0
    assert np.isclose(identity.confidence, identity.mask_confidence * 0.7 + 0.3)
    assert layer.evidence_history[-1].id == correction.evidence_id
    assert controller.propagate_confirmed_identity()
    corrected_after_propagation = next(
        item for item in layer.temporal_skeleton_observations if item.frame_number == 0
    )
    assert corrected_after_propagation.skeleton == corrected
    assert corrected_after_propagation.provenance.adapter == "artist_skeleton_correction"
    neighbor_after_propagation = next(
        item for item in layer.temporal_skeleton_observations if item.frame_number == 1
    )
    assert np.isclose(
        neighbor_after_propagation.skeleton.joints[0].x,
        corrected.joints[0].x + 0.002,
    )
    assert neighbor_after_propagation.provenance.settings["skeleton_anchor_frame"] == 0
    assert (
        neighbor_after_propagation.provenance.settings["skeleton_anchor_source"]
        == "artist_correction"
    )
    with qtbot.waitSignal(controller.processing_finished) as completed:  # type: ignore[attr-defined]
        assert controller.start_skeleton_retracking()
    assert completed.args == ["skeleton_retracking"]
    neighbor_after_skeleton_only = next(
        item for item in layer.temporal_skeleton_observations if item.frame_number == 1
    )
    assert np.isclose(
        neighbor_after_skeleton_only.skeleton.joints[0].x,
        corrected.joints[0].x + 0.002,
    )
    restored = controller._store.load(
        tmp_path / "Skeleton_Correction_Test.nova",
        lease=controller._package_lease,
    )
    restored_layer = restored.sequences[0].shots[0].smart_layers[0]
    assert restored_layer.skeleton_corrections == [correction]
    assert controller.remove_skeleton_correction(0)
    assert layer.skeleton_corrections == []
    restored_observation = next(
        item for item in layer.temporal_skeleton_observations if item.frame_number == 0
    )
    assert correction.replaced_observation is not None
    assert restored_observation == correction.replaced_observation
    restored_identity = next(item for item in layer.temporal_observations if item.frame_number == 0)
    assert restored_identity.skeleton_confidence == restored_observation.confidence
    removed_project = controller._store.load(
        tmp_path / "Skeleton_Correction_Test.nova",
        lease=controller._package_lease,
    )
    removed_layer = removed_project.sequences[0].shots[0].smart_layers[0]
    assert removed_layer.skeleton_corrections == []


def test_hypothesis_generation_and_confirmation(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Hypothesis Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )

    hypothesis = controller.generate_hypothesis()

    assert hypothesis is not None
    assert hypothesis.validation_state == ValidationState.PENDING
    assert (tmp_path / "Hypothesis_Test.nova" / hypothesis.mask_reference).exists()
    assert controller.accept_hypothesis()
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    assert layer.object_identity.lifecycle_state == LifecycleState.CONFIRMED
    assert layer.frame_results[-1].validation_state == ValidationState.ACCEPTED
    assert layer.reasoning_history[-1].decision == "artist_accepted_object_hypothesis"

    propagated = controller.propagate_confirmed_identity()

    assert {result.frame_number for result in propagated} == {0, 23}
    assert {result.direction for result in propagated} == {"backward", "forward"}
    assert layer.object_identity.lifecycle_state == LifecycleState.TRACKED
    assert len(layer.temporal_observations) == 23
    assert len(controller.smart_layer_frame_sources()) == 24
    diagnostics = controller.last_propagation_diagnostics
    assert diagnostics is not None
    assert diagnostics.complete
    assert diagnostics.mode == "mock"
    assert len(diagnostics.requested_frames) == 23
    assert diagnostics.missing_frames == ()
    assert all(
        item.lifecycle_state == LifecycleState.TRACKED for item in layer.temporal_observations
    )
    for result in propagated:
        assert (tmp_path / "Hypothesis_Test.nova" / result.mask_reference).exists()

    assert controller.set_validation_state(0, ValidationState.CORRECTION_REQUIRED)
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    corrected = controller.apply_frame_correction(
        0,
        [GuidancePoint(x=0.45, y=0.55, polarity="positive")],
        BoundingRegion(x=0.15, y=0.15, width=0.55, height=0.6),
    )
    assert corrected is not None
    assert corrected.validation_state == ValidationState.PENDING
    assert corrected.mask_reference.startswith("masks/correction_000000_")
    assert corrected.mask_reference.endswith(".png")
    assert (tmp_path / "Hypothesis_Test.nova" / corrected.mask_reference).is_file()
    assert layer.version == 2
    assert layer.reasoning_history[-1].decision == "artist_correction_recomputed_backward_region"
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(23, ValidationState.ACCEPTED)
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED
    assert len(layer.extraction_previews) == 3
    assert all(
        (tmp_path / "Hypothesis_Test.nova" / preview.image_reference).exists()
        for preview in layer.extraction_previews
    )
    assert all(
        result.validation_state == ValidationState.ACCEPTED for result in layer.frame_results
    )

    previews = controller.validation_previews()
    assert [result.frame_number for result, _, _ in previews] == [0, 11, 23]


def test_repropagation_preserves_active_artist_mask_correction(tmp_path: Path) -> None:
    propagation = RecordingCorrectionPropagation()
    controller = ProjectController(media_reader=FakeMediaReader(), propagation=propagation)
    assert controller.create_project("Correction Rerun", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    assert propagation.received_corrections == [{}]
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    corrected = controller.apply_frame_correction(
        0,
        [GuidancePoint(x=0.45, y=0.55, polarity="positive")],
        BoundingRegion(x=0.15, y=0.15, width=0.55, height=0.6),
    )
    assert corrected is not None
    correction_reference = corrected.mask_reference
    correction_evidence = tuple(corrected.evidence_ids)
    original_mask = controller._mask_store.load(controller._package_path, correction_reference)
    corrected_end = controller.apply_frame_correction(
        23,
        [GuidancePoint(x=0.55, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )
    assert corrected_end is not None
    end_mask = controller._mask_store.load(controller._package_path, corrected_end.mask_reference)
    corrected_middle = controller.apply_frame_correction(
        5,
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )
    assert isinstance(corrected_middle, MaskCorrection)
    middle_mask = controller._mask_store.load(
        controller._package_path, corrected_middle.mask_reference
    )
    assert {item.frame_number for item in layer.frame_results} == {0, 11, 23}
    assert [item.frame_number for item in layer.mask_corrections] == [5]
    assert dict(controller.smart_layer_frame_sources())[5] == corrected_middle.mask_reference
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(23, ValidationState.ACCEPTED)
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED

    assert controller.propagate_confirmed_identity()
    assert len(propagation.received_corrections) == 2
    assert set(propagation.received_corrections[1]) == {0, 5, 23}
    assert np.array_equal(propagation.received_corrections[1][0], original_mask)
    assert np.array_equal(propagation.received_corrections[1][5], middle_mask)
    assert np.array_equal(propagation.received_corrections[1][23], end_mask)

    active = next(item for item in layer.frame_results if item.frame_number == 0)
    observation = next(item for item in layer.temporal_observations if item.frame_number == 0)
    assert active.mask_reference == correction_reference
    assert observation.mask_reference == correction_reference
    assert (
        next(item for item in layer.temporal_observations if item.frame_number == 5).mask_reference
        == corrected_middle.mask_reference
    )
    assert (
        next(item for item in layer.frame_results if item.frame_number == 23).mask_reference
        == corrected_end.mask_reference
    )
    assert active.evidence_ids == list(correction_evidence)
    assert active.validation_state == ValidationState.PENDING
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    assert layer.extraction_previews == []
    restored = controller._store.load(controller._package_path, lease=controller._package_lease)
    persisted = restored.sequences[0].shots[0].smart_layers[0]
    assert persisted.mask_corrections[0].mask_reference == corrected_middle.mask_reference
    assert np.array_equal(
        controller._mask_store.load(controller._package_path, active.mask_reference),
        original_mask,
    )
    assert controller.last_propagation_diagnostics.complete

    # An absent correction is a failed rerun, not permission to substitute SAM output.
    (controller._package_path / correction_reference).unlink()
    assert controller.propagate_confirmed_identity() == []
    assert (
        next(item for item in layer.frame_results if item.frame_number == 0).mask_reference
        == correction_reference
    )
    assert controller.last_propagation_diagnostics is None


def test_interior_correction_save_failure_restores_active_state(
    tmp_path: Path, monkeypatch
) -> None:
    controller = ProjectController(media_reader=FakeMediaReader(frame_count=5))
    assert controller.create_project("Interior Rollback", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    controller.update_artist_guidance([GuidancePoint(x=0.5, y=0.5, polarity="positive")], None)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    prior_sources = controller.smart_layer_frame_sources()
    monkeypatch.setattr(controller, "_save_current", lambda **_: ProjectSaveOutcome(False))

    assert (
        controller.apply_frame_correction(
            1, [GuidancePoint(x=0.45, y=0.5, polarity="positive")], None
        )
        is None
    )

    shot = controller.active_shot
    assert shot is not None
    layer = shot.smart_layers[0]
    assert layer.mask_corrections == []
    assert controller.smart_layer_frame_sources() == prior_sources
    assert not list(controller._package_path.glob("masks/correction_000001_*.png"))


def test_removing_interior_correction_restores_original_mask_and_history(
    tmp_path: Path, monkeypatch
) -> None:
    propagation = RecordingCorrectionPropagation()
    controller = ProjectController(
        media_reader=FakeMediaReader(frame_count=5), propagation=propagation
    )
    assert controller.create_project("Interior Undo", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    controller.update_artist_guidance([GuidancePoint(x=0.5, y=0.5, polarity="positive")], None)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    original_reference = dict(controller.smart_layer_frame_sources())[1]

    first = controller.apply_frame_correction(
        1, [GuidancePoint(x=0.4, y=0.5, polarity="positive")], None
    )
    second = controller.apply_frame_correction(
        1, [GuidancePoint(x=0.6, y=0.5, polarity="positive")], None
    )
    assert isinstance(first, MaskCorrection)
    assert isinstance(second, MaskCorrection)
    assert second.replaced_observation is not None
    assert second.replaced_observation.mask_reference == original_reference
    assert dict(controller.smart_layer_frame_sources())[1] == second.mask_reference
    assert controller.propagate_confirmed_identity()
    assert set(propagation.received_corrections[-1]) == {1}
    persisted = controller._store.load(
        controller._package_path, lease=controller._package_lease
    )
    persisted_correction = persisted.sequences[0].shots[0].smart_layers[0].mask_corrections[0]
    assert persisted_correction.replaced_observation is not None
    assert persisted_correction.replaced_observation.mask_reference == original_reference
    saved_load = controller._mask_store.load

    def missing_original(package: Path, reference: str) -> np.ndarray:
        if reference == original_reference:
            raise MaskStoreError("Original tracked mask is missing")
        return saved_load(package, reference)

    monkeypatch.setattr(controller._mask_store, "load", missing_original)
    assert not controller.remove_interior_mask_correction(1)
    assert dict(controller.smart_layer_frame_sources())[1] == second.mask_reference
    monkeypatch.setattr(controller._mask_store, "load", saved_load)
    saved = controller._save_current
    monkeypatch.setattr(controller, "_save_current", lambda **_: ProjectSaveOutcome(False))
    assert not controller.remove_interior_mask_correction(1)
    assert dict(controller.smart_layer_frame_sources())[1] == second.mask_reference
    monkeypatch.setattr(controller, "_save_current", saved)

    assert controller.remove_interior_mask_correction(1)
    shot = controller.active_shot
    assert shot is not None
    layer = shot.smart_layers[0]
    assert layer.mask_corrections == []
    assert dict(controller.smart_layer_frame_sources())[1] == original_reference
    assert layer.reasoning_history[-1].decision == "artist_removed_interior_mask_correction"
    assert (controller._package_path / first.mask_reference).is_file()
    assert (controller._package_path / second.mask_reference).is_file()
    assert controller.propagate_confirmed_identity()
    assert propagation.received_corrections[-1] == {}


def test_interior_mask_changes_require_both_endpoint_reviews(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader(frame_count=5))
    assert controller.create_project("Interior Revalidation", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    controller.update_artist_guidance([GuidancePoint(x=0.5, y=0.5, polarity="positive")], None)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(4, ValidationState.ACCEPTED)
    shot = controller.active_shot
    assert shot is not None
    layer = shot.smart_layers[0]
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED

    assert controller.apply_frame_correction(
        1, [GuidancePoint(x=0.45, y=0.5, polarity="positive")], None
    ) is not None
    assert {
        item.frame_number for item in layer.frame_results
        if item.validation_state == ValidationState.PENDING
    } == {0, 4}
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    assert layer.extraction_previews == []
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    assert controller.set_validation_state(4, ValidationState.ACCEPTED)
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED

    assert controller.remove_interior_mask_correction(1)
    assert {
        item.frame_number for item in layer.frame_results
        if item.validation_state == ValidationState.PENDING
    } == {0, 4}
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED


def test_rejecting_after_acceptance_revokes_confirmation(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Reject Confirmed", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        None,
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()

    assert controller.reject_hypothesis()

    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert layer.frame_results[-1].validation_state is ValidationState.REJECTED
    assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
    assert layer.object_identity.lifecycle_state is LifecycleState.CANDIDATE
    assert layer.object_identity.confirmed_subject_reference is None
    assert controller.propagate_confirmed_identity() == []


def test_hypothesis_can_run_as_background_job(qtbot: object, tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Async Hypothesis Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )

    with qtbot.waitSignal(controller.processing_finished) as completed:  # type: ignore[attr-defined]
        assert controller.start_hypothesis()

    assert completed.args == ["interactive_hypothesis"]
    assert controller.active_shot is not None
    result = controller.active_shot.smart_layers[0].frame_results[-1]
    assert result.direction == "master"
    assert (tmp_path / "Async_Hypothesis_Test.nova" / result.mask_reference).exists()


def test_missing_media_requires_relink(qtbot: object, tmp_path: Path) -> None:
    source = tmp_path / "source.mov"
    source.touch()
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Relink Test", tmp_path)
    controller.import_media(source)
    package = tmp_path / "Relink_Test.nova"
    source.unlink()
    assert controller.shutdown()

    reopened = ProjectController(media_reader=FakeMediaReader())
    with qtbot.waitSignal(reopened.media_link_state_changed) as blocker:  # type: ignore[attr-defined]
        reopened.open_project(package)

    assert blocker.args[0] == MediaLinkState.MISSING.value
    replacement = tmp_path / "replacement.mov"
    replacement.touch()
    assert reopened.relink_media(replacement)
    assert reopened.active_shot is not None
    assert reopened.active_shot.media.link_state == MediaLinkState.LINKED


def test_changed_media_requires_explicit_confirmation(tmp_path: Path) -> None:
    source = tmp_path / "source.mov"
    replacement = tmp_path / "replacement.mov"
    source.touch()
    replacement.touch()
    controller = ProjectController(media_reader=FakeMediaReader("sha256:original"))
    controller.create_project("Changed Test", tmp_path)
    controller.import_media(source)

    controller._media_reader = FakeMediaReader("sha256:replacement")
    assert not controller.relink_media(replacement)
    assert controller.active_shot is not None
    assert controller.active_shot.media.link_state == MediaLinkState.CHANGED
    assert controller.relink_media(replacement, accept_changed=True)
    assert controller.active_shot.media.fingerprint == "sha256:replacement"


def test_changed_media_relink_invalidates_active_layer_without_deleting_history(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mov"
    replacement = tmp_path / "replacement.mov"
    source.touch()
    replacement.touch()
    controller = ProjectController(media_reader=FakeMediaReader("sha256:original"))
    try:
        assert controller.create_project("Changed Approval", tmp_path)
        assert controller.import_media(source)
        assert controller.update_artist_guidance([], None) is not None
        shot = controller.active_shot
        assert shot is not None
        layer = shot.smart_layers[0]
        layer.object_identity.maturity_state = MaturityState.VALIDATED
        layer.object_identity.confirmed_subject_reference = "masks/master.png"
        layer.frame_results.append(
            FrameResult(
                frame_number=shot.master_frame, direction="master",
                mask_reference="masks/master.png", confidence=0.9,
                validation_state=ValidationState.ACCEPTED,
                provenance=CapabilityProvenance(
                    capability="interactive_segmentation", adapter="test", adapter_version="1",
                ),
            )
        )
        render = SmartLayerRender(version=1, frame_start=0, frame_end=23, frames=[])
        layer.renders.append(render)
        original_version = layer.version

        controller._media_reader = FakeMediaReader("sha256:replacement")
        assert controller.relink_media(replacement, accept_changed=True)
        current = controller.active_shot.smart_layers[0]
        assert current.object_identity.maturity_state is MaturityState.HYPOTHESIS
        assert current.object_identity.confirmed_subject_reference is None
        assert current.frame_results == []
        assert current.renders == [render]
        assert current.version == original_version + 1
        assert current.reasoning_history[-1].decision is (
            ReasoningDecision.MEDIA_CHANGED_REQUIRES_NEW_HYPOTHESIS
        )
    finally:
        controller.shutdown()


def test_same_fingerprint_changed_geometry_requires_confirmation(tmp_path: Path) -> None:
    source = tmp_path / "source.mov"
    replacement = tmp_path / "replacement.mov"
    source.touch()
    replacement.touch()
    controller = ProjectController(media_reader=FakeMediaReader())
    try:
        assert controller.create_project("Geometry Review", tmp_path)
        assert controller.import_media(source)
        assert controller.update_artist_guidance([], None) is not None
        shot = controller.active_shot
        assert shot is not None
        layer = shot.smart_layers[0]
        layer.object_identity.maturity_state = MaturityState.VALIDATED
        layer.object_identity.confirmed_subject_reference = "masks/master.png"
        original_version = layer.version

        controller._media_reader = FakeMediaReader(width=640)
        assert controller.validate_media_link() is MediaLinkState.CHANGED
        assert not controller.relink_media(replacement)
        assert layer.object_identity.maturity_state is MaturityState.VALIDATED
        assert controller.relink_media(replacement, accept_changed=True)
        assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
        assert layer.version == original_version + 1
        assert shot.media.width == 640
    finally:
        controller.shutdown()


def test_changed_media_relink_save_failure_restores_approval(
    tmp_path: Path, monkeypatch,
) -> None:
    source = tmp_path / "source.mov"
    replacement = tmp_path / "replacement.mov"
    source.touch()
    replacement.touch()
    controller = ProjectController(media_reader=FakeMediaReader("sha256:original"))
    try:
        assert controller.create_project("Failed Relink", tmp_path)
        assert controller.import_media(source)
        assert controller.update_artist_guidance([], None) is not None
        layer = controller.active_shot.smart_layers[0]
        layer.object_identity.maturity_state = MaturityState.VALIDATED
        layer.object_identity.confirmed_subject_reference = "masks/master.png"
        before = controller.project.model_copy(deep=True)
        controller._media_reader = FakeMediaReader("sha256:replacement")
        monkeypatch.setattr(controller, "_save_current", lambda **_: ProjectSaveOutcome(False))

        assert not controller.relink_media(replacement, accept_changed=True)
        assert controller.project == before
    finally:
        controller.shutdown()


def test_short_replacement_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source.mov"
    replacement = tmp_path / "short.mov"
    source.touch()
    replacement.touch()
    controller = ProjectController(media_reader=FakeMediaReader(frame_count=24))
    controller.create_project("Short Test", tmp_path)
    controller.import_media(source)

    controller._media_reader = FakeMediaReader("sha256:short", frame_count=8)
    assert not controller.relink_media(replacement, accept_changed=True)
    assert controller.active_shot is not None
    assert controller.active_shot.media.source_path == str(source.resolve())


def test_controller_restores_recovery_journal(qtbot: object, tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    project = controller.create_project("Recovery Test", tmp_path)
    assert project is not None
    package = tmp_path / "Recovery_Test.nova"
    recovered = project.model_copy(update={"name": "Recovered Name"})
    controller._store.recovery_path(package).write_text(
        recovered.model_dump_json(indent=2),
        encoding="utf-8",
    )
    assert controller.shutdown()

    reopened = ProjectController(media_reader=FakeMediaReader())
    with qtbot.waitSignal(reopened.recovery_available):  # type: ignore[attr-defined]
        reopened.open_project(package)
    assert reopened.restore_recovery()
    assert reopened.project is not None
    assert reopened.project.name == "Recovered Name"
    assert not reopened._store.has_recovery(package)


def test_capability_failure_preserves_project_state(qtbot: object, tmp_path: Path) -> None:
    controller = ProjectController(
        media_reader=FakeMediaReader(),
        segmentation=FailingSegmentation(),  # type: ignore[arg-type]
    )
    controller.create_project("Failure Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    layer = controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        None,
    )
    assert layer is not None
    identity_id = layer.object_identity.id

    with qtbot.waitSignal(controller.error_occurred) as error:  # type: ignore[attr-defined]
        result = controller.generate_hypothesis()

    assert result is None
    assert "simulated capability" in error.args[0]
    assert controller.active_shot is not None
    preserved = controller.active_shot.smart_layers[0]
    assert preserved.object_identity.id == identity_id
    assert preserved.frame_results == []


def test_low_confidence_propagation_requires_artist_review(tmp_path: Path) -> None:
    controller = ProjectController(
        media_reader=FakeMediaReader(),
        propagation=LowConfidencePropagation(),
    )
    controller.create_project("Ambiguity Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        None,
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()

    results = controller.propagate_confirmed_identity()

    assert len(results) == 2
    assert all(result.confidence == 0.2 for result in results)
    assert all(result.validation_state == ValidationState.CORRECTION_REQUIRED for result in results)
    assert controller.active_shot is not None
    identity = controller.active_shot.smart_layers[0].object_identity
    assert identity.maturity_state == MaturityState.CONFIRMED


def test_temporal_observations_record_loss_and_recovery(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("Lifecycle Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    assert controller.update_shot_selection(0, 20, 10)
    shot = controller.active_shot
    assert shot is not None
    provenance = CapabilityProvenance(
        capability="temporal_propagation",
        adapter="lifecycle_test",
        adapter_version="1.0",
    )
    mask = np.ones((180, 320), dtype=np.uint8)
    results = [
        PropagationResult(11, "11.png", mask, 0.9, provenance, False, True, 1.0),
        PropagationResult(12, "12.png", mask, 0.4, provenance, False, False, 0.0),
        PropagationResult(13, "13.png", mask, 0.8, provenance, False, True, 0.9),
    ]

    observations = controller._build_temporal_observations(shot, results)

    assert [item.lifecycle_state for item in observations] == [
        LifecycleState.TRACKED,
        LifecycleState.TEMPORARILY_LOST,
        LifecycleState.RECOVERED,
    ]


def test_low_confidence_visible_mask_is_not_treated_as_recovery(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=FakeMediaReader())
    controller.create_project("False Recovery Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    shot = controller.active_shot
    assert shot is not None
    provenance = CapabilityProvenance(
        capability="temporal_propagation",
        adapter="lifecycle_test",
        adapter_version="1.0",
    )
    mask = np.ones((180, 320), dtype=np.uint8)
    results = [
        PropagationResult(12, "12.png", mask, 0.4, provenance, False, False, 0.0),
        PropagationResult(13, "13.png", mask, 0.48, provenance, False, True, 0.1),
    ]

    observations = controller._build_temporal_observations(shot, results)

    assert [item.lifecycle_state for item in observations] == [
        LifecycleState.TEMPORARILY_LOST,
        LifecycleState.TEMPORARILY_LOST,
    ]


def test_full_shot_masks_are_persisted_without_extra_validation_cards(
    qtbot: object, tmp_path: Path
) -> None:
    (tmp_path / "source.mov").write_bytes(b"licensed-test-placeholder")
    controller = ProjectController(
        media_reader=FakeMediaReader(frame_count=5),
        propagation=IntermediatePropagation(),
    )
    controller.create_project("Full Mask Test", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    controller.update_artist_guidance([GuidancePoint(x=0.5, y=0.5, polarity="positive")], None)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()

    validation_results = controller.propagate_confirmed_identity()

    assert len(validation_results) == 2
    assert controller.active_shot is not None
    layer = controller.active_shot.smart_layers[0]
    assert len(layer.temporal_observations) == 4
    assert len(layer.frame_results) == 3
    assert len(controller.smart_layer_frame_sources()) == 5
    package = tmp_path / "Full_Mask_Test.nova"
    assert all(
        (package / observation.mask_reference).exists()
        for observation in layer.temporal_observations
    )

    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(4, ValidationState.ACCEPTED)
    dataset_export = controller.export_benchmark_case(
        tmp_path / "benchmark_dataset", "hero person closeup"
    )
    assert dataset_export is not None
    assert dataset_export.case_id == "hero-person-closeup"
    assert dataset_export.mask_path.is_file()
    dataset_manifest = dataset_export.manifest_path.read_text(encoding="utf-8")
    assert '"annotation_source": "artist_validated_smart_layer"' in dataset_manifest
    assert '"annotation_status": "candidate"' in dataset_manifest
    package = controller.package_path
    assert package is not None
    unsafe_dataset = package / "benchmark_dataset"
    assert controller.export_benchmark_case(unsafe_dataset, "unsafe-inside-package") is None
    assert not unsafe_dataset.exists()
    review_dataset_case(
        dataset_export.manifest_path,
        dataset_export.case_id,
        status="approved",
        reviewer="Test Artist",
        notes="Edges checked at 200%.",
        reference_authorship=MODEL_SEEDED_HUMAN_CORRECTED,
    )
    reviewed_manifest = dataset_export.manifest_path.read_text(encoding="utf-8")
    assert '"annotation_status": "approved"' in reviewed_manifest
    assert '"reviewer": "Test Artist"' in reviewed_manifest
    with qtbot.waitSignal(controller.smart_layer_render_ready) as ready:  # type: ignore[attr-defined]
        assert controller.start_smart_layer_render()

    render = ready.args[0]
    assert render.version == 1
    assert len(render.frames) == 5
    assert len(render.checksums) == 5
    assert len(layer.renders) == 1
    assert all((package / item.image_reference).exists() for item in render.frames)
    render_path = package / Path(render.frames[0].image_reference).parent
    assert not (render_path / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert controller.verify_smart_layer_render(1).valid

    with qtbot.waitSignal(controller.smart_layer_render_ready) as second_ready:  # type: ignore[attr-defined]
        assert controller.start_smart_layer_render()
    second_render = second_ready.args[0]
    assert second_render.version == 2
    comparison = controller.compare_render_versions(1, 2)
    assert comparison is not None
    assert comparison.identical
    assert comparison.shared_frames == 5
    assert controller.set_render_protected(1, True)
    assert layer.renders[0].protected
    assert not controller.delete_smart_layer_render(1)
    second_render_path = package / Path(second_render.frames[0].image_reference).parent
    assert second_render_path.is_dir()
    assert controller.delete_smart_layer_render(2)
    assert not second_render_path.exists()
    assert [item.version for item in layer.renders] == [1]

    with qtbot.waitSignal(controller.smart_layer_render_ready) as third_ready:  # type: ignore[attr-defined]
        assert controller.start_smart_layer_render()
    assert third_ready.args[0].version == 3
    assert layer.render_version_counter == 3
    audit = controller.inspect_smart_layer_render(1)
    assert audit is not None
    assert audit.source_layer_version == render.source_layer_version
    assert audit.frame_count == 5
    assert audit.storage_bytes > 0
    assert audit.protected
    assert audit.integrity_valid

    export_root = tmp_path / "exports"
    export_root.mkdir()
    exported = controller.export_smart_layer_render(export_root, version=1)
    assert exported is not None
    assert (exported / "manifest.json").exists()
    assert len(list(exported.glob("frame_*.png"))) == 5
    assert controller.export_smart_layer_render(export_root, version=1) is None

    first_frame = package / render.frames[0].image_reference
    first_frame.write_bytes(b"tampered")
    integrity = controller.verify_smart_layer_render(1)
    assert not integrity.valid
    assert "Checksum mismatch" in integrity.issues[0]
