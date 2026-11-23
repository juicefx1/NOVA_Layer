"""Deterministic MediaPipe pose adapter tests (fake landmarker session)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from nova_layer.adapters.capabilities.mediapipe_pose import (
    MediaPipePoseDetectionCapability,
    PoseDetectionError,
    map_pose_landmarks,
    mediapipe_pose_ready,
    resolve_pose_model_path,
)
from nova_layer.adapters.capabilities.validated_skeleton_detection import (
    ValidatedSkeletonDetectionCapability,
)
from nova_layer.app.capability_selection import (
    load_skeleton_detection_adapter,
    select_skeleton_detection,
)
from nova_layer.domain.models import SkeletonBone, SkeletonGuidance, SkeletonJoint
from nova_layer.domain.skeleton_presets import BODY_25_LABELS


@dataclass
class FakeLandmark:
    x: float
    y: float
    visibility: float = 1.0
    presence: float = 1.0


class FakeSession:
    def __init__(self, poses: list[list[FakeLandmark]]) -> None:
        self.poses = poses
        self.closed = False
        self.images: list[np.ndarray] = []

    def detect(self, image: np.ndarray) -> SimpleNamespace:
        self.images.append(image)
        return SimpleNamespace(pose_landmarks=self.poses)

    def close(self) -> None:
        self.closed = True


def _blank(index: int) -> FakeLandmark:
    return FakeLandmark(x=0.5, y=0.5, visibility=0.0, presence=0.0)


def _landmarks(**overrides: tuple[float, float, float]) -> list[FakeLandmark]:
    items = [_blank(index) for index in range(33)]
    for index, (x, y, confidence) in overrides.items():
        items[int(index)] = FakeLandmark(x=x, y=y, visibility=confidence, presence=confidence)
    return items


def _artist(*labels: str, x: float = 0.2, y: float = 0.3) -> SkeletonGuidance:
    joints = [SkeletonJoint(x=x, y=y, label=label) for label in labels]
    bones: list[SkeletonBone] = []
    if len(joints) >= 2:
        bones.append(SkeletonBone(start_joint_id=joints[0].id, end_joint_id=joints[1].id))
    return SkeletonGuidance(joints=joints, bones=bones)


def test_maps_human_labels_and_derives_neck_and_mid_hip() -> None:
    landmarks = _landmarks(
        **{
            "0": (0.50, 0.10, 0.9),
            "11": (0.40, 0.20, 0.9),
            "12": (0.60, 0.20, 0.9),
            "23": (0.42, 0.55, 0.9),
            "24": (0.58, 0.55, 0.9),
            "31": (0.45, 0.95, 0.9),
            "32": (0.55, 0.95, 0.9),
        }
    )
    mapped = map_pose_landmarks(landmarks)
    assert mapped["nose"].x == 0.50
    assert mapped["left_shoulder"].x == 0.40
    assert mapped["right_shoulder"].x == 0.60
    assert mapped["neck"].x == pytest.approx(0.50)
    assert mapped["neck"].y == pytest.approx(0.20)
    assert mapped["mid_hip"].x == pytest.approx(0.50)
    assert mapped["mid_hip"].y == pytest.approx(0.55)
    assert "left_big_toe" not in mapped
    assert "right_small_toe" not in mapped
    assert set(mapped) <= set(BODY_25_LABELS)


def test_drops_out_of_frame_and_low_confidence_instead_of_clamping() -> None:
    landmarks = _landmarks(
        **{
            "11": (1.2, 0.2, 0.95),
            "12": (0.6, 0.2, 0.1),
            "15": (0.25, 0.40, 0.92),
        }
    )
    mapped = map_pose_landmarks(landmarks)
    assert "left_shoulder" not in mapped
    assert "right_shoulder" not in mapped
    assert "neck" not in mapped
    assert mapped["left_wrist"].x == 0.25
    assert mapped["left_wrist"].y == 0.40


def test_source_coordinates_stay_image_normalized() -> None:
    session = FakeSession(
        [
            _landmarks(
                **{
                    "11": (0.25, 0.40, 0.9),
                    "15": (0.30, 0.55, 0.9),
                }
            )
        ]
    )
    artist = _artist("left_shoulder", "left_wrist", x=0.24, y=0.39)
    result = MediaPipePoseDetectionCapability(session=session).detect(
        frame_number=3,
        image=np.zeros((20, 40, 3), dtype=np.uint8),
        artist_skeleton=artist,
    )
    joints = result.skeleton.semantic_joint_map()
    assert joints["left_shoulder"].x == 0.25
    assert joints["left_shoulder"].y == 0.40
    assert result.depth_confidences == {}
    assert result.joint_depths == {}
    assert result.joint_confidences["left_shoulder"] == pytest.approx(0.9)
    np.testing.assert_array_equal(session.images[0], np.zeros((20, 40, 3), dtype=np.uint8))


def test_missing_person_fails_clearly() -> None:
    adapter = MediaPipePoseDetectionCapability(session=FakeSession([]))
    with pytest.raises(PoseDetectionError, match="No person found"):
        adapter.detect(
            frame_number=0,
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            artist_skeleton=_artist("left_shoulder"),
        )


def test_multiple_people_require_artist_proximity() -> None:
    left = _landmarks(**{"11": (0.20, 0.30, 0.9), "15": (0.22, 0.50, 0.9)})
    right = _landmarks(**{"11": (0.80, 0.30, 0.9), "15": (0.82, 0.50, 0.9)})
    adapter = MediaPipePoseDetectionCapability(session=FakeSession([left, right]))
    result = adapter.detect(
        frame_number=0,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        artist_skeleton=_artist("left_shoulder", "left_wrist", x=0.21, y=0.31),
    )
    assert result.skeleton.semantic_joint_map()["left_shoulder"].x == pytest.approx(0.20)


def test_multiple_people_without_artist_labels_are_ambiguous() -> None:
    pose = _landmarks(**{"11": (0.20, 0.30, 0.9)})
    adapter = MediaPipePoseDetectionCapability(session=FakeSession([pose, pose]))
    with pytest.raises(PoseDetectionError, match="artist guidance is required"):
        adapter.detect(
            frame_number=0,
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            artist_skeleton=SkeletonGuidance(),
        )


def test_similar_people_are_not_silently_chosen() -> None:
    one = _landmarks(**{"11": (0.40, 0.30, 0.9)})
    two = _landmarks(**{"11": (0.45, 0.30, 0.9)})
    adapter = MediaPipePoseDetectionCapability(session=FakeSession([one, two]))
    with pytest.raises(PoseDetectionError, match="refusing to guess"):
        adapter.detect(
            frame_number=0,
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            artist_skeleton=_artist("left_shoulder", x=0.42, y=0.30),
        )


def test_unrelated_person_is_rejected() -> None:
    far = _landmarks(**{"11": (0.90, 0.90, 0.9)})
    adapter = MediaPipePoseDetectionCapability(session=FakeSession([far]))
    with pytest.raises(PoseDetectionError, match="proximity"):
        adapter.detect(
            frame_number=0,
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            artist_skeleton=_artist("left_shoulder", x=0.10, y=0.10),
        )


def test_preserves_artist_bone_topology_without_mutating_input() -> None:
    session = FakeSession(
        [_landmarks(**{"11": (0.20, 0.30, 0.9), "15": (0.25, 0.50, 0.9)})]
    )
    artist = _artist("left_shoulder", "left_wrist", x=0.20, y=0.30)
    original_ids = [joint.id for joint in artist.joints]
    result = MediaPipePoseDetectionCapability(session=session).detect(
        frame_number=1,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        artist_skeleton=artist,
    )
    assert [joint.id for joint in artist.joints] == original_ids
    assert len(result.skeleton.bones) == 1
    detected = result.skeleton.semantic_joint_map()
    bone = result.skeleton.bones[0]
    assert {bone.start_joint_id, bone.end_joint_id} == {
        detected["left_shoulder"].id,
        detected["left_wrist"].id,
    }


def test_close_forwards_through_contract_wrapper() -> None:
    session = FakeSession(
        [_landmarks(**{"11": (0.20, 0.30, 0.9)})]
    )
    inner = MediaPipePoseDetectionCapability(session=session)
    wrapped = ValidatedSkeletonDetectionCapability(inner)
    wrapped.detect(
        frame_number=0,
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        artist_skeleton=_artist("left_shoulder"),
    )
    wrapped.close()
    assert session.closed
    with pytest.raises(PoseDetectionError, match="closed"):
        inner.detect(
            frame_number=0,
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            artist_skeleton=_artist("left_shoulder"),
        )


def test_external_factory_seam_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.setenv(
        "NOVA_SKELETON_DETECTOR",
        "nova_layer.adapters.capabilities.mediapipe_pose:create",
    )
    loaded = load_skeleton_detection_adapter(
        "nova_layer.adapters.capabilities.mediapipe_pose:create"
    )
    assert isinstance(loaded, ValidatedSkeletonDetectionCapability)
    selection = select_skeleton_detection()
    assert selection.mode == "external"
    assert selection.adapter_spec.endswith("mediapipe_pose:create")


def test_auto_selects_mediapipe_when_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.delenv("NOVA_SKELETON_DETECTOR", raising=False)
    monkeypatch.delenv("NOVA_DEPTH_POSE_BRIDGE_URL", raising=False)
    monkeypatch.setattr(
        "nova_layer.app.capability_selection.mediapipe_pose_ready",
        lambda: True,
    )
    selection = select_skeleton_detection()
    assert selection.mode == "mediapipe_pose"


def test_mock_mode_stays_mock_even_if_pose_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "mock")
    monkeypatch.setattr(
        "nova_layer.app.capability_selection.mediapipe_pose_ready",
        lambda: True,
    )
    assert select_skeleton_detection().mode == "mock"


def test_bridge_precedes_mediapipe_auto_select(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "auto")
    monkeypatch.delenv("NOVA_SKELETON_DETECTOR", raising=False)
    monkeypatch.setenv("NOVA_DEPTH_POSE_BRIDGE_URL", "http://127.0.0.1:3456/api/nova/depth-pose")
    monkeypatch.setattr(
        "nova_layer.app.capability_selection.mediapipe_pose_ready",
        lambda: True,
    )
    assert select_skeleton_detection().mode == "browser_bridge"


def test_skeleton_mode_fails_without_real_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_AI_MODE", "skeleton")
    monkeypatch.delenv("NOVA_SKELETON_DETECTOR", raising=False)
    monkeypatch.delenv("NOVA_DEPTH_POSE_BRIDGE_URL", raising=False)
    monkeypatch.setattr(
        "nova_layer.app.capability_selection.mediapipe_pose_ready",
        lambda: False,
    )
    with pytest.raises(RuntimeError, match="no real detector"):
        select_skeleton_detection()


def test_model_discovery_uses_env_and_default(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing.task"
    assert resolve_pose_model_path(explicit=missing) is None
    bundle = tmp_path / "pose_landmarker_lite.task"
    bundle.write_bytes(b"fake")
    monkeypatch.setenv("NOVA_POSE_MODEL_PATH", str(bundle))
    assert resolve_pose_model_path() == bundle.resolve()
    monkeypatch.delenv("NOVA_POSE_MODEL_PATH")
    monkeypatch.setattr(
        "nova_layer.adapters.capabilities.mediapipe_pose.default_pose_model_path",
        lambda: bundle,
    )
    assert resolve_pose_model_path() == bundle.resolve()


@pytest.mark.real_model
def test_real_mediapipe_model_opt_in_does_not_claim_success_unless_run() -> None:
    mediapipe = pytest.importorskip("mediapipe")
    del mediapipe
    model = resolve_pose_model_path()
    if model is None:
        pytest.skip("pose_landmarker_lite.task is not provisioned")
    adapter = MediaPipePoseDetectionCapability(model_path=model)
    image = np.full((64, 64, 3), 32, dtype=np.uint8)
    artist = _artist("left_shoulder", "left_wrist")
    try:
        result = adapter.detect(frame_number=0, image=image, artist_skeleton=artist)
    except PoseDetectionError as exc:
        assert "person" in str(exc).lower() or "match" in str(exc).lower()
        return
    finally:
        adapter.close()
    assert result.provenance.adapter == "mediapipe_pose_landmarker"
    assert result.depth_confidences == {}
    assert result.joint_depths == {}


def test_ready_requires_both_runtime_and_model(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    bundle = tmp_path / "pose_landmarker_lite.task"
    bundle.write_bytes(b"fake")
    monkeypatch.setattr(
        "nova_layer.adapters.capabilities.mediapipe_pose.mediapipe_runtime_available",
        lambda: False,
    )
    monkeypatch.setenv("NOVA_POSE_MODEL_PATH", str(bundle))
    assert mediapipe_pose_ready() is False
    monkeypatch.setattr(
        "nova_layer.adapters.capabilities.mediapipe_pose.mediapipe_runtime_available",
        lambda: True,
    )
    assert mediapipe_pose_ready() is True


@pytest.mark.parametrize("confidence", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_confidence_omits_joint(confidence: float) -> None:
    landmarks = _landmarks(**{"11": (0.4, 0.4, confidence)})
    assert "left_shoulder" not in map_pose_landmarks(landmarks)
