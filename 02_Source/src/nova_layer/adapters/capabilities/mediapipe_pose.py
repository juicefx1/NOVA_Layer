"""Local MediaPipe Pose Landmarker adapter (CPU, offline model file)."""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import (
    CapabilityProvenance,
    SkeletonBone,
    SkeletonGuidance,
    SkeletonJoint,
)
from nova_layer.ports.capabilities import SkeletonDetectionResult

ENV_POSE_MODEL_PATH = "NOVA_POSE_MODEL_PATH"
DEFAULT_POSE_MODEL_NAME = "pose_landmarker_lite.task"
MIN_JOINT_CONFIDENCE = 0.5
MAX_POSES = 5
ARTIST_MATCH_MAX_DISTANCE = 0.35
ARTIST_AMBIGUITY_DELTA = 0.08

# MediaPipe BlazePose 33 landmarks → NOVA BODY_25 names. Toe labels are omitted:
# MediaPipe has foot-index tips, not separate big/small toes.
MEDIAPIPE_INDEX_TO_NOVA: dict[int, str] = {
    0: "nose",
    2: "left_eye",
    5: "right_eye",
    7: "left_ear",
    8: "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
}


class PoseDetectionError(RuntimeError):
    """Raised when local pose detection cannot return a valid person skeleton."""


class _LandmarkLike(Protocol):
    x: float
    y: float


class _LandmarkerSession(Protocol):
    def detect(self, image: Any) -> Any: ...

    def close(self) -> None: ...


LandmarkerFactory = Callable[[Path], _LandmarkerSession]
ImagePreparer = Callable[[NDArray[np.uint8]], Any]


@dataclass(frozen=True, slots=True)
class MappedJoint:
    label: str
    x: float
    y: float
    confidence: float


def mediapipe_runtime_available() -> bool:
    return importlib.util.find_spec("mediapipe") is not None


def default_pose_model_path() -> Path:
    return Path.home() / ".nova_layer" / "models" / "pose" / DEFAULT_POSE_MODEL_NAME


def resolve_pose_model_path(
    *,
    explicit: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve the Pose Landmarker bundle without downloading."""
    env = environ if environ is not None else os.environ
    if explicit is not None and str(explicit).strip():
        candidate = Path(str(explicit)).expanduser()
        return candidate.resolve() if candidate.is_file() else None
    env_path = str(env.get(ENV_POSE_MODEL_PATH, "")).strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        if candidate.is_dir():
            nested = candidate / DEFAULT_POSE_MODEL_NAME
            if nested.is_file():
                return nested.resolve()
        return None
    default = default_pose_model_path()
    return default.resolve() if default.is_file() else None


def mediapipe_pose_ready(
    *,
    explicit: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    return mediapipe_runtime_available() and resolve_pose_model_path(
        explicit=explicit, environ=environ
    ) is not None


def landmark_confidence(landmark: Any) -> float:
    presence = getattr(landmark, "presence", None)
    visibility = getattr(landmark, "visibility", None)
    scores = [float(value) for value in (presence, visibility) if value is not None]
    if not scores or any(not isfinite(value) or not 0 <= value <= 1 for value in scores):
        return 0.0
    return min(scores)


def is_in_frame(x: float, y: float) -> bool:
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def map_pose_landmarks(landmarks: Sequence[Any]) -> dict[str, MappedJoint]:
    mapped: dict[str, MappedJoint] = {}
    for index, label in MEDIAPIPE_INDEX_TO_NOVA.items():
        if index >= len(landmarks):
            continue
        landmark = landmarks[index]
        x = float(landmark.x)
        y = float(landmark.y)
        confidence = landmark_confidence(landmark)
        if confidence < MIN_JOINT_CONFIDENCE or not is_in_frame(x, y):
            continue
        mapped[label] = MappedJoint(label=label, x=x, y=y, confidence=confidence)
    _derive_midpoint(mapped, "neck", "left_shoulder", "right_shoulder")
    _derive_midpoint(mapped, "mid_hip", "left_hip", "right_hip")
    return mapped


def _derive_midpoint(
    mapped: dict[str, MappedJoint],
    target: str,
    left: str,
    right: str,
) -> None:
    start = mapped.get(left)
    end = mapped.get(right)
    if start is None or end is None:
        return
    mapped[target] = MappedJoint(
        label=target,
        x=(start.x + end.x) / 2.0,
        y=(start.y + end.y) / 2.0,
        confidence=min(start.confidence, end.confidence),
    )


def _pose_distance(mapped: Mapping[str, MappedJoint], artist: SkeletonGuidance) -> float | None:
    artist_map = artist.semantic_joint_map()
    distances: list[float] = []
    for label, joint in artist_map.items():
        detected = mapped.get(label)
        if detected is None:
            continue
        distances.append(((detected.x - joint.x) ** 2 + (detected.y - joint.y) ** 2) ** 0.5)
    if not distances:
        return None
    return sum(distances) / len(distances)


def select_person_pose(
    poses: Sequence[Mapping[str, MappedJoint]],
    artist_skeleton: SkeletonGuidance,
) -> Mapping[str, MappedJoint]:
    if not poses:
        raise PoseDetectionError("No person found in the frame.")
    artist_labels = artist_skeleton.semantic_joint_map()
    if not artist_labels:
        if len(poses) > 1:
            raise PoseDetectionError(
                "Multiple people detected; artist guidance is required to select one."
            )
        return poses[0]

    scored: list[tuple[float, Mapping[str, MappedJoint]]] = []
    for pose in poses:
        distance = _pose_distance(pose, artist_skeleton)
        if distance is None:
            continue
        scored.append((distance, pose))
    if not scored:
        raise PoseDetectionError("Detected person does not match artist skeleton labels.")
    scored.sort(key=lambda item: item[0])
    best_distance, best = scored[0]
    if best_distance > ARTIST_MATCH_MAX_DISTANCE:
        raise PoseDetectionError("Detected person does not match artist skeleton proximity.")
    if len(scored) > 1 and scored[1][0] - best_distance < ARTIST_AMBIGUITY_DELTA:
        raise PoseDetectionError(
            "Multiple people are similarly close to the artist skeleton; refusing to guess."
        )
    return best


def _skeleton_from_mapped(
    mapped: Mapping[str, MappedJoint],
    artist_skeleton: SkeletonGuidance,
) -> tuple[SkeletonGuidance, dict[str, float]]:
    joints = [
        SkeletonJoint(x=item.x, y=item.y, label=item.label) for item in mapped.values()
    ]
    by_label = {joint.label: joint for joint in joints if joint.label is not None}
    artist_by_id = {joint.id: joint for joint in artist_skeleton.joints}
    bones: list[SkeletonBone] = []
    for artist_bone in artist_skeleton.bones:
        start_label = artist_by_id[artist_bone.start_joint_id].label
        end_label = artist_by_id[artist_bone.end_joint_id].label
        if start_label in by_label and end_label in by_label:
            bones.append(
                SkeletonBone(
                    start_joint_id=by_label[start_label].id,
                    end_joint_id=by_label[end_label].id,
                )
            )
    confidences = {label: item.confidence for label, item in mapped.items()}
    return SkeletonGuidance(joints=joints, bones=bones), confidences


class MediaPipePoseDetectionCapability:
    """SkeletonDetectionCapability backed by MediaPipe Tasks Pose Landmarker."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        session: _LandmarkerSession | None = None,
        landmarker_factory: LandmarkerFactory | None = None,
        prepare_image: ImagePreparer | None = None,
    ) -> None:
        self._explicit_model = Path(model_path) if model_path is not None else None
        self._session = session
        self._landmarker_factory = landmarker_factory
        self._prepare_image = prepare_image
        self._lock = RLock()
        self._closed = False

    @property
    def provenance(self) -> CapabilityProvenance:
        resolved = resolve_pose_model_path(explicit=self._explicit_model)
        return CapabilityProvenance(
            capability="skeleton_detection",
            adapter="mediapipe_pose_landmarker",
            adapter_version="1.0",
            model_identifier=DEFAULT_POSE_MODEL_NAME,
            device="cpu",
            settings={
                "running_mode": "IMAGE",
                "model_path": str(resolved) if resolved is not None else "",
                "num_poses": MAX_POSES,
            },
        )

    def detect(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        artist_skeleton: SkeletonGuidance,
    ) -> SkeletonDetectionResult:
        del frame_number
        poses = [map_pose_landmarks(landmarks) for landmarks in self._detect_poses(image)]
        selected = select_person_pose(poses, artist_skeleton)
        skeleton, joint_confidences = _skeleton_from_mapped(selected, artist_skeleton)
        return SkeletonDetectionResult(
            skeleton=skeleton,
            joint_confidences=joint_confidences,
            depth_confidences={},
            provenance=self.provenance,
            joint_depths={},
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            session = self._session
            self._session = None
        if session is not None:
            closer = getattr(session, "close", None)
            if callable(closer):
                closer()

    def _detect_poses(self, image: NDArray[np.uint8]) -> list[Sequence[Any]]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise PoseDetectionError("pose detection requires an RGB8 HxWx3 image")
        prepared = image if self._prepare_image is None else self._prepare_image(image)
        result = self._landmarker().detect(prepared)
        landmarks = getattr(result, "pose_landmarks", None) or []
        return list(landmarks)

    def _landmarker(self) -> _LandmarkerSession:
        with self._lock:
            if self._closed:
                raise PoseDetectionError("MediaPipe pose adapter is closed")
            if self._session is None:
                self._session = self._create_session()
            return self._session

    def _create_session(self) -> _LandmarkerSession:
        if self._landmarker_factory is not None:
            model = resolve_pose_model_path(explicit=self._explicit_model)
            if model is None:
                raise PoseDetectionError(
                    "MediaPipe pose model not found. Set NOVA_POSE_MODEL_PATH or place "
                    f"{DEFAULT_POSE_MODEL_NAME} under ~/.nova_layer/models/pose/."
                )
            return self._landmarker_factory(model)
        if not mediapipe_runtime_available():
            raise PoseDetectionError("mediapipe is not installed")
        model = resolve_pose_model_path(explicit=self._explicit_model)
        if model is None:
            raise PoseDetectionError(
                "MediaPipe pose model not found. Set NOVA_POSE_MODEL_PATH or place "
                f"{DEFAULT_POSE_MODEL_NAME} under ~/.nova_layer/models/pose/."
            )
        return _create_official_landmarker(model)


def _create_official_landmarker(model_path: Path) -> _LandmarkerSession:
    mediapipe = importlib.import_module("mediapipe")
    base_options_cls = mediapipe.tasks.BaseOptions
    pose_landmarker = mediapipe.tasks.vision.PoseLandmarker
    options_cls = mediapipe.tasks.vision.PoseLandmarkerOptions
    running_mode = mediapipe.tasks.vision.RunningMode.IMAGE
    kwargs: dict[str, Any] = {"model_asset_path": str(model_path)}
    delegate = getattr(base_options_cls, "Delegate", None)
    if delegate is not None and hasattr(delegate, "CPU"):
        kwargs["delegate"] = delegate.CPU
    options = options_cls(
        base_options=base_options_cls(**kwargs),
        running_mode=running_mode,
        num_poses=MAX_POSES,
        min_pose_detection_confidence=MIN_JOINT_CONFIDENCE,
        min_pose_presence_confidence=MIN_JOINT_CONFIDENCE,
        min_tracking_confidence=MIN_JOINT_CONFIDENCE,
        output_segmentation_masks=False,
    )
    return _OfficialLandmarkerSession(pose_landmarker.create_from_options(options), mediapipe)


class _OfficialLandmarkerSession:
    def __init__(self, landmarker: Any, mediapipe: Any) -> None:
        self._landmarker = landmarker
        self._mediapipe = mediapipe

    def detect(self, image: NDArray[np.uint8]) -> Any:
        rgb = np.ascontiguousarray(image)
        mp_image = self._mediapipe.Image(
            image_format=self._mediapipe.ImageFormat.SRGB,
            data=rgb,
        )
        return self._landmarker.detect(mp_image)

    def close(self) -> None:
        closer = getattr(self._landmarker, "close", None)
        if callable(closer):
            closer()


def create() -> MediaPipePoseDetectionCapability:
    """External-adapter factory for ``NOVA_SKELETON_DETECTOR``."""
    return MediaPipePoseDetectionCapability()
