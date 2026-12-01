from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from nova_layer.adapters.capabilities.browser_depth_pose import (
    BrowserDepthPoseDetectionCapability,
)
from nova_layer.adapters.capabilities.browser_depth_pose_http import (
    LocalDepthPoseHttpProvider,
)
from nova_layer.adapters.capabilities.comfyui_sam3_video import (
    TRACKER_COMFYUI_SAM3,
    ComfyUISam3PropagationCapability,
    ComfyUISam3UnavailableError,
    selected_tracker,
)
from nova_layer.adapters.capabilities.mediapipe_pose import (
    MediaPipePoseDetectionCapability,
    mediapipe_pose_ready,
)
from nova_layer.adapters.capabilities.mock import (
    MockPropagationCapability,
    MockSegmentationCapability,
    MockSkeletonDetectionCapability,
    MockSkeletonTrackingCapability,
)
from nova_layer.adapters.capabilities.sam2_image import Sam2ImageSegmentationCapability
from nova_layer.adapters.capabilities.sam2_video import Sam2VideoPropagationCapability
from nova_layer.adapters.capabilities.torch_device import (
    TorchDevice,
    TorchDeviceError,
    resolve_torch_device,
)
from nova_layer.adapters.capabilities.validated_skeleton import (
    ValidatedSkeletonTrackingCapability,
)
from nova_layer.adapters.capabilities.validated_skeleton_detection import (
    ValidatedSkeletonDetectionCapability,
)
from nova_layer.ports.capabilities import (
    InteractiveSegmentationCapability,
    SkeletonDetectionCapability,
    SkeletonTrackingCapability,
    TemporalPropagationCapability,
)


@dataclass(frozen=True, slots=True)
class SegmentationSelection:
    capability: InteractiveSegmentationCapability
    mode: str
    message: str
    checkpoint: Path | None = None


@dataclass(frozen=True, slots=True)
class PropagationSelection:
    capability: TemporalPropagationCapability
    mode: str
    message: str
    checkpoint: Path | None = None


@dataclass(frozen=True, slots=True)
class SkeletonTrackingSelection:
    capability: SkeletonTrackingCapability
    mode: str
    message: str
    adapter_spec: str | None = None


@dataclass(frozen=True, slots=True)
class SkeletonDetectionSelection:
    capability: SkeletonDetectionCapability
    mode: str
    message: str
    adapter_spec: str | None = None


def load_skeleton_adapter(spec: str) -> SkeletonTrackingCapability:
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("expected 'python.module:factory'")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    capability = factory()
    if not callable(getattr(capability, "track", None)):
        raise TypeError("factory result does not implement track()")
    provenance = getattr(capability, "provenance", None)
    if provenance is None or provenance.capability != "skeleton_tracking":
        raise TypeError("adapter provenance must declare skeleton_tracking")
    return ValidatedSkeletonTrackingCapability(cast(SkeletonTrackingCapability, capability))


def load_skeleton_detection_adapter(spec: str) -> SkeletonDetectionCapability:
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("expected 'python.module:factory'")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    capability = factory()
    if not callable(getattr(capability, "detect", None)):
        raise TypeError("factory result does not implement detect()")
    provenance = getattr(capability, "provenance", None)
    if provenance is None or provenance.capability != "skeleton_detection":
        raise TypeError("adapter provenance must declare skeleton_detection")
    return ValidatedSkeletonDetectionCapability(cast(SkeletonDetectionCapability, capability))


def select_skeleton_detection() -> SkeletonDetectionSelection:
    requested_mode = os.environ.get("NOVA_AI_MODE", "auto").lower()
    adapter_spec = os.environ.get("NOVA_SKELETON_DETECTOR", "").strip()
    bridge_url = os.environ.get("NOVA_DEPTH_POSE_BRIDGE_URL", "").strip()
    if requested_mode == "mock":
        return SkeletonDetectionSelection(
            capability=MockSkeletonDetectionCapability(),
            mode="mock",
            message="Mock pose detection explicitly selected by NOVA_AI_MODE.",
        )
    if adapter_spec:
        try:
            capability = load_skeleton_detection_adapter(adapter_spec)
        except Exception as exc:
            if requested_mode == "skeleton":
                raise RuntimeError(
                    f"Skeleton detector '{adapter_spec}' could not be loaded: {exc}"
                ) from exc
            return SkeletonDetectionSelection(
                capability=MockSkeletonDetectionCapability(),
                mode="mock",
                message=f"Mock pose detection active; detector unavailable: {exc}.",
                adapter_spec=adapter_spec,
            )
        return SkeletonDetectionSelection(
            capability=capability,
            mode="external",
            message=f"External skeleton detector ready: {adapter_spec}.",
            adapter_spec=adapter_spec,
        )
    if bridge_url:
        try:
            capability = ValidatedSkeletonDetectionCapability(
                BrowserDepthPoseDetectionCapability(LocalDepthPoseHttpProvider(bridge_url))
            )
        except Exception as exc:
            if requested_mode == "skeleton":
                raise RuntimeError(
                    f"Depth/pose bridge '{bridge_url}' could not be configured: {exc}"
                ) from exc
            return SkeletonDetectionSelection(
                capability=MockSkeletonDetectionCapability(),
                mode="mock",
                message=f"Mock pose detection active; depth/pose bridge unavailable: {exc}.",
                adapter_spec=bridge_url,
            )
        return SkeletonDetectionSelection(
            capability=capability,
            mode="browser_bridge",
            message=f"Local depth/pose browser bridge ready: {bridge_url}.",
            adapter_spec=bridge_url,
        )
    if mediapipe_pose_ready():
        model = MediaPipePoseDetectionCapability()
        resolved = model.provenance.settings.get("model_path") or "local pose model"
        return SkeletonDetectionSelection(
            capability=ValidatedSkeletonDetectionCapability(model),
            mode="mediapipe_pose",
            message=f"MediaPipe Pose Landmarker ready (CPU): {resolved}.",
            adapter_spec="nova_layer.adapters.capabilities.mediapipe_pose:create",
        )
    if requested_mode == "skeleton":
        raise RuntimeError(
            "Skeleton detection was explicitly requested but no real detector is available "
            "(set NOVA_SKELETON_DETECTOR, NOVA_DEPTH_POSE_BRIDGE_URL, or install mediapipe "
            "with a local pose_landmarker_lite.task)."
        )
    return SkeletonDetectionSelection(
        capability=MockSkeletonDetectionCapability(),
        mode="mock",
        message="Mock pose detection active; no external detector configured.",
    )


def select_skeleton_tracking() -> SkeletonTrackingSelection:
    requested_mode = os.environ.get("NOVA_AI_MODE", "auto").lower()
    adapter_spec = os.environ.get("NOVA_SKELETON_ADAPTER", "").strip()
    if requested_mode == "mock":
        return SkeletonTrackingSelection(
            capability=MockSkeletonTrackingCapability(),
            mode="mock",
            message="Mock skeleton tracking explicitly selected by NOVA_AI_MODE.",
        )
    if adapter_spec:
        try:
            capability = load_skeleton_adapter(adapter_spec)
        except Exception as exc:
            if requested_mode == "skeleton":
                raise RuntimeError(
                    f"Skeleton adapter '{adapter_spec}' could not be loaded: {exc}"
                ) from exc
            return SkeletonTrackingSelection(
                capability=MockSkeletonTrackingCapability(),
                mode="mock",
                message=f"Mock skeleton tracking active; adapter unavailable: {exc}.",
                adapter_spec=adapter_spec,
            )
        return SkeletonTrackingSelection(
            capability=capability,
            mode="external",
            message=f"External skeleton adapter ready: {adapter_spec}.",
            adapter_spec=adapter_spec,
        )
    if requested_mode == "skeleton":
        raise RuntimeError(
            "Skeleton tracking was explicitly requested but NOVA_SKELETON_ADAPTER is not set."
        )
    return SkeletonTrackingSelection(
        capability=MockSkeletonTrackingCapability(),
        mode="mock",
        message="Mock skeleton tracking active; no external adapter configured.",
    )


_CHECKPOINT_PREFERENCE = ("large", "base_plus", "small", "tiny")


def _models_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "03_AI" / "models"


def default_checkpoint(device: str | None = None) -> Path:
    """SAM 2.1 checkpoint: ``NOVA_SAM2_CHECKPOINT``, else a platform default.

    On CUDA the largest installed SAM 2.1 checkpoint is used (an NVIDIA GPU runs Large
    interactively); elsewhere Tiny, which stays responsive on Apple MPS.
    """
    configured = os.environ.get("NOVA_SAM2_CHECKPOINT")
    if configured:
        return Path(configured).expanduser()
    models = _models_dir()
    if device == "cuda":
        for size in _CHECKPOINT_PREFERENCE:
            candidate = models / f"sam2.1_hiera_{size}.pt"
            if candidate.is_file():
                return candidate
    return models / "sam2.1_hiera_tiny.pt"


@dataclass(frozen=True, slots=True)
class _Sam2Runtime:
    checkpoint: Path
    model_config: str | None
    device: TorchDevice | None
    problems: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return not self.problems


def _sam2_runtime() -> _Sam2Runtime:
    problems: list[str] = []
    device: TorchDevice | None = None
    sam2_available = False
    device_error = False
    try:
        torch = importlib.import_module("torch")
        sam2_available = importlib.util.find_spec("sam2") is not None
        device = resolve_torch_device(torch)
    except TorchDeviceError as exc:
        problems.append(str(exc))
        device_error = True
    except Exception:
        sam2_available = False
    checkpoint = default_checkpoint(device.name if device else None)
    model_config = None
    if not checkpoint.is_file():
        problems.append("checkpoint")
    else:
        try:
            model_config = sam2_model_config_for_checkpoint(checkpoint)
        except ValueError as exc:
            problems.append(str(exc))
    if not sam2_available:
        problems.append("SAM-2 package")
    if device is None and not device_error:
        problems.append(
            "GPU access (NVIDIA CUDA or Apple MPS; NOVA_TORCH_DEVICE=cpu forces CPU)"
        )
    return _Sam2Runtime(checkpoint, model_config, device, tuple(problems))


def sam2_model_label(checkpoint: Path | None) -> str:
    if checkpoint is None:
        return "SAM 2.1"
    stem = checkpoint.stem.lower()
    if not stem.startswith("sam2.1_hiera_"):
        return checkpoint.stem
    return "SAM 2.1 " + stem.removeprefix("sam2.1_hiera_").replace("_", " ").title()


_SAM2_1_CONFIGS = {
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}


def sam2_model_config_for_checkpoint(checkpoint: Path) -> str:
    """Select the matching SAM 2.1 architecture, never silently load a large model as tiny."""
    configured = os.environ.get("NOVA_SAM2_MODEL_CONFIG", "").strip()
    if configured:
        return configured
    name = checkpoint.stem.lower()
    for size, config in _SAM2_1_CONFIGS.items():
        if name.endswith(f"sam2.1_hiera_{size}"):
            return config
    raise ValueError(
        "Unrecognized SAM 2.1 checkpoint name; set NOVA_SAM2_MODEL_CONFIG "
        "to the matching installed SAM-2 config."
    )


def _with_person_snap(
    sam2: InteractiveSegmentationCapability,
) -> tuple[InteractiveSegmentationCapability, str, str]:
    """Wrap SAM 2 clicks with person snap (NOVA_PERSON_SELECT: auto | on | off)."""
    from nova_layer.adapters.capabilities.comfyui_sam3_detect import ComfyUISam3PersonDetector
    from nova_layer.adapters.capabilities.person_snap_segmentation import (
        ENV_PERSON_SELECT,
        PersonSnapSegmentation,
    )

    setting = os.environ.get(ENV_PERSON_SELECT, "auto").lower()
    if setting not in {"auto", "on", "off"}:
        raise RuntimeError(f"{ENV_PERSON_SELECT} must be auto, on or off (got {setting!r}).")
    if setting == "off":
        return sam2, "", f"Person snap off ({ENV_PERSON_SELECT}=off)."
    detector = ComfyUISam3PersonDetector()
    try:
        detector.ensure_ready()
    except ComfyUISam3UnavailableError as exc:
        if setting == "on":
            raise RuntimeError(
                f"Person snap was requested ({ENV_PERSON_SELECT}=on) but SAM 3.1 detection in "
                f"ComfyUI is not ready: {exc}"
            ) from exc
        return sam2, "", f"Person snap off: SAM 3.1 detection in ComfyUI not ready ({exc})."
    return (
        PersonSnapSegmentation(sam2, detector),
        "_person_snap",
        "Person snap on: a click on a person selects the whole person (SAM 3.1).",
    )


def _with_identity_recheck(
    tracker: Sam2VideoPropagationCapability,
) -> tuple[TemporalPropagationCapability, str, str]:
    """Wrap SAM 2 tracking with periodic person re-detection (NOVA_IDENTITY_RECHECK: off | on)."""
    from nova_layer.adapters.capabilities.comfyui_sam3_detect import ComfyUISam3PersonDetector
    from nova_layer.adapters.capabilities.identity_recheck_propagation import (
        ENV_IDENTITY_RECHECK,
        IdentityRecheckPropagation,
        recheck_every,
        recheck_max,
    )

    setting = os.environ.get(ENV_IDENTITY_RECHECK, "off").lower()
    if setting not in {"on", "off"}:
        raise RuntimeError(f"{ENV_IDENTITY_RECHECK} must be on or off (got {setting!r}).")
    if setting == "off":
        return tracker, "", ""
    every = recheck_every()
    # no per-instance refinement: ~10x faster on crowd frames, same person (IoU 0.99), and the
    # re-check only needs the person's extent, not a finished edge
    detector = ComfyUISam3PersonDetector(refine_iterations=0)
    try:
        detector.ensure_ready()
    except ComfyUISam3UnavailableError as exc:
        # Explicit opt-in: never silently track without the requested re-check.
        raise RuntimeError(
            f"Identity re-check was requested ({ENV_IDENTITY_RECHECK}=on) but SAM 3.1 detection "
            f"in ComfyUI is not ready: {exc}"
        ) from exc
    return (
        IdentityRecheckPropagation(
            tracker, detector, every=every, max_corrections=recheck_max()
        ),
        "_identity_recheck",
        f" Identity re-check on: person detection every {every} frames corrects the track.",
    )


def select_interactive_segmentation() -> SegmentationSelection:
    requested_mode = os.environ.get("NOVA_AI_MODE", "auto").lower()
    if requested_mode == "mock":
        return SegmentationSelection(
            capability=MockSegmentationCapability(),
            mode="mock",
            message="Mock Mode explicitly selected by NOVA_AI_MODE.",
        )

    runtime = _sam2_runtime()
    if runtime.ready and runtime.device is not None and runtime.model_config:
        sam2 = Sam2ImageSegmentationCapability(
            runtime.checkpoint, model_config=runtime.model_config, device=runtime.device.name
        )
        message = (
            f"{sam2_model_label(runtime.checkpoint)} ready on {runtime.device.label} "
            f"({runtime.checkpoint.name})."
        )
        capability, snap_mode, snap_message = _with_person_snap(sam2)
        return SegmentationSelection(
            capability=capability,
            mode=f"sam2_{runtime.device.name}{snap_mode}",
            message=f"{message} {snap_message}",
            checkpoint=runtime.checkpoint,
        )
    reason = ", ".join(runtime.problems) or "runtime compatibility"
    if requested_mode == "sam2":
        raise RuntimeError(f"SAM 2 was explicitly requested but is not ready: {reason}.")
    return SegmentationSelection(
        capability=MockSegmentationCapability(),
        mode="mock",
        message=f"Mock Mode active; unavailable: {reason}.",
        checkpoint=runtime.checkpoint,
    )


def select_temporal_propagation() -> PropagationSelection:
    requested_mode = os.environ.get("NOVA_AI_MODE", "auto").lower()
    if requested_mode == "mock":
        return PropagationSelection(
            capability=MockPropagationCapability(),
            mode="mock",
            message="Mock Mode explicitly selected by NOVA_AI_MODE.",
        )

    if selected_tracker() == TRACKER_COMFYUI_SAM3:
        # Explicit opt-in (NOVA_TRACKER=comfyui_sam3): never fall back to SAM 2 or Mock.
        sam3 = ComfyUISam3PropagationCapability()
        try:
            checkpoint = sam3.ensure_ready()
        except ComfyUISam3UnavailableError as exc:
            raise RuntimeError(
                f"SAM 3 via ComfyUI was explicitly requested but is not ready: {exc}"
            ) from exc
        return PropagationSelection(
            capability=sam3,
            mode=f"comfyui_sam3_{sam3.provenance.device}",
            message=(
                f"SAM 3 video tracking via ComfyUI ready on {sam3.provenance.device} "
                f"({checkpoint}, {sam3.client.base_url})."
            ),
        )

    runtime = _sam2_runtime()
    if runtime.ready and runtime.device is not None and runtime.model_config:
        tracker, recheck_mode, recheck_message = _with_identity_recheck(
            Sam2VideoPropagationCapability(
                runtime.checkpoint, model_config=runtime.model_config, device=runtime.device.name
            )
        )
        return PropagationSelection(
            capability=tracker,
            mode=f"sam2_video_{runtime.device.name}{recheck_mode}",
            message=(
                f"{sam2_model_label(runtime.checkpoint)} video propagation ready on "
                f"{runtime.device.label} ({runtime.checkpoint.name}).{recheck_message}"
            ),
            checkpoint=runtime.checkpoint,
        )
    reason = ", ".join(runtime.problems) or "runtime compatibility"
    if requested_mode == "sam2":
        raise RuntimeError(
            f"SAM 2 video propagation was explicitly requested but is not ready: {reason}."
        )
    return PropagationSelection(
        capability=MockPropagationCapability(),
        mode="mock",
        message=f"Mock propagation active; unavailable: {reason}.",
        checkpoint=runtime.checkpoint,
    )

