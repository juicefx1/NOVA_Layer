from __future__ import annotations

import importlib
import os
from collections.abc import Iterator, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.adapters.capabilities.motion_selection import (
    SELECTION_ID,
    MotionAwareSelector,
)
from nova_layer.adapters.capabilities.torch_device import (
    bf16_enabled,
    inference_context,
    offload_to_cpu,
)
from nova_layer.app.temporal_confidence import evaluate_temporal_confidence
from nova_layer.domain.models import CapabilityProvenance
from nova_layer.ports.capabilities import PropagationResult, VideoFrame

ENV_TRACKING_SELECTION = "NOVA_SAM2_TRACKING_SELECTION"
TRACKING_SELECTIONS = ("motion_aware", "sam2")
MOTION_PREDICTOR_TARGET = (
    "nova_layer.adapters.capabilities.sam2_motion_predictor.MotionAwareSam2VideoPredictor"
)


def resolve_tracking_selection(value: str | None = None) -> str:
    selected = (value or os.environ.get(ENV_TRACKING_SELECTION) or "motion_aware").strip().lower()
    if selected not in TRACKING_SELECTIONS:
        raise ValueError(
            f"Tracking selection must be one of {', '.join(TRACKING_SELECTIONS)}: {selected!r}"
        )
    return selected


class Sam2VideoUnavailableError(RuntimeError):
    """Raised when SAM 2 video propagation cannot be initialized."""


class _Tensor(Protocol):
    def cpu(self) -> _Tensor: ...

    def float(self) -> _Tensor: ...

    def numpy(self) -> NDArray[np.float32]: ...


class _Sam2VideoPredictor(Protocol):
    def init_state(
        self,
        video_path: str,
        *,
        offload_video_to_cpu: bool,
        offload_state_to_cpu: bool,
        async_loading_frames: bool,
    ) -> object: ...

    def add_new_mask(
        self, inference_state: object, frame_idx: int, obj_id: int, mask: NDArray[np.bool_]
    ) -> object: ...

    def propagate_in_video(
        self,
        inference_state: object,
        *,
        start_frame_idx: int,
        max_frame_num_to_track: int,
        reverse: bool,
    ) -> Iterator[tuple[int, object, _Tensor]]: ...


class Sam2VideoPropagationCapability:
    """Bidirectional SAM 2.1 tracking from a confirmed NOVA master mask."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        model_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
        device: str = "mps",
        apply_postprocessing: bool = True,
        predictor: _Sam2VideoPredictor | None = None,
        tracking_selection: str | None = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.tracking_selection = resolve_tracking_selection(tracking_selection)
        self.model_config = model_config
        self.device = device
        self.apply_postprocessing = bool(apply_postprocessing)
        self.offload_to_cpu = offload_to_cpu(device)
        self._predictor = predictor

    @property
    def provenance(self) -> CapabilityProvenance:
        try:
            adapter_version = version("SAM-2")
        except PackageNotFoundError:
            adapter_version = "not-installed"
        return CapabilityProvenance(
            capability="temporal_propagation",
            adapter="sam2.1_hiera_video",
            adapter_version=adapter_version,
            model_identifier=self.checkpoint.stem,
            device=self.device,
            settings={
                "video_frames_cpu_offload": self.offload_to_cpu,
                "state_cpu_offload": self.offload_to_cpu,
                "cuda_bf16_autocast": bf16_enabled(self.device),
                "model_postprocessing": self.apply_postprocessing,
                "tracking_selection": (
                    SELECTION_ID if self.tracking_selection == "motion_aware"
                    else "sam2_best_predicted_iou"
                ),
            },
        )

    def _load_predictor(self) -> _Sam2VideoPredictor:
        if self._predictor is not None:
            return self._predictor
        if not self.checkpoint.is_file():
            raise Sam2VideoUnavailableError(f"SAM 2 checkpoint not found: {self.checkpoint}")
        try:
            build_module = importlib.import_module("sam2.build_sam")
            predictor = build_module.build_sam2_video_predictor(
                self.model_config,
                str(self.checkpoint),
                device=self.device,
                apply_postprocessing=self.apply_postprocessing,
                vos_optimized=False,
                hydra_overrides_extra=(
                    [f"++model._target_={MOTION_PREDICTOR_TARGET}"]
                    if self.tracking_selection == "motion_aware"
                    else []
                ),
            )
            self._predictor = cast(_Sam2VideoPredictor, predictor)
        except Exception as exc:
            message = f"Could not initialize SAM 2 video predictor on {self.device}: {exc}"
            raise Sam2VideoUnavailableError(message) from exc
        return self._predictor

    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
    ) -> list[PropagationResult]:
        return self.propagate_with_corrections(
            master_frame=master_frame,
            target_frames=target_frames,
            reference_mask=reference_mask,
            reference_mask_data=reference_mask_data,
            frames=frames,
            correction_masks={},
        )

    def propagate_with_corrections(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
        correction_masks: Mapping[int, NDArray[np.uint8]],
    ) -> list[PropagationResult]:
        del reference_mask
        ordered = sorted(frames, key=lambda item: item.frame_number)
        frame_numbers = [item.frame_number for item in ordered]
        if not ordered or master_frame not in frame_numbers:
            raise ValueError("Video propagation requires a frame sequence containing the master.")
        if any(
            right != left + 1 for left, right in zip(frame_numbers, frame_numbers[1:], strict=False)
        ):
            raise ValueError("Video propagation requires a continuous Shot Range.")
        if not set(target_frames).issubset(frame_numbers):
            raise ValueError("Every propagation target must exist in the supplied Shot Range.")
        height, width = ordered[0].image.shape[:2]
        if reference_mask_data.shape != (height, width):
            raise ValueError("The confirmed master mask must match the video frame dimensions.")
        if any(item.image.shape != (height, width, 3) for item in ordered):
            raise ValueError("All video frames must have identical RGB dimensions.")
        if master_frame in correction_masks or not set(correction_masks).issubset(frame_numbers):
            raise ValueError("Correction keyframes must be non-master frames in the Shot Range.")
        if any(mask.shape != (height, width) for mask in correction_masks.values()):
            raise ValueError("Every correction mask must match the video frame dimensions.")

        predictor = self._load_predictor()
        with TemporaryDirectory(prefix="nova_sam2_frames_") as directory, inference_context(
            self.device
        ):
            frame_directory = Path(directory)
            for index, frame in enumerate(ordered):
                Image.fromarray(frame.image, mode="RGB").save(
                    frame_directory / f"{index:06d}.jpg", quality=95, subsampling=0
                )
            state = predictor.init_state(
                str(frame_directory),
                offload_video_to_cpu=self.offload_to_cpu,
                offload_state_to_cpu=self.offload_to_cpu,
                async_loading_frames=False,
            )
            master_index = frame_numbers.index(master_frame)
            predictor.add_new_mask(
                state, master_index, 1, np.asarray(reference_mask_data > 0, dtype=np.bool_)
            )
            for frame_number in sorted(correction_masks):
                predictor.add_new_mask(
                    state,
                    frame_numbers.index(frame_number),
                    1,
                    np.asarray(correction_masks[frame_number] > 0, dtype=np.bool_),
                )
            index_to_frame = dict(enumerate(frame_numbers))
            conditioning = {master_index: reference_mask_data > 0} | {
                frame_numbers.index(number): correction_masks[number] > 0
                for number in correction_masks
            }
            collected: dict[int, PropagationResult] = {}
            self._collect_direction(
                predictor,
                state,
                master_index,
                False,
                index_to_frame,
                set(target_frames),
                collected,
                reference_mask_data > 0,
                conditioning,
            )
            self._collect_direction(
                predictor,
                state,
                master_index,
                True,
                index_to_frame,
                set(target_frames),
                collected,
                reference_mask_data > 0,
                conditioning,
            )
        return [collected[frame] for frame in sorted(collected)]

    def _collect_direction(
        self,
        predictor: _Sam2VideoPredictor,
        state: object,
        master_index: int,
        reverse: bool,
        index_to_frame: dict[int, int],
        target_frames: set[int],
        collected: dict[int, PropagationResult],
        reference_mask: NDArray[np.bool_],
        conditioning: Mapping[int, NDArray[np.bool_]] | None = None,
    ) -> None:
        selector: MotionAwareSelector | None = None
        if self.tracking_selection == "motion_aware" and hasattr(
            predictor, "nova_motion_selector"
        ):
            selector = MotionAwareSelector()
            selector.reset(reference_mask)
        conditioning = conditioning or {}
        try:
            if selector is not None:
                predictor.nova_motion_selector = selector  # type: ignore[attr-defined]
            self._collect_direction_frames(
                predictor, state, master_index, reverse, index_to_frame, target_frames,
                collected, reference_mask, conditioning, selector,
            )
        finally:
            if selector is not None:
                predictor.nova_motion_selector = None  # type: ignore[attr-defined]

    def _collect_direction_frames(
        self,
        predictor: _Sam2VideoPredictor,
        state: object,
        master_index: int,
        reverse: bool,
        index_to_frame: dict[int, int],
        target_frames: set[int],
        collected: dict[int, PropagationResult],
        reference_mask: NDArray[np.bool_],
        conditioning: Mapping[int, NDArray[np.bool_]],
        selector: MotionAwareSelector | None,
    ) -> None:
        iterator = predictor.propagate_in_video(
            state,
            start_frame_idx=master_index,
            max_frame_num_to_track=len(index_to_frame),
            reverse=reverse,
        )
        previous_mask = reference_mask
        reference_area = max(1, int(reference_mask.sum()))
        decisions = 0
        for local_index, _, mask_logits in iterator:
            motion_override = False
            if selector is not None:
                if selector.stats.decisions > decisions:
                    motion_override = selector.stats.last_override
                decisions = selector.stats.decisions
                if local_index in conditioning:
                    # Artist-confirmed masks re-anchor the motion prior before the next frame.
                    selector.reanchor(conditioning[local_index])
            # bfloat16 (CUDA autocast) tensors cannot convert to NumPy directly.
            tensor = mask_logits.float() if hasattr(mask_logits, "float") else mask_logits
            logits = np.asarray(tensor.cpu().numpy()[0], dtype=np.float32).squeeze()
            mask_bool = np.asarray(logits > 0, dtype=np.bool_)
            confidence = evaluate_temporal_confidence(logits, reference_mask, previous_mask)
            previous_mask = mask_bool
            frame_number = index_to_frame.get(local_index)
            if frame_number is None or local_index == master_index:
                continue
            mask = np.asarray(mask_bool, dtype=np.uint8) * 255
            provenance = self.provenance.model_copy(
                update={
                    "settings": self.provenance.settings
                    | {
                        "logit_certainty": confidence.logit_certainty,
                        "master_area_consistency": confidence.master_area_consistency,
                        "transition_area_consistency": confidence.transition_area_consistency,
                        "transition_mask_iou": confidence.transition_mask_iou,
                        "motion_override": motion_override,
                    }
                }
            )
            collected[frame_number] = PropagationResult(
                frame_number=frame_number,
                mask_reference=f"masks/frame_{frame_number:06d}.png",
                mask=mask,
                confidence=confidence.score,
                provenance=provenance,
                is_validation_target=frame_number in target_frames,
                visible=bool(mask_bool.any()),
                area_ratio=float(int(mask_bool.sum()) / reference_area),
            )
