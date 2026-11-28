"""SAM 3 / 3.1 video tracking run inside ComfyUI (core ``SAM3_VideoTrack`` node).

Optional tracker selected with ``NOVA_TRACKER=comfyui_sam3``; SAM 2.1 stays the default.
Same contract as ``Sam2VideoPropagationCapability``: a confirmed master mask (plus optional
artist correction keyframes) is propagated over a continuous Shot Range in both directions.

ComfyUI's tracker only runs forward from a mask on its first frame, so NOVA:

1. gives each frame to its nearest keyframe (master or correction);
2. runs one forward pass from each keyframe up to its last frame and one pass over the
   reversed frames down to its first frame;
3. splits long passes into chunks of ``chunk_frames`` (default 7, see DEFAULT_CHUNK_FRAMES);
   a new chunk starts from the last
   mask of the previous one (tracker memory restarts there — recorded in provenance).

Masks come back as 8-bit images of SAM's upsampled mask; NOVA thresholds them at 0.5.
Confidence uses the same temporal score as SAM 2, with pseudo-logits from that soft mask
(``confidence_source: soft_mask`` in provenance).
"""

from __future__ import annotations

import io
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.adapters.comfyui.client import ComfyUICancelled, ComfyUIClient, ComfyUIError
from nova_layer.adapters.comfyui.workflows import (
    REQUIRED_SAM3_NODES,
    SAM3_MODEL_FOLDER,
    sam3_track_graph,
)
from nova_layer.app.temporal_confidence import evaluate_temporal_confidence
from nova_layer.domain.models import CapabilityProvenance
from nova_layer.ports.capabilities import PropagationResult, VideoFrame

ENV_TRACKER = "NOVA_TRACKER"
ENV_COMFYUI_SAM3_CHECKPOINT = "NOVA_COMFYUI_SAM3_CHECKPOINT"
ENV_COMFYUI_SAM3_CHUNK = "NOVA_COMFYUI_SAM3_CHUNK"
TRACKER_SAM2 = "sam2"
TRACKER_COMFYUI_SAM3 = "comfyui_sam3"
TRACKERS = (TRACKER_SAM2, TRACKER_COMFYUI_SAM3)
# Measured 2026-11-28 (ComfyUI 0.46, SAM 3.1 multiplex fp16, MPS): with only an initial mask,
# SAM3_VideoTrack tracks frames 0-6 well (IoU 0.97-0.99 vs keyed truth) and returns empty masks
# from frame 7 on (= the tracker's num_maskmem) on both benchmark clips. Chunks of 7 frames
# (seed + 6) stay inside that window; each chunk restarts from the previous chunk's last mask.
DEFAULT_CHUNK_FRAMES = 7
ADAPTER_ID = "comfyui_sam3_video"
GRAPH_ID = "sam3_track_graph_v1"


class ComfyUISam3UnavailableError(RuntimeError):
    """ComfyUI, its SAM 3 nodes or a SAM 3 checkpoint is not available."""


def selected_tracker(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    value = env.get(ENV_TRACKER, "").strip().lower() or TRACKER_SAM2
    if value not in TRACKERS:
        raise ValueError(f"{ENV_TRACKER} must be one of {', '.join(TRACKERS)}; got {value!r}")
    return value


def choose_sam3_checkpoint(names: Sequence[str]) -> str | None:
    """Prefer SAM 3.1 over SAM 3 among the checkpoints ComfyUI lists."""
    def compact(name: str) -> str:
        return name.lower().replace("_", "").replace("-", "")

    candidates = [name for name in names if "sam3" in compact(name)]
    if not candidates:
        return None

    def rank(name: str) -> tuple[int, str]:
        lowered = name.lower()
        return (0 if "3.1" in lowered or "3_1" in lowered or "31" in lowered else 1, lowered)

    return min(candidates, key=rank)


def assign_keyframes(count: int, keyframes: Sequence[int]) -> dict[int, tuple[int, int]]:
    """Map each keyframe index to the [first, last] index range it owns (nearest wins)."""
    ordered = sorted(set(keyframes))
    spans: dict[int, tuple[int, int]] = {}
    for position, key in enumerate(ordered):
        first = 0 if position == 0 else (ordered[position - 1] + key) // 2 + 1
        last = count - 1 if position == len(ordered) - 1 else (key + ordered[position + 1]) // 2
        spans[key] = (first, last)
    return spans


def chunk_path(path: Sequence[int], chunk_frames: int) -> list[list[int]]:
    """Split a pass (keyframe first) into chunks that overlap by one frame."""
    if len(path) <= 1:
        return []
    step = max(1, chunk_frames - 1)
    chunks = []
    start = 0
    while start < len(path) - 1:
        chunks.append(list(path[start:start + step + 1]))
        start += step
    return chunks


def _png(array: NDArray[np.uint8], mode: str) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


class ComfyUISam3PropagationCapability:
    """Bidirectional SAM 3 tracking from a confirmed NOVA master mask, via ComfyUI."""

    def __init__(
        self,
        *,
        client: ComfyUIClient | None = None,
        checkpoint_name: str | None = None,
        chunk_frames: int | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        env = environ if environ is not None else os.environ
        self._client = client or ComfyUIClient(environ=env)
        self._requested = (checkpoint_name or env.get(ENV_COMFYUI_SAM3_CHECKPOINT, "")).strip()
        raw_chunk = str(chunk_frames) if chunk_frames is not None else env.get(
            ENV_COMFYUI_SAM3_CHUNK, ""
        ).strip()
        try:
            self.chunk_frames = int(raw_chunk) if raw_chunk else DEFAULT_CHUNK_FRAMES
        except ValueError as exc:
            raise ValueError(f"{ENV_COMFYUI_SAM3_CHUNK} must be an integer") from exc
        if self.chunk_frames < 2:
            raise ValueError(f"{ENV_COMFYUI_SAM3_CHUNK} must be at least 2")
        self._checkpoint: str | None = None
        self._server: dict[str, Any] = {}
        self._prefix = f"sam3_{self._client.client_id}"

    @property
    def client(self) -> ComfyUIClient:
        return self._client

    def ensure_ready(self) -> str:
        if self._checkpoint is not None:
            return self._checkpoint
        try:
            stats = self._client.system_stats()
            missing = [node for node in REQUIRED_SAM3_NODES if not self._client.has_node(node)]
            if missing:
                raise ComfyUISam3UnavailableError(
                    "ComfyUI lacks core nodes " + ", ".join(missing)
                    + " (update ComfyUI to v0.34 or newer)"
                )
            names = self._client.list_models(SAM3_MODEL_FOLDER)
        except ComfyUIError as exc:
            raise ComfyUISam3UnavailableError(exc.message) from exc
        if self._requested:
            if self._requested not in names:
                raise ComfyUISam3UnavailableError(
                    f"ComfyUI has no {SAM3_MODEL_FOLDER}/{self._requested}"
                )
            chosen: str | None = self._requested
        else:
            chosen = choose_sam3_checkpoint(names)
        if chosen is None:
            raise ComfyUISam3UnavailableError(
                f"no SAM 3 checkpoint in ComfyUI models/{SAM3_MODEL_FOLDER}/ "
                "(see 05_Documents/User/COMFYUI_INTEGRATION.md)"
            )
        system = stats.get("system") if isinstance(stats.get("system"), dict) else {}
        devices = stats.get("devices") if isinstance(stats.get("devices"), list) else []
        first = devices[0] if devices and isinstance(devices[0], dict) else {}
        self._server = {
            "version": str((system or {}).get("comfyui_version") or "unknown"),
            "device": str(first.get("type", "unknown")),
        }
        self._checkpoint = chosen
        return chosen

    @property
    def provenance(self) -> CapabilityProvenance:
        return CapabilityProvenance(
            capability="temporal_propagation",
            adapter=ADAPTER_ID,
            adapter_version=str(self._server.get("version", "unknown")),
            model_identifier=self._checkpoint,
            device=str(self._server.get("device", "unknown")),
            settings={
                "runtime": "comfyui",
                "graph": GRAPH_ID,
                "chunk_frames": self.chunk_frames,
                "confidence_source": "soft_mask",
                "mask_bit_depth": 8,
            },
        )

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
        numbers = [item.frame_number for item in ordered]
        if not ordered or master_frame not in numbers:
            raise ValueError("Video propagation requires a frame sequence containing the master.")
        if any(right != left + 1 for left, right in zip(numbers, numbers[1:], strict=False)):
            raise ValueError("Video propagation requires a continuous Shot Range.")
        if not set(target_frames).issubset(numbers):
            raise ValueError("Every propagation target must exist in the supplied Shot Range.")
        height, width = ordered[0].image.shape[:2]
        if reference_mask_data.shape != (height, width):
            raise ValueError("The confirmed master mask must match the video frame dimensions.")
        if any(item.image.shape != (height, width, 3) for item in ordered):
            raise ValueError("All video frames must have identical RGB dimensions.")
        if master_frame in correction_masks or not set(correction_masks).issubset(numbers):
            raise ValueError("Correction keyframes must be non-master frames in the Shot Range.")
        if any(mask.shape != (height, width) for mask in correction_masks.values()):
            raise ValueError("Every correction mask must match the video frame dimensions.")

        self.ensure_ready()
        reference = reference_mask_data > 0
        keyed: dict[int, NDArray[np.bool_]] = {numbers.index(master_frame): reference}
        for corrected_frame, corrected_mask in correction_masks.items():
            keyed[numbers.index(corrected_frame)] = corrected_mask > 0

        soft: dict[int, NDArray[np.float32]] = {}
        restarts: set[int] = set()  # first frame after a chunk boundary (memory restart)
        for key, (first, last) in assign_keyframes(len(ordered), list(keyed)).items():
            for path in (list(range(key, last + 1)), list(range(key, first - 1, -1))):
                seed: NDArray[np.float32] = keyed[key].astype(np.float32)
                for chunk_number, chunk in enumerate(chunk_path(path, self.chunk_frames)):
                    tracked = self._track(ordered, chunk, seed)
                    for index, soft_mask in zip(chunk[1:], tracked[1:], strict=True):
                        soft[index] = soft_mask
                    if chunk_number > 0:
                        restarts.add(chunk[1])
                    seed = tracked[-1]

        targets = set(target_frames)
        results: list[PropagationResult] = []
        base = self.provenance
        reference_area = max(1, int(reference.sum()))
        # Confidence compares each frame with its neighbour toward its keyframe.
        for index in sorted(soft):
            key = min(keyed, key=lambda k: (abs(k - index), k))
            neighbour = index - 1 if index > key else index + 1
            previous = keyed[neighbour] if neighbour in keyed else soft[neighbour] >= 0.5
            probability = np.clip(soft[index], 1e-4, 1.0 - 1e-4)
            logits = np.log(probability / (1.0 - probability)).astype(np.float32)
            confidence = evaluate_temporal_confidence(logits, reference, previous)
            mask_bool = soft[index] >= 0.5
            frame_number = numbers[index]
            results.append(
                PropagationResult(
                    frame_number=frame_number,
                    mask_reference=f"masks/frame_{frame_number:06d}.png",
                    mask=np.asarray(mask_bool, dtype=np.uint8) * 255,
                    confidence=confidence.score,
                    provenance=base.model_copy(update={"settings": base.settings | {
                        "logit_certainty": confidence.logit_certainty,
                        "master_area_consistency": confidence.master_area_consistency,
                        "transition_area_consistency": confidence.transition_area_consistency,
                        "transition_mask_iou": confidence.transition_mask_iou,
                        "chunk_restart": index in restarts,
                    }}),
                    is_validation_target=frame_number in targets,
                    visible=bool(mask_bool.any()),
                    area_ratio=float(int(mask_bool.sum()) / reference_area),
                )
            )
        return results

    def _track(
        self,
        ordered: Sequence[VideoFrame],
        chunk: Sequence[int],
        seed: NDArray[np.float32],
    ) -> list[NDArray[np.float32]]:
        """Run SAM3_VideoTrack over ``chunk`` (frame indices, seed on the first)."""
        checkpoint = self.ensure_ready()
        height, width = seed.shape
        try:
            refs = [
                self._client.upload_image(
                    _png(ordered[index].image, "RGB"), f"{self._prefix}_{slot:04d}.png"
                )
                for slot, index in enumerate(chunk)
            ]
            mask_ref = self._client.upload_image(
                _png(np.where(seed >= 0.5, 255, 0).astype(np.uint8), "L"),
                f"{self._prefix}_seed.png",
            )
            outputs = self._client.run(sam3_track_graph(refs, mask_ref, checkpoint))
        except ComfyUICancelled as exc:  # pragma: no cover - propagation has no cancel hook
            raise ComfyUISam3UnavailableError("ComfyUI tracking was cancelled") from exc
        except ComfyUIError as exc:
            raise ComfyUISam3UnavailableError(f"{exc.code}: {exc.message}") from exc
        if len(outputs) != len(chunk):
            raise ComfyUISam3UnavailableError(
                f"ComfyUI returned {len(outputs)} masks for {len(chunk)} frames"
            )
        masks: list[NDArray[np.float32]] = []
        for _image, data in outputs:
            with Image.open(io.BytesIO(data)) as decoded:
                gray = decoded.convert("L")
                if gray.size != (width, height):
                    gray = gray.resize((width, height), Image.Resampling.BILINEAR)
                masks.append(np.asarray(gray, dtype=np.float32) / 255.0)
        return masks


def probe_comfyui_sam3(
    *,
    client: ComfyUIClient | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    capability = ComfyUISam3PropagationCapability(client=client, environ=environ)
    try:
        checkpoint = capability.ensure_ready()
    except ComfyUISam3UnavailableError as exc:
        return False, str(exc)
    return True, (
        f"SAM 3 via ComfyUI ready ({checkpoint} on {capability.provenance.device}, "
        f"{capability.client.base_url})"
    )
