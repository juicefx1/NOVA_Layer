"""Person instance masks from SAM 3 / 3.1 text detection inside ComfyUI (core ``SAM3_Detect``).

Used by per-person matting (``app/per_person_matting.py``) to split a confirmed group selection
into people on its master frame. Requires ComfyUI with a SAM 3 checkpoint (the same one the
optional SAM 3 tracker uses); there is no fallback detector.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.adapters.capabilities.comfyui_sam3_video import (
    ComfyUISam3PropagationCapability,
    ComfyUISam3UnavailableError,
)
from nova_layer.adapters.comfyui.client import ComfyUIClient, ComfyUIError
from nova_layer.adapters.comfyui.workflows import REQUIRED_SAM3_DETECT_NODES, sam3_detect_graph

ADAPTER_ID = "comfyui_sam3_detect"
GRAPH_ID = "sam3_detect_graph_v1"


class ComfyUISam3PersonDetector:
    def __init__(
        self,
        *,
        client: ComfyUIClient | None = None,
        environ: Mapping[str, str] | None = None,
        prompt: str = "person",
        max_detections: int = 40,
        threshold: float = 0.4,
        refine_iterations: int = 2,
    ) -> None:
        self._sam3 = ComfyUISam3PropagationCapability(client=client, environ=environ)
        self.prompt = prompt
        self.max_detections = max_detections
        self.threshold = threshold
        self.refine_iterations = refine_iterations

    def ensure_ready(self) -> str:
        checkpoint = self._sam3.ensure_ready()
        client = self._sam3.client
        try:
            missing = [node for node in REQUIRED_SAM3_DETECT_NODES if not client.has_node(node)]
        except ComfyUIError as exc:
            raise ComfyUISam3UnavailableError(exc.message) from exc
        if missing:
            raise ComfyUISam3UnavailableError(
                "ComfyUI lacks nodes " + ", ".join(missing) + " for SAM 3 person detection"
            )
        return checkpoint

    @property
    def provenance(self) -> dict[str, Any]:
        tracker = self._sam3.provenance
        return {
            "adapter": ADAPTER_ID, "graph": GRAPH_ID, "model": tracker.model_identifier,
            "device": tracker.device, "comfyui": tracker.adapter_version,
            "prompt": self.prompt, "max_detections": self.max_detections,
            "threshold": self.threshold, "refine_iterations": self.refine_iterations,
        }

    def detect_people(self, rgb: NDArray[np.uint8]) -> list[NDArray[np.bool_]]:
        checkpoint = self.ensure_ready()
        client = self._sam3.client
        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb[..., :3])).save(buffer, format="PNG")
        try:
            ref = client.upload_image(buffer.getvalue(), f"sam3det_{client.client_id}.png")
            outputs = client.run(sam3_detect_graph(
                ref, checkpoint, prompt=self.prompt, max_detections=self.max_detections,
                threshold=self.threshold, refine_iterations=self.refine_iterations,
            ))
        except ComfyUIError as exc:  # includes "no detection" (an empty batch has no preview)
            raise ComfyUISam3UnavailableError(f"{exc.code}: {exc.message}") from exc
        height, width = rgb.shape[:2]
        masks: list[NDArray[np.bool_]] = []
        for _image, data in outputs:
            with Image.open(io.BytesIO(data)) as decoded:
                grey = decoded.convert("L")
                if grey.size != (width, height):
                    grey = grey.resize((width, height), Image.Resampling.NEAREST)
                masks.append(np.asarray(grey) > 127)
        return masks
