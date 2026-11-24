"""SAM 2 video predictor with optional motion-aware candidate selection.

Instantiated by Hydra (``++model._target_``) in place of ``SAM2VideoPredictor``. With
no selector attached it behaves exactly like the parent class. With a selector, pure
tracking frames (no point or mask prompt) pick among SAM's multimask candidates via
``select_in_decoder_outputs``; prompted and conditioning frames are unchanged.
"""

from __future__ import annotations

from typing import Any

from sam2.sam2_video_predictor import SAM2VideoPredictor

from nova_layer.adapters.capabilities.motion_selection import (
    MotionAwareSelector,
    select_in_decoder_outputs,
)

TARGET = (
    "nova_layer.adapters.capabilities.sam2_motion_predictor.MotionAwareSam2VideoPredictor"
)


class MotionAwareSam2VideoPredictor(SAM2VideoPredictor):  # type: ignore[misc]
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.nova_motion_selector: MotionAwareSelector | None = None

    def _forward_sam_heads(
        self,
        backbone_features: Any,
        point_inputs: Any = None,
        mask_inputs: Any = None,
        high_res_features: Any = None,
        multimask_output: bool = False,
    ) -> Any:
        selector = self.nova_motion_selector
        if (
            selector is None
            or not multimask_output
            or point_inputs is not None
            or mask_inputs is not None
        ):
            return super()._forward_sam_heads(
                backbone_features,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                high_res_features=high_res_features,
                multimask_output=multimask_output,
            )
        decoder = self.sam_mask_decoder
        original_forward = decoder.forward

        def selecting_forward(*args: Any, **kwargs: Any) -> Any:
            return select_in_decoder_outputs(selector, original_forward(*args, **kwargs))

        decoder.forward = selecting_forward
        try:
            return super()._forward_sam_heads(
                backbone_features,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                high_res_features=high_res_features,
                multimask_output=multimask_output,
            )
        finally:
            del decoder.forward
