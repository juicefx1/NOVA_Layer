"""NOVA Layer helper node for ComfyUI: run core BiRefNet at a chosen input size.

ComfyUI core fixes BiRefNet input at 1024 (``comfy/background_removal/birefnet.json``).
NOVA's default HR-2K matting runs at 1280; measured 2026-11-28, HR-2K at 1024 loses ~20%
edge MAE on short hair. The network itself is size-agnostic (Swin pads to windows).

This node imports nothing from ComfyUI: it shallow-copies the loaded model object and
sets ``image_size``. The original loaded model (and its cache entry) is not modified.
Python 3.10+, stdlib only. Install: copy this folder into ``ComfyUI/custom_nodes/``.
"""

from __future__ import annotations

import copy

NODE_VERSION = "1.0.0"


class NovaBiRefNetResolution:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 - ComfyUI API name
        return {
            "required": {
                "bg_removal_model": ("BACKGROUND_REMOVAL",),
                "size": ("INT", {"default": 1280, "min": 256, "max": 2560, "step": 32}),
            }
        }

    RETURN_TYPES = ("BACKGROUND_REMOVAL",)
    RETURN_NAMES = ("bg_model",)
    FUNCTION = "apply"
    CATEGORY = "NOVA"
    DESCRIPTION = "Set the BiRefNet input size (core default 1024; multiple of 32)."

    def apply(self, bg_removal_model, size):
        if not hasattr(bg_removal_model, "image_size"):
            raise RuntimeError("input is not a ComfyUI background removal model")
        if size % 32:
            raise ValueError("size must be a multiple of 32")
        resized = copy.copy(bg_removal_model)
        resized.image_size = int(size)
        return (resized,)


NODE_CLASS_MAPPINGS = {"NovaBiRefNetResolution": NovaBiRefNetResolution}
NODE_DISPLAY_NAME_MAPPINGS = {"NovaBiRefNetResolution": "NOVA BiRefNet Resolution"}
