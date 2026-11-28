"""NOVA Layer helper nodes for ComfyUI: BiRefNet input size and 16-bit mask transfer.

ComfyUI core fixes BiRefNet input at 1024 (``comfy/background_removal/birefnet.json``).
NOVA's default HR-2K matting runs at 1280; measured 2026-11-28, HR-2K at 1024 loses ~20%
edge MAE on short hair. The network itself is size-agnostic (Swin pads to windows).

``NovaBiRefNetResolution`` imports nothing from ComfyUI: it shallow-copies the loaded model
object and sets ``image_size``. The original loaded model (and its cache entry) is not modified.

``NovaMaskPNG16`` returns a MASK as base64 16-bit grayscale PNGs in the prompt's history
(``outputs[node]["nova_mask16"]``) instead of core PreviewImage's 8-bit, *truncated* files.
Works over HTTP for a remote ComfyUI server; the client deletes the history entry after reading.

Imports only the stdlib, numpy and Pillow (both ship with ComfyUI), nothing from ComfyUI.
Install: copy this folder into ``ComfyUI/custom_nodes/`` and restart ComfyUI.
"""

from __future__ import annotations

import base64
import copy
import io

NODE_VERSION = "1.1.0"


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


def encode_mask_png16(mask) -> str:
    """One HxW float mask in [0, 1] → base64 16-bit grayscale PNG (rounded, not truncated)."""
    import numpy as np
    from PIL import Image

    values = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    codes = np.round(values * 65535.0).astype(np.uint16)
    buffer = io.BytesIO()
    Image.fromarray(codes).save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class NovaMaskPNG16:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 - ComfyUI API name
        return {"required": {"mask": ("MASK",)}}

    RETURN_TYPES = ()
    FUNCTION = "encode"
    OUTPUT_NODE = True
    CATEGORY = "NOVA"
    DESCRIPTION = "Return masks as 16-bit PNG (base64) in the prompt history for NOVA Layer."

    def encode(self, mask):
        array = mask.detach().float().cpu().numpy() if hasattr(mask, "detach") else mask
        if getattr(array, "ndim", 0) == 2:
            array = array[None]
        return {"ui": {"nova_mask16": [encode_mask_png16(item) for item in array]}}


NODE_CLASS_MAPPINGS = {
    "NovaBiRefNetResolution": NovaBiRefNetResolution,
    "NovaMaskPNG16": NovaMaskPNG16,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NovaBiRefNetResolution": "NOVA BiRefNet Resolution",
    "NovaMaskPNG16": "NOVA Mask → 16-bit PNG",
}
