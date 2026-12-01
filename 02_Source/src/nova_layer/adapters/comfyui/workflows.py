"""API-format ComfyUI graphs built from ComfyUI *core* nodes (one optional NOVA helper node).

ComfyUI v0.34 core ships BiRefNet background removal (``LoadBackgroundRemovalModel`` +
``RemoveBackground``, Swin-L, fixed 1024 input) and SAM 3 / 3.1 nodes. Keeping to core
nodes means a stock ComfyUI install on either machine runs the same graph.
"""

from __future__ import annotations

from typing import Any

BIREFNET_MODEL_FOLDER = "background_removal"
REQUIRED_BIREFNET_NODES = (
    "LoadImage",
    "LoadBackgroundRemovalModel",
    "RemoveBackground",
    "MaskToImage",
    "PreviewImage",
)


# Optional helper nodes shipped with NOVA (02_Source/comfyui_nodes/nova_birefnet_resolution),
# used only when a BiRefNet size other than core's 1024 is requested.
BIREFNET_RESOLUTION_NODE = "NovaBiRefNetResolution"
# Same NOVA package, used only for 16-bit transfer: base64 16-bit PNGs in the history
# (outputs[node]["nova_mask16"]).
MASK_PNG16_NODE = "NovaMaskPNG16"
MASK_PNG16_KEY = "nova_mask16"
COMFYUI_CORE_BIREFNET_SIZE = 1024


def birefnet_mask_graph(
    image_name: str,
    model_name: str,
    size: int = COMFYUI_CORE_BIREFNET_SIZE,
    mask_bits: int = 8,
) -> dict[str, Any]:
    """LoadImage → RemoveBackground(BiRefNet) → MaskToImage → PreviewImage (temp, 8-bit).

    With ``size`` other than 1024 the model passes through ``NovaBiRefNetResolution`` first.
    With ``mask_bits=16`` node "5" is ``NovaMaskPNG16`` (no MaskToImage / PreviewImage).
    """
    model_link: list[Any] = ["2", 0]
    graph: dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {
            "class_type": "LoadBackgroundRemovalModel",
            "inputs": {"bg_removal_name": model_name},
        },
    }
    if size != COMFYUI_CORE_BIREFNET_SIZE:
        graph["2s"] = {
            "class_type": BIREFNET_RESOLUTION_NODE,
            "inputs": {"bg_removal_model": ["2", 0], "size": int(size)},
        }
        model_link = ["2s", 0]
    graph["3"] = {
        "class_type": "RemoveBackground",
        "inputs": {"bg_removal_model": model_link, "image": ["1", 0]},
    }
    if mask_bits == 16:
        graph["5"] = {"class_type": MASK_PNG16_NODE, "inputs": {"mask": ["3", 0]}}
        return graph
    graph["4"] = {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}}
    graph["5"] = {"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}}
    return graph


SAM3_MODEL_FOLDER = "checkpoints"
REQUIRED_SAM3_NODES = (
    "LoadImage",
    "LoadImageMask",
    "CheckpointLoaderSimple",
    "BatchImagesNode",
    "SAM3_VideoTrack",
    "SAM3_TrackToMask",
    "MaskToImage",
    "PreviewImage",
)
BATCH_NODE_MAX_INPUTS = 50  # BatchImagesNode autogrow limit (image0..image49)


def _batch_tree(graph: dict[str, Any], sources: list[list[Any]]) -> list[Any]:
    """Combine image outputs in order with nested BatchImagesNode (<= 50 inputs each)."""
    level = 0
    while len(sources) > 1:
        combined: list[list[Any]] = []
        for start in range(0, len(sources), BATCH_NODE_MAX_INPUTS):
            group = sources[start:start + BATCH_NODE_MAX_INPUTS]
            node_id = f"b{level}_{start // BATCH_NODE_MAX_INPUTS}"
            graph[node_id] = {
                "class_type": "BatchImagesNode",
                "inputs": {f"images.image{i}": link for i, link in enumerate(group)},
            }
            combined.append([node_id, 0])
        sources = combined
        level += 1
    return sources[0]


def sam3_track_graph(
    frame_images: list[str], mask_image: str, checkpoint_name: str
) -> dict[str, Any]:
    """Track one object from a first-frame mask through frames in the given order.

    LoadImage x N → BatchImagesNode tree → SAM3_VideoTrack(initial_mask) →
    SAM3_TrackToMask(object 0) → MaskToImage → PreviewImage (one image per frame, in order).
    """
    if not frame_images:
        raise ValueError("sam3_track_graph needs at least one frame")
    graph: dict[str, Any] = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint_name}},
        "mask": {
            "class_type": "LoadImageMask",
            "inputs": {"image": mask_image, "channel": "red"},
        },
    }
    sources: list[list[Any]] = []
    for index, name in enumerate(frame_images):
        node_id = f"f{index}"
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        sources.append([node_id, 0])
    graph["track"] = {
        "class_type": "SAM3_VideoTrack",
        "inputs": {
            "images": _batch_tree(graph, sources),
            "model": ["ckpt", 0],
            "initial_mask": ["mask", 0],
            "detection_threshold": 0.5,
            "max_objects": 1,
            "detect_interval": 1,
        },
    }
    graph["select"] = {
        "class_type": "SAM3_TrackToMask",
        "inputs": {"track_data": ["track", 0], "object_indices": "0"},
    }
    graph["to_image"] = {"class_type": "MaskToImage", "inputs": {"mask": ["select", 0]}}
    graph["out"] = {"class_type": "PreviewImage", "inputs": {"images": ["to_image", 0]}}
    return graph


REQUIRED_SAM3_DETECT_NODES = (
    "LoadImage",
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "SAM3_Detect",
    "MaskToImage",
    "PreviewImage",
)


def sam3_detect_graph(
    image: str,
    checkpoint_name: str,
    *,
    prompt: str = "person",
    max_detections: int = 40,
    threshold: float = 0.4,
    refine_iterations: int = 2,
) -> dict[str, Any]:
    """Text-prompted instance masks on one image: one output image per detected instance.

    ``refine_iterations`` runs per instance: on an M1 Pro (MPS) a crowd frame with 14-22 people took
    80-126 s with 2 and 9.5-10.4 s with 0, the matched person's mask IoU 0.988-0.994 between the two
    (archive 2026-12-01_single_person_extraction §12).

    The SAM 3 text encoder reads ``"<prompt>:<N>"`` as "up to N detections"; a bare prompt
    returns only the best one (measured 2026-11-30).
    """
    return {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint_name}},
        "text": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["ckpt", 1], "text": f"{prompt}:{int(max_detections)}"},
        },
        "image": {"class_type": "LoadImage", "inputs": {"image": image}},
        "detect": {
            "class_type": "SAM3_Detect",
            "inputs": {
                "model": ["ckpt", 0], "image": ["image", 0], "threshold": float(threshold),
                "refine_iterations": int(refine_iterations), "individual_masks": True,
                "conditioning": ["text", 0],
            },
        },
        "to_image": {"class_type": "MaskToImage", "inputs": {"mask": ["detect", 0]}},
        "out": {"class_type": "PreviewImage", "inputs": {"images": ["to_image", 0]}},
    }
