"""ZIM (zero-shot image matting) as a per-frame, box-prompted object prior.

ZIM is SAM-shaped: an ONNX image encoder (1024 long side) and a prompt decoder that
returns a *matte* instead of a binary mask. NOVA prompts it with the bounding box of
the frame's SAM 2 mask, so the result follows the selected object with soft hair
edges. It has no temporal memory, but it is light (ONNX Runtime; CPU, CoreML or CUDA)
and needs no PyTorch. Weights: Hugging Face naver-iv/zim-anything-vitl, the
``encoder.onnx`` / ``decoder.onnx`` pair, placed in
``~/.nova_layer/models/research/zim_vit_l/`` or pointed at by ``NOVA_ZIM_DIR``.
Mirrors naver-ai/ZIM ``ZimPredictor`` (box prompt, single-mask output).
"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.research.licensing import require_research_model
from nova_layer.research.video_prior import PriorUnavailable, default_models_dir

ZIM_DIR_ENV = "NOVA_ZIM_DIR"
IMAGE_SIZE = 1024
ENCODE_STRIDE = 16
ATTN_MASK_SIZE = 64
PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

SessionFactory = Callable[[Path], Any]


def find_zim_dir() -> Path:
    explicit = os.environ.get(ZIM_DIR_ENV)
    candidates = [Path(explicit)] if explicit else []
    research = default_models_dir() / "research"
    candidates += [research / "zim_vit_l", research / "zim_vit_b"]
    for candidate in candidates:
        if (candidate / "encoder.onnx").is_file() and (candidate / "decoder.onnx").is_file():
            return candidate
    raise PriorUnavailable(
        "ZIM ONNX weights not found; download encoder.onnx and decoder.onnx from "
        f"huggingface.co/naver-iv/zim-anything-vitl into {candidates[-2]}"
        f" (or set {ZIM_DIR_ENV})."
    )


def preprocess_shape(height: int, width: int, long_side: int = IMAGE_SIZE) -> tuple[int, int]:
    scale = long_side / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


def _resize(array: NDArray[np.float32], height: int, width: int) -> NDArray[np.float32]:
    from PIL import Image

    image = Image.fromarray(np.ascontiguousarray(array, dtype=np.float32), mode="F")
    return np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def encoder_input(rgb: NDArray[np.uint8]) -> tuple[NDArray[np.float32], tuple[int, int]]:
    from PIL import Image

    new_h, new_w = preprocess_shape(*rgb.shape[:2])
    resized = np.asarray(Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR),
                         dtype=np.float32)
    normalised = (resized - PIXEL_MEAN) / PIXEL_STD
    padded = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    padded[:new_h, :new_w] = normalised
    return padded.transpose(2, 0, 1)[None], (new_h, new_w)


def mask_box(mask: NDArray[np.bool_], margin: float = 0.04) -> NDArray[np.float32] | None:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    height, width = mask.shape
    pad = margin * max(height, width)
    return np.array([
        max(0.0, xs.min() - pad), max(0.0, ys.min() - pad),
        min(width - 1.0, xs.max() + pad), min(height - 1.0, ys.max() + pad),
    ], dtype=np.float32)


def box_attention(box_1024: NDArray[np.float32]) -> NDArray[np.float32]:
    attn = np.zeros((1, ATTN_MASK_SIZE, ATTN_MASK_SIZE), dtype=np.float32)
    x0, y0, x1, y1 = (int(v / ENCODE_STRIDE) for v in box_1024)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    attn[0, max(0, y0):min(ATTN_MASK_SIZE, y1 + 1), max(0, x0):min(ATTN_MASK_SIZE, x1 + 1)] = 1
    return attn


def _default_session(path: Path) -> Any:  # pragma: no cover - needs weights
    import onnxruntime as ort  # type: ignore[import-untyped,unused-ignore]

    available = set(ort.get_available_providers())
    preferred = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider")
                 if p in available]
    return ort.InferenceSession(str(path), providers=[*preferred, "CPUExecutionProvider"])


class ZimPrior:
    model_id = "zim"

    def __init__(self, model_dir: Path | None = None, *,
                 session_factory: SessionFactory | None = None,
                 box_margin: float = 0.04) -> None:
        require_research_model(self.model_id)
        self._dir = model_dir
        self._factory = session_factory or _default_session
        self.box_margin = float(box_margin)
        self._encoder: Any = None
        self._decoder: Any = None

    def _load(self) -> None:
        if self._encoder is None:
            folder = self._dir or find_zim_dir()
            self._dir = folder
            self._encoder = self._factory(folder / "encoder.onnx")
            self._decoder = self._factory(folder / "decoder.onnx")

    def push(self, frame_number: int, rgb: NDArray[np.uint8],
             mask: NDArray[np.bool_]) -> NDArray[np.float32]:
        height, width = mask.shape
        box = mask_box(mask, self.box_margin)
        if box is None:
            return np.zeros((height, width), dtype=np.float32)
        self._load()
        image, (new_h, new_w) = encoder_input(rgb)
        embeddings, d0, d1, d2 = self._encoder.run(None, {"image": image})
        box_1024 = box * np.array([new_w / width, new_h / height] * 2, dtype=np.float32)
        logits, _iou = self._decoder.run(None, {
            "feat_D0": d0, "feat_D1": d1, "feat_D2": d2,
            "image_embeddings": embeddings,
            "attn_mask": box_attention(box_1024),
            "point_coords": box_1024.reshape(1, 2, 2),
            "point_labels": np.array([[2, 3]], dtype=np.float32),
        })
        first = np.asarray(logits, dtype=np.float32)[0, 0]
        full = _resize(first, IMAGE_SIZE, IMAGE_SIZE)[:new_h, :new_w]
        alpha = 1.0 / (1.0 + np.exp(-_resize(full, height, width)))
        return alpha.astype(np.float32)

    def metadata(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "prompt": "mask_bbox",
                "box_margin": self.box_margin,
                "weights": self._dir.name if self._dir else None}

    def close(self) -> None:
        self._encoder = self._decoder = None
