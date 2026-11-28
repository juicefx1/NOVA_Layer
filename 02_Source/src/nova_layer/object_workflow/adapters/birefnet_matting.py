"""BiRefNet high-resolution matting as a trimap-constrained NOVA matting backend.

BiRefNet (Zheng et al., CAAI AIR 2024; MIT) predicts a soft alpha for the salient
foreground of an image without a trimap. NOVA already knows which object the artist
confirmed, so the backend:

1. crops the frame around the confirmed object (trimap foreground + unknown band)
   with context, so the target dominates what the model sees;
2. runs the model at its native square resolution on that crop;
3. returns the alpha; the extraction engine keeps the definite foreground and, instead
   of cutting alpha to zero at the edge band's outer limit, fades it to zero over a
   further ``unknown_radius`` pixels (``apply_outer_falloff``). Strands that reach past
   the band end naturally, while distant salient objects still cannot leak in.

The ONNX model is produced by ``tools/prepare_birefnet_onnx.py`` (input ``image``
[1,3,S,S] ImageNet-normalised RGB, output ``alpha`` [1,1,S,S] in 0..1).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.object_workflow.adapters.neural_matting import (
    MattingBackendError,
    MattingCancelled,
    OnnxInferenceSession,
    create_onnx_session,
    model_fingerprint,
    onnx_runtime_available,
)
from nova_layer.object_workflow.adapters.trimap import (
    TRIMAP_BACKGROUND,
    TRIMAP_FOREGROUND,
    Trimap,
    chamfer_distance,
)

BACKEND_ID = "birefnet_onnx"
# Crop → model-size resize. "bilinear" is the historical behaviour; "bicubic" (recipe field
# matting_input_resample, Schema 1.8) sharpens the input. Output resize stays bilinear: the
# 2026-11-29 trial found output upsampling makes no measurable difference.
INPUT_RESAMPLE_MODES = ("bilinear", "bicubic")
_INPUT_FILTERS = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}
ALGORITHM_NAME = "birefnet_crop_matting_v3"  # v3: inner falloff into definite foreground
ENV_BIREFNET_ONNX_MODEL = "NOVA_BIREFNET_ONNX_MODEL"
MODEL_FILENAME = "birefnet_lite_matting_1024.onnx"
# Swin-L "BiRefNet-matting" export; preferred when installed. Sharper hair separation and
# far less alpha under-estimation in motion blur than lite, at roughly 5x the CPU time.
HR_MODEL_FILENAME = "birefnet_hr_matting_1024.onnx"
# Swin-L "BiRefNet_HR-matting" (trained at 2048) exported at 1280: preferred over both.
# Keyed ground truth, full clips: long flying hair edge MAE 0.095 vs 0.104 (HR 1024), gross
# errors 5.0% vs 7.0%; short hair equal; less flicker on both; ~same CPU time.
# 2048 exceeds 7 GB on CPU; export 2048 for a 24 GB GPU.
HR2K_MODEL_FILENAME = "birefnet_hr2k_matting_1280.onnx"
HR_MODEL_FILENAMES = (HR2K_MODEL_FILENAME, HR_MODEL_FILENAME)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MIN_CONTEXT_PIXELS = 32
CONTEXT_FRACTION = 0.15
CancelChecker = Callable[[], bool]


def _application_candidates() -> list[Path]:
    folder = Path.home() / ".nova_layer" / "models" / "matting"
    return [folder / HR2K_MODEL_FILENAME, folder / HR_MODEL_FILENAME, folder / MODEL_FILENAME]


def resolve_birefnet_model(
    *,
    explicit: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Explicit path → NOVA_BIREFNET_ONNX_MODEL → ~/.nova_layer/models/matting/ (HR, then lite)."""
    env = environ if environ is not None else os.environ
    if explicit is not None and str(explicit).strip():
        candidate = Path(str(explicit)).expanduser()
        return candidate.resolve() if candidate.is_file() else None
    env_path = env.get(ENV_BIREFNET_ONNX_MODEL, "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        return candidate.resolve() if candidate.is_file() else None
    for candidate in _application_candidates():
        if candidate.is_file():
            return candidate.resolve()
    return None


def probe_birefnet_availability(
    *,
    model_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    if not onnx_runtime_available():
        return "unavailable", "DEPENDENCY_MISSING: onnxruntime is not installed"
    resolved = resolve_birefnet_model(explicit=model_path, environ=environ)
    if resolved is None:
        return (
            "unavailable",
            "MODEL_MISSING: no BiRefNet ONNX model configured "
            f"(set {ENV_BIREFNET_ONNX_MODEL} or place {HR2K_MODEL_FILENAME}, "
            f"{HR_MODEL_FILENAME} or "
            f"{MODEL_FILENAME} under "
            "~/.nova_layer/models/matting; create it with tools/prepare_birefnet_onnx.py)",
        )
    if resolved.suffix.lower() != ".onnx" or resolved.stat().st_size < 16:
        return "unavailable", "MODEL_INVALID: expected a non-empty .onnx file"
    return "available", f"BiRefNet matting ready ({resolved.name})"


def crop_box(
    labels: NDArray[np.uint8],
    *,
    context_fraction: float = CONTEXT_FRACTION,
    min_margin: int = MIN_CONTEXT_PIXELS,
) -> tuple[int, int, int, int] | None:
    """(y0, x0, y1, x1) around the non-background trimap region plus context."""
    ys, xs = np.nonzero(labels != TRIMAP_BACKGROUND)
    if ys.size == 0:
        return None
    height, width = labels.shape
    top, bottom = int(ys.min()), int(ys.max()) + 1
    left, right = int(xs.min()), int(xs.max()) + 1
    margin = max(
        min_margin, int(round(context_fraction * max(bottom - top, right - left)))
    )
    return (
        max(0, top - margin), max(0, left - margin),
        min(height, bottom + margin), min(width, right + margin),
    )


def inner_falloff_pixels(unknown_radius: int) -> int:
    """Depth over which definite-foreground alpha eases to 1 (a quarter of the band)."""
    return max(1, int(unknown_radius) // 4) if unknown_radius > 0 else 0


def apply_inner_falloff(
    alpha: NDArray[np.float32], labels: NDArray[np.uint8], falloff: int
) -> NDArray[np.float32]:
    """Ease foreground-labelled alpha to 1 over ``falloff`` px instead of clamping.

    Clamping definite foreground to 1 leaves a visible step where the model's alpha at
    the band's inner edge is below 1 (motion-blurred hair over a similar dark
    background). Inside the definite foreground, the model's transparency is scaled by
    ``1 - depth / falloff``: continuous at the band edge, exactly 1 from ``falloff`` px
    deep. Alpha is never lowered.
    """
    result = alpha.copy()
    foreground = labels == TRIMAP_FOREGROUND
    if falloff <= 0 or not foreground.any():
        result[foreground] = 1.0
        return result
    candidates = foreground & (alpha < 1.0)
    if not candidates.any():
        result[foreground] = 1.0
        return result
    ys, xs = np.nonzero(candidates)
    pad = falloff + 1
    y0, y1 = max(0, int(ys.min()) - pad), min(labels.shape[0], int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(labels.shape[1], int(xs.max()) + 1 + pad)
    window_fg = foreground[y0:y1, x0:x1]
    depth = outside_distance(~window_fg, falloff)
    keep = np.clip(1.0 - depth / float(falloff), 0.0, 1.0)
    window = result[y0:y1, x0:x1]
    eased = 1.0 - (1.0 - np.clip(window, 0.0, 1.0)) * keep
    window[window_fg] = np.maximum(window[window_fg], eased[window_fg])
    outside = np.ones_like(foreground)
    outside[y0:y1, x0:x1] = False
    result[outside & foreground] = 1.0
    return result


def outside_distance(region: NDArray[np.bool_], limit: int) -> NDArray[np.float32]:
    """Euclidean distance from ``region``, capped at ``limit``."""
    return np.minimum(chamfer_distance(region, limit), float(limit)).astype(np.float32)


def apply_outer_falloff(
    alpha: NDArray[np.float32], labels: NDArray[np.uint8], falloff: int
) -> NDArray[np.float32]:
    """Fade background-labelled alpha to zero over ``falloff`` px past the edge band."""
    result = alpha.copy()
    background = labels == TRIMAP_BACKGROUND
    if falloff <= 0 or not background.any():
        result[background] = 0.0
        return result
    candidates = background & (alpha > 0.0)
    if not candidates.any():
        return result
    ys, xs = np.nonzero(candidates)
    pad = falloff + 1
    y0, y1 = max(0, int(ys.min()) - pad), min(labels.shape[0], int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(labels.shape[1], int(xs.max()) + 1 + pad)
    region = ~background[y0:y1, x0:x1]
    weight = np.clip(1.0 - outside_distance(region, falloff) / float(falloff), 0.0, 1.0)
    window = result[y0:y1, x0:x1]
    window[background[y0:y1, x0:x1]] *= weight[background[y0:y1, x0:x1]]
    outside = np.ones_like(background)
    outside[y0:y1, x0:x1] = False
    result[outside & background] = 0.0
    return result


def _model_size(session: OnnxInferenceSession) -> tuple[int, int]:
    inputs = list(session.get_inputs())
    shape = list(getattr(inputs[0], "shape", [])) if inputs else []
    if len(shape) != 4 or not all(isinstance(v, int) and v > 0 for v in shape[2:]):
        raise MattingBackendError("MODEL_INVALID", "BiRefNet model needs a fixed NCHW input")
    if shape[1] != 3:
        raise MattingBackendError("MODEL_INVALID", "BiRefNet model expects 3 RGB channels")
    return int(shape[2]), int(shape[3])


class BiRefNetMattingBackend:
    """MattingBackend running BiRefNet on a crop around the confirmed object."""

    backend_id = BACKEND_ID
    algorithm_name = ALGORITHM_NAME

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        session_factory: Callable[[Path], OnnxInferenceSession] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._configured_model = model_path
        self._session_factory = session_factory or create_onnx_session
        self._environ = environ
        self._lock = RLock()
        self._session: OnnxInferenceSession | None = None
        self._resolved_model: Path | None = None
        self._fingerprint: str | None = None
        self.last_run_metadata: dict[str, Any] = {}

    def ensure_session(self) -> OnnxInferenceSession:
        with self._lock:
            if self._session is not None:
                return self._session
            resolved = resolve_birefnet_model(
                explicit=self._configured_model, environ=self._environ
            )
            if resolved is None:
                raise MattingBackendError("MODEL_MISSING", "no BiRefNet ONNX model available")
            try:
                fingerprint = model_fingerprint(resolved)
                session = self._session_factory(resolved)
            except MattingBackendError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise MattingBackendError("BACKEND_UNAVAILABLE", str(exc)) from exc
            _model_size(session)
            self._session, self._resolved_model, self._fingerprint = (
                session, resolved, fingerprint,
            )
            return session

    def shutdown(self) -> None:
        with self._lock:
            self._session = None

    def estimate_alpha(
        self,
        *,
        source_rgb: NDArray[np.uint8],
        trimap: Trimap,
        should_cancel: CancelChecker,
        input_resample: str = "bilinear",
    ) -> NDArray[np.float32]:
        if input_resample not in INPUT_RESAMPLE_MODES:
            raise MattingBackendError(
                "CONFIG_INVALID", f"unsupported input resample {input_resample!r}"
            )
        self._input_resample = input_resample
        height, width, channels = source_rgb.shape
        if channels != 3:
            raise MattingBackendError("MODEL_INVALID", "source_rgb must be HxWx3")
        if should_cancel():
            raise MattingCancelled()
        started = time.perf_counter()
        model_size = self._prepare_inference()
        labels = trimap.as_array()
        alpha = np.zeros((height, width), dtype=np.float32)
        # Context must cover the outer falloff (one more unknown_radius past the band).
        box = crop_box(
            labels, min_margin=max(MIN_CONTEXT_PIXELS, 2 * int(trimap.unknown_radius))
        )
        if box is None:
            self._record(started, None, model_size, width, height)
            return alpha
        y0, x0, y1, x1 = box
        crop_alpha = self._infer_crop(
            np.ascontiguousarray(source_rgb[y0:y1, x0:x1]), model_size, should_cancel
        )
        if crop_alpha.shape != (y1 - y0, x1 - x0):
            raise MattingBackendError("INFERENCE_FAILED", "crop alpha has the wrong size")
        alpha[y0:y1, x0:x1] = np.clip(crop_alpha, 0.0, 1.0)
        self._record(started, box, model_size, width, height)
        return alpha

    def input_filter(self) -> Image.Resampling:
        """PIL filter for the crop → model-size resize of the current call."""
        return _INPUT_FILTERS[getattr(self, "_input_resample", "bilinear")]

    def _prepare_inference(self) -> tuple[int, int]:
        """Make the runtime ready; return the model's (width, height)."""
        model_h, model_w = _model_size(self.ensure_session())
        return model_w, model_h

    def _infer_crop(
        self,
        crop_rgb: NDArray[np.uint8],
        model_size: tuple[int, int],
        should_cancel: CancelChecker,
    ) -> NDArray[np.float32]:
        """Alpha in 0..1 at the crop's own size (subclasses swap the runtime here)."""
        session = self.ensure_session()
        model_w, model_h = model_size
        crop_h, crop_w = crop_rgb.shape[:2]
        crop = Image.fromarray(crop_rgb)
        resized = np.asarray(
            crop.resize((model_w, model_h), self.input_filter()), dtype=np.float32
        ) / 255.0
        tensor = ((resized - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        input_name = str(session.get_inputs()[0].name)
        if should_cancel():
            raise MattingCancelled()
        try:
            outputs = session.run(None, {input_name: tensor.astype(np.float32)})
        except Exception as exc:  # noqa: BLE001
            raise MattingBackendError("INFERENCE_FAILED", str(exc)) from exc
        if should_cancel():
            raise MattingCancelled()
        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1, model_h, model_w)[-1]
        if not np.isfinite(raw).all():
            raise MattingBackendError("INFERENCE_FAILED", "Model alpha must be finite")
        if raw.min() < -1e-3 or raw.max() > 1.0 + 1e-3:
            raw = 1.0 / (1.0 + np.exp(-raw))  # logits from a model exported without sigmoid
        return np.asarray(
            Image.fromarray(np.clip(raw, 0.0, 1.0)).resize(
                (crop_w, crop_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )

    def _runtime_metadata(self) -> dict[str, Any]:
        return {
            "runtime": "onnxruntime",
            "execution_provider": _provider(self._session),
            "model_fingerprint": self._fingerprint,
            "model_name": None if self._resolved_model is None else self._resolved_model.name,
        }

    def _record(
        self,
        started: float,
        box: tuple[int, int, int, int] | None,
        model_size: tuple[int, int],
        width: int,
        height: int,
    ) -> None:
        crop: list[int] | None = None
        scale: float | None = None
        if box is not None:
            y0, x0, y1, x1 = box
            crop = [x0, y0, x1 - x0, y1 - y0]
            scale = round(min(model_size[0] / crop[2], model_size[1] / crop[3]), 6)
        self.last_run_metadata = {
            "backend_id": self.backend_id,
            **self._runtime_metadata(),
            "inference_resolution": [model_size[0], model_size[1]],
            "source_resolution": [width, height],
            "crop": crop,
            "crop_to_model_scale": scale,
            "inference_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "resized_for_inference": True,
            "input_resample": getattr(self, "_input_resample", "bilinear"),
        }

def _provider(session: OnnxInferenceSession | None) -> str:
    get_providers = getattr(session, "get_providers", None)
    if callable(get_providers):
        try:
            providers = list(get_providers())
            return str(providers[0]) if providers else "unknown"
        except Exception:  # noqa: BLE001
            return "unknown"
    return "unknown"
