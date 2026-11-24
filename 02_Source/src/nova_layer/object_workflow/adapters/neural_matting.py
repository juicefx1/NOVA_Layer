from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from threading import RLock
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from nova_layer.object_workflow.adapters.trimap import (
    TRIMAP_BACKGROUND,
    TRIMAP_FOREGROUND,
    TRIMAP_UNKNOWN,
    Trimap,
)

BACKEND_ID = "neural_onnx"
ALGORITHM_NAME = "neural_onnx_matting_v1"
TILED_ALGORITHM_NAME = "neural_onnx_matting_tiled_v1"
ENV_MATTING_TILE_MODE = "NOVA_MATTING_TILE_MODE"
TILE_MODES = ("auto", "global", "tiled")
# Auto mode tiles when whole-frame inference would shrink the image below this scale.
AUTO_TILE_MIN_SCALE = 0.9
DEFAULT_MAX_TILES = 32
TILE_CONTEXT_PIXELS = 32
ENV_MATTING_ONNX_MODEL = "NOVA_MATTING_ONNX_MODEL"
CancelChecker = Callable[[], bool]


class MattingBackendError(RuntimeError):
    """Stable adapter-level error for neural matting."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class MattingCancelled(Exception):
    """Raised when should_cancel() returns True during matting inference."""


class OnnxInferenceSession(Protocol):
    """Injectable ONNX Runtime session boundary (tests use FakeOnnxSession)."""

    def get_inputs(self) -> Sequence[Any]: ...

    def get_outputs(self) -> Sequence[Any]: ...

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, NDArray[np.floating[Any]]],
    ) -> Sequence[NDArray[np.floating[Any]]]: ...


class FakeOnnxSession:
    """Deterministic CI stand-in: soft alpha from trimap channel, no onnxruntime."""

    def __init__(self, *, height: int = 0, width: int = 0) -> None:
        self._height = height
        self._width = width
        self.run_count = 0
        self.last_input_feed: Mapping[str, NDArray[np.floating[Any]]] | None = None

    def get_inputs(self) -> list[Any]:
        return [_FakeIO("rgb_trimap", [1, 4, None, None])]

    def get_outputs(self) -> list[Any]:
        return [_FakeIO("alpha", [1, 1, None, None])]

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, NDArray[np.floating[Any]]],
    ) -> list[NDArray[np.float32]]:
        self.run_count += 1
        self.last_input_feed = input_feed
        tensor = next(iter(input_feed.values()))
        if tensor.ndim != 4 or tensor.shape[1] < 4:
            raise MattingBackendError(
                "MODEL_INVALID",
                "FakeOnnxSession expects NCHW input with 4 channels (RGB+trimap)",
            )
        # Channel 3 is trimap encoded as 0 / 0.5 / 1.
        trimap_ch = tensor[0, 3]
        alpha = np.zeros_like(trimap_ch, dtype=np.float32)
        alpha[trimap_ch >= 0.75] = 1.0
        alpha[(trimap_ch > 0.25) & (trimap_ch < 0.75)] = 0.55
        return [alpha[np.newaxis, np.newaxis, :, :]]


class _FakeIO:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


def onnx_runtime_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def resolve_matting_onnx_model(
    *,
    explicit: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve model path without downloading.

    Order: explicit runtime config → env → bundled package dir → app model dir.
    """
    env = environ if environ is not None else os.environ
    if explicit is not None and str(explicit).strip():
        candidate = Path(str(explicit)).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        # Explicit runtime config must not silently fall through to another model.
        return None
    candidates: list[Path] = []
    env_path = env.get(ENV_MATTING_ONNX_MODEL, "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        # An explicitly selected environment model must not use unrelated weights.
        return candidate.resolve() if candidate.is_file() else None
    candidates.extend(_bundled_model_candidates())
    candidates.extend(_application_model_candidates())
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def model_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()[:16]


def probe_neural_matting_availability(
    *,
    model_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    require_onnx: bool = True,
) -> tuple[str, str]:
    if require_onnx and not onnx_runtime_available():
        return (
            "unavailable",
            "DEPENDENCY_MISSING: onnxruntime is not installed",
        )
    resolved = resolve_matting_onnx_model(explicit=model_path, environ=environ)
    if resolved is None:
        return (
            "unavailable",
            "MODEL_MISSING: no ONNX matting model configured "
            f"(set {ENV_MATTING_ONNX_MODEL} or place a .onnx under models/matting)",
        )
    if resolved.suffix.lower() != ".onnx":
        return "unavailable", f"MODEL_INVALID: expected .onnx file, got {resolved.suffix!r}"
    if resolved.stat().st_size < 16:
        return "unavailable", "MODEL_INVALID: model file is empty or too small"
    return "available", f"Neural ONNX matting ready ({resolved.name})"


ENV_ONNX_PROVIDER = "NOVA_ONNX_PROVIDER"
ONNX_PROVIDER_CHOICES = ("auto", "cpu", "cuda", "coreml")
# Keep fp32 accumulation on the GPU; low-precision accumulation changes alpha values.
COREML_PROVIDER_OPTIONS = {
    "ModelFormat": "MLProgram",
    "MLComputeUnits": "CPUAndGPU",
    "AllowLowPrecisionAccumulationOnGPU": "0",
}


def select_onnx_providers(
    available: Sequence[str],
    requested: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> list[Any]:
    """Execution providers for a requested backend; CPU always remains the fallback.

    ``auto`` keeps the established default: CUDA when present, otherwise CPU.
    CoreML (Apple GPU) is opt-in until validated per model with
    ``tools/benchmark_onnx_providers.py``.
    """
    env = environ if environ is not None else os.environ
    choice = (requested or env.get(ENV_ONNX_PROVIDER, "") or "auto").strip().lower()
    if choice not in ONNX_PROVIDER_CHOICES:
        raise MattingBackendError(
            "BACKEND_UNAVAILABLE",
            f"{ENV_ONNX_PROVIDER} must be one of {', '.join(ONNX_PROVIDER_CHOICES)}: {choice!r}",
        )
    if choice in ("cuda", "coreml"):
        name = "CUDAExecutionProvider" if choice == "cuda" else "CoreMLExecutionProvider"
        if name not in available:
            raise MattingBackendError(
                "BACKEND_UNAVAILABLE", f"{name} is not available in this onnxruntime build"
            )
        primary: Any = (name, dict(COREML_PROVIDER_OPTIONS)) if choice == "coreml" else name
        return [primary, "CPUExecutionProvider"]
    if choice == "auto" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_onnx_session(model_path: Path) -> OnnxInferenceSession:
    """Create a real onnxruntime session. Raises MattingBackendError on failure."""
    if not onnx_runtime_available():
        raise MattingBackendError(
            "DEPENDENCY_MISSING",
            "onnxruntime is not installed",
        )
    try:
        ort = importlib.import_module("onnxruntime")
    except Exception as exc:  # noqa: BLE001
        raise MattingBackendError("DEPENDENCY_MISSING", str(exc)) from exc
    providers = select_onnx_providers(list(ort.get_available_providers()))
    try:
        session = ort.InferenceSession(str(model_path), providers=providers)
    except Exception as exc:  # noqa: BLE001
        if isinstance(providers[0], tuple):
            # Older onnxruntime releases reject named CoreML options; retry with defaults.
            try:
                plain = [providers[0][0], *providers[1:]]
                session = ort.InferenceSession(str(model_path), providers=plain)
            except Exception as retry_exc:  # noqa: BLE001
                raise MattingBackendError("MODEL_INVALID", str(retry_exc)) from retry_exc
        else:
            raise MattingBackendError("MODEL_INVALID", str(exc)) from exc
    return cast(OnnxInferenceSession, session)

def _bundled_model_candidates() -> list[Path]:
    package_root = Path(__file__).resolve().parents[1]  # object_workflow/
    return [
        package_root / "models" / "matting" / "neural_matting.onnx",
        package_root / "models" / "matting" / "model.onnx",
    ]


def _application_model_candidates() -> list[Path]:
    home = Path.home() / ".nova_layer" / "models" / "matting"
    return [
        home / "neural_matting.onnx",
        home / "model.onnx",
    ]


class NeuralMattingBackend:
    """Optional ONNX neural alpha-matting backend implementing MattingBackend."""

    backend_id = BACKEND_ID
    algorithm_name = ALGORITHM_NAME

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        session_factory: Callable[[Path], OnnxInferenceSession] | None = None,
        inference_max_side: int = 1024,
        environ: Mapping[str, str] | None = None,
        tile_mode: str | None = None,
        max_tiles: int = DEFAULT_MAX_TILES,
    ) -> None:
        self._configured_model = (
            Path(str(model_path)).expanduser() if model_path is not None else None
        )
        self._session_factory = session_factory or create_onnx_session
        self._inference_max_side = max(64, int(inference_max_side))
        self._environ = environ
        self._lock = RLock()
        self._session: OnnxInferenceSession | None = None
        self._resolved_model: Path | None = None
        self._fingerprint: str | None = None
        self._execution_provider = "CPUExecutionProvider"
        self._tile_mode = resolve_tile_mode(tile_mode, environ)
        self._max_tiles = max(1, int(max_tiles))
        self.last_run_metadata: dict[str, Any] = {}

    def ensure_session(self) -> OnnxInferenceSession:
        with self._lock:
            if self._session is not None:
                return self._session
            resolved = resolve_matting_onnx_model(
                explicit=self._configured_model,
                environ=self._environ,
            )
            if resolved is None:
                raise MattingBackendError(
                    "MODEL_MISSING",
                    "no ONNX matting model available",
                )
            if not resolved.is_file():
                raise MattingBackendError(
                    "MODEL_MISSING",
                    f"model file not found: {resolved.name}",
                )
            if resolved.suffix.lower() != ".onnx":
                raise MattingBackendError(
                    "MODEL_INVALID",
                    f"expected .onnx model, got {resolved.suffix!r}",
                )
            try:
                fingerprint = model_fingerprint(resolved)
            except OSError as exc:
                raise MattingBackendError("MODEL_INVALID", str(exc)) from exc
            try:
                session = self._session_factory(resolved)
            except MattingBackendError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise MattingBackendError("BACKEND_UNAVAILABLE", str(exc)) from exc
            self._session = session
            self._resolved_model = resolved
            self._fingerprint = fingerprint
            self._execution_provider = _session_provider_name(session)
            return session

    def shutdown(self) -> None:
        """Drop the ONNX session so GPU/CPU runtime resources can be released."""
        with self._lock:
            self._session = None

    def estimate_alpha(
        self,
        *,
        source_rgb: NDArray[np.uint8],
        trimap: Trimap,
        should_cancel: CancelChecker,
    ) -> NDArray[np.float32]:
        height, width, channels = source_rgb.shape
        if channels != 3:
            raise MattingBackendError("MODEL_INVALID", "source_rgb must be HxWx3")
        if should_cancel():
            raise MattingCancelled()
        started = time.perf_counter()
        session = self.ensure_session()
        if should_cancel():
            raise MattingCancelled()

        labels = trimap.as_array()
        tile_h, tile_w = _native_tile_shape(session, self._inference_max_side)
        global_scale = min(tile_h / height, tile_w / width, 1.0)
        use_tiles = self._tile_mode == "tiled" or (
            self._tile_mode == "auto" and global_scale < AUTO_TILE_MIN_SCALE
        )
        tiling: dict[str, Any]
        if use_tiles:
            alpha, tiling = _estimate_tiled(
                session,
                source_rgb,
                labels,
                tile_shape=(tile_h, tile_w),
                min_scale=global_scale,
                max_tiles=self._max_tiles,
                should_cancel=should_cancel,
            )
            processing_scale = float(tiling["processing_scale"])
            inference_resolution = [
                max(1, round(width * processing_scale)),
                max(1, round(height * processing_scale)),
            ]
            resized = processing_scale != 1.0
        else:
            alpha, inference_resolution, resized = self._estimate_global(
                session, source_rgb, labels, should_cancel
            )
            tiling = {
                "mode": "global",
                "tile_count": 1,
                "tile_size": [tile_w, tile_h],
                "processing_scale": round(global_scale, 6),
            }
        # Preserve known regions at source resolution.
        alpha = alpha.copy()
        alpha[labels == TRIMAP_FOREGROUND] = 1.0
        alpha[labels == TRIMAP_BACKGROUND] = 0.0
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.algorithm_name = TILED_ALGORITHM_NAME if use_tiles else ALGORITHM_NAME
        self.last_run_metadata = {
            "backend_id": self.backend_id,
            "runtime": "onnxruntime" if not isinstance(session, FakeOnnxSession) else "fake",
            "execution_provider": self._execution_provider,
            "model_fingerprint": self._fingerprint,
            "model_name": None if self._resolved_model is None else self._resolved_model.name,
            "inference_resolution": inference_resolution,
            "source_resolution": [width, height],
            "inference_ms": round(elapsed_ms, 3),
            "resized_for_inference": resized,
            "content_resolution": inference_resolution,
            "tiling": tiling,
        }
        return np.clip(alpha.astype(np.float32), 0.0, 1.0)


    def _estimate_global(
        self,
        session: OnnxInferenceSession,
        source_rgb: NDArray[np.uint8],
        labels: NDArray[np.uint8],
        should_cancel: CancelChecker,
    ) -> tuple[NDArray[np.float32], list[int], bool]:
        """Whole-frame inference: downscale/letterbox into the model input, then upsample."""
        height, width = labels.shape
        work_rgb, work_labels, scale = _downscale_for_inference(
            source_rgb,
            labels,
            max_side=self._inference_max_side,
        )
        alpha_small, content_shape = _run_session(session, work_rgb, work_labels, should_cancel)
        if alpha_small.shape != (height, width):
            alpha = _resize_alpha(alpha_small, height=height, width=width)
        else:
            alpha = alpha_small
        resized = scale != 1.0 or content_shape != (height, width)
        return alpha, [int(content_shape[1]), int(content_shape[0])], resized


def resolve_tile_mode(
    tile_mode: str | None, environ: Mapping[str, str] | None = None
) -> str:
    env = environ if environ is not None else os.environ
    value = tile_mode if tile_mode is not None else env.get(ENV_MATTING_TILE_MODE, "auto")
    value = str(value).strip().lower() or "auto"
    if value not in TILE_MODES:
        raise MattingBackendError(
            "MODEL_INVALID",
            f"matting tile mode must be one of {', '.join(TILE_MODES)}, got {value!r}",
        )
    return value


def _native_tile_shape(session: OnnxInferenceSession, max_side: int) -> tuple[int, int]:
    """Model input size for fixed models; the bounded inference side for dynamic ones."""
    inputs = list(session.get_inputs())
    shape = list(getattr(inputs[0], "shape", [])) if inputs else []
    fixed_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else None
    fixed_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else None
    return int(fixed_h or max_side), int(fixed_w or max_side)


def _run_session(
    session: OnnxInferenceSession,
    rgb: NDArray[np.uint8],
    labels: NDArray[np.uint8],
    should_cancel: CancelChecker,
) -> tuple[NDArray[np.float32], tuple[int, int]]:
    """Run one inference and return alpha cropped to the unpadded content."""
    fitted_rgb, fitted_labels, content_shape = _fit_session_input(rgb, labels, session)
    tensor, input_name = _build_rgb_trimap_tensor(fitted_rgb, fitted_labels, session)
    if should_cancel():
        raise MattingCancelled()
    try:
        outputs = session.run(None, {input_name: tensor})
    except MattingCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        raise MattingBackendError("INFERENCE_FAILED", str(exc)) from exc
    if should_cancel():
        raise MattingCancelled()
    if not outputs:
        raise MattingBackendError("INFERENCE_FAILED", "ONNX session returned no outputs")
    alpha = _extract_alpha_map(outputs[0], fitted_rgb.shape[0], fitted_rgb.shape[1])
    return alpha[: content_shape[0], : content_shape[1]], content_shape


def _tile_starts(low: int, high: int, size: int, limit: int, stride: int) -> list[int]:
    """Tile origins covering [low, high) with tiles of ``size`` inside [0, limit)."""
    last = min(max(high - size, low), limit - size)
    starts = list(range(low, last + 1, stride))
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted({max(0, min(start, limit - size)) for start in starts})


def plan_tiles(
    unknown: NDArray[np.bool_],
    tile_shape: tuple[int, int],
    *,
    context: int = TILE_CONTEXT_PIXELS,
) -> list[tuple[int, int, int, int]]:
    """Overlapping (y0, x0, y1, x1) tiles that cover every unknown pixel."""
    height, width = unknown.shape
    ys, xs = np.nonzero(unknown)
    if ys.size == 0:
        return []
    tile_h, tile_w = min(tile_shape[0], height), min(tile_shape[1], width)
    top, bottom = max(0, int(ys.min()) - context), min(height, int(ys.max()) + 1 + context)
    left, right = max(0, int(xs.min()) - context), min(width, int(xs.max()) + 1 + context)
    stride_y = max(1, tile_h - tile_h // 4)
    stride_x = max(1, tile_w - tile_w // 4)
    integral = np.pad(unknown.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    tiles = []
    for y0 in _tile_starts(top, bottom, tile_h, height, stride_y):
        for x0 in _tile_starts(left, right, tile_w, width, stride_x):
            y1, x1 = y0 + tile_h, x0 + tile_w
            count = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
            if count:
                tiles.append((y0, x0, y1, x1))
    return tiles


def _tile_weight(height: int, width: int) -> NDArray[np.float32]:
    """Separable ramp that fades each tile toward its borders for seamless blending."""

    def ramp(size: int) -> NDArray[np.float32]:
        fade = max(1, size // 4)
        index = np.arange(size, dtype=np.float32)
        edge = np.minimum(index + 1, size - index) / float(fade + 1)
        return np.clip(edge, 1e-3, 1.0).astype(np.float32)

    return np.outer(ramp(height), ramp(width)).astype(np.float32)


def _resize_rgb(rgb: NDArray[np.uint8], height: int, width: int) -> NDArray[np.uint8]:
    from PIL import Image

    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BOX))


def _resize_labels(labels: NDArray[np.uint8], height: int, width: int) -> NDArray[np.uint8]:
    from PIL import Image

    return np.asarray(Image.fromarray(labels).resize((width, height), Image.Resampling.NEAREST))


def _estimate_tiled(
    session: OnnxInferenceSession,
    source_rgb: NDArray[np.uint8],
    labels: NDArray[np.uint8],
    *,
    tile_shape: tuple[int, int],
    min_scale: float,
    max_tiles: int,
    should_cancel: CancelChecker,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Infer only the unknown band, at the highest scale whose tile count fits the budget."""
    height, width = labels.shape
    scale = 1.0
    while True:
        if scale < 1.0:
            work_h, work_w = max(1, round(height * scale)), max(1, round(width * scale))
            work_rgb = _resize_rgb(source_rgb, work_h, work_w)
            work_labels = _resize_labels(labels, work_h, work_w)
        else:
            work_rgb, work_labels = source_rgb, labels
        tiles = plan_tiles(work_labels == TRIMAP_UNKNOWN, tile_shape)
        if len(tiles) <= max_tiles or scale <= min_scale:
            break
        scale = max(min_scale, scale * 0.75)
    work_h, work_w = work_labels.shape
    alpha = np.zeros((work_h, work_w), dtype=np.float32)
    alpha[work_labels == TRIMAP_FOREGROUND] = 1.0
    accumulated = np.zeros((work_h, work_w), dtype=np.float32)
    weights = np.zeros((work_h, work_w), dtype=np.float32)
    for y0, x0, y1, x1 in tiles:
        if should_cancel():
            raise MattingCancelled()
        tile_alpha, content = _run_session(
            session, work_rgb[y0:y1, x0:x1], work_labels[y0:y1, x0:x1], should_cancel
        )
        if content != (y1 - y0, x1 - x0):
            tile_alpha = _resize_alpha(tile_alpha, height=y1 - y0, width=x1 - x0)
        weight = _tile_weight(y1 - y0, x1 - x0)
        accumulated[y0:y1, x0:x1] += tile_alpha * weight
        weights[y0:y1, x0:x1] += weight
    covered = weights > 0
    alpha[covered] = accumulated[covered] / weights[covered]
    if (work_h, work_w) != (height, width):
        alpha = _resize_alpha(alpha, height=height, width=width)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32), {
        "mode": "tiled",
        "tile_count": len(tiles),
        "tile_size": [int(tile_shape[1]), int(tile_shape[0])],
        "processing_scale": round(scale, 6),
        "global_scale": round(min_scale, 6),
        "context_pixels": TILE_CONTEXT_PIXELS,
    }


def _session_provider_name(session: OnnxInferenceSession) -> str:
    get_providers = getattr(session, "get_providers", None)
    if callable(get_providers):
        try:
            providers = list(get_providers())
            if providers:
                return str(providers[0])
        except Exception:  # noqa: BLE001
            return "unknown"
    if isinstance(session, FakeOnnxSession):
        return "fake"
    return "CPUExecutionProvider"


def _downscale_for_inference(
    rgb: NDArray[np.uint8],
    labels: NDArray[np.uint8],
    *,
    max_side: int,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], float]:
    height, width = labels.shape
    longest = max(height, width)
    if longest <= max_side:
        return rgb, labels, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    # Area-average RGB (avoids aliasing on fine edges); nearest for trimap labels.
    return _resize_rgb(rgb, new_h, new_w), _resize_labels(labels, new_h, new_w), scale


def _fit_session_input(
    rgb: NDArray[np.uint8],
    labels: NDArray[np.uint8],
    session: OnnxInferenceSession,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], tuple[int, int]]:
    """Letterbox fixed NCHW models while preserving source aspect ratio.

    Dynamic models retain the existing bounded-resolution path. Content starts
    at the top left; padding is cropped from the inferred alpha before resizing.
    """
    from PIL import Image

    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise MattingBackendError("MODEL_INVALID", "Expected one RGB+trimap model input")
    shape = list(getattr(inputs[0], "shape", []))
    if len(shape) != 4:
        raise MattingBackendError("MODEL_INVALID", "Expected a rank-4 NCHW model input")
    source_h, source_w = labels.shape
    fixed_h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else None
    fixed_w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else None
    if fixed_h is None and fixed_w is None:
        return rgb, labels, (source_h, source_w)
    target_h, target_w = fixed_h or source_h, fixed_w or source_w
    factor = min(target_h / source_h, target_w / source_w, 1.0)
    height, width = max(1, round(source_h * factor)), max(1, round(source_w * factor))
    resized_rgb = np.asarray(
        Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
    )
    resized_labels = np.asarray(
        Image.fromarray(labels).resize((width, height), Image.Resampling.NEAREST)
    )
    padded_rgb = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    padded_labels = np.full((target_h, target_w), TRIMAP_BACKGROUND, dtype=np.uint8)
    padded_rgb[:height, :width] = resized_rgb
    padded_labels[:height, :width] = resized_labels
    return padded_rgb, padded_labels, (height, width)


def _build_rgb_trimap_tensor(
    rgb: NDArray[np.uint8],
    labels: NDArray[np.uint8],
    session: OnnxInferenceSession,
) -> tuple[NDArray[np.float32], str]:
    inputs = list(session.get_inputs())
    if not inputs:
        raise MattingBackendError("MODEL_INVALID", "ONNX model has no inputs")
    input_meta = inputs[0]
    input_name = str(input_meta.name)
    shape = list(getattr(input_meta, "shape", [1, 4, None, None]))
    channels = 4
    if len(shape) >= 2 and isinstance(shape[1], int):
        channels = int(shape[1])
    if channels not in (3, 4):
        raise MattingBackendError("MODEL_INVALID", "Expected 3 or 4 input channels")
    height, width, _ = rgb.shape
    rgb_f = rgb.astype(np.float32) / 255.0
    trimap = np.zeros((height, width), dtype=np.float32)
    trimap[labels == TRIMAP_FOREGROUND] = 1.0
    trimap[labels == TRIMAP_UNKNOWN] = 0.5
    trimap[labels == TRIMAP_BACKGROUND] = 0.0
    if channels >= 4:
        stacked = np.stack(
            [rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2], trimap],
            axis=0,
        )
    else:
        stacked = np.stack([rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]], axis=0)
    return stacked[np.newaxis, ...].astype(np.float32), input_name


def _extract_alpha_map(
    raw: NDArray[np.floating[Any]],
    height: int,
    width: int,
) -> NDArray[np.float32]:
    array = np.asarray(raw, dtype=np.float32)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    while array.ndim > 2 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 3 and array.shape[0] in {1, 3, 4}:
        array = array[0]
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise MattingBackendError("INFERENCE_FAILED", "Model alpha must be a finite 2D map")
    if array.shape != (height, width):
        array = _resize_alpha(array, height=height, width=width)
    if float(array.max()) > 1.5:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _resize_alpha(
    alpha: NDArray[np.floating[Any]],
    *,
    height: int,
    width: int,
) -> NDArray[np.float32]:
    from PIL import Image

    array = np.asarray(alpha, dtype=np.float32)
    return np.asarray(
        Image.fromarray(array).resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ).copy()
