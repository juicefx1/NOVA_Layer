"""BiRefNet matting run inside ComfyUI (MPS on the Mac, CUDA on Windows).

Same crop / trimap / falloff pipeline as ``BiRefNetMattingBackend``; only the inference
step goes to a running ComfyUI server through its HTTP API, using the core
``RemoveBackground`` node (BiRefNet Swin-L, 1024 input). Selected with
``NOVA_BIREFNET_RUNTIME=comfyui``; never chosen silently, and an unreachable server is
an error, not a fallback to ONNX.

Differences from the ONNX runtime, recorded in every render's diagnostics:

- ComfyUI resizes the crop to 1024 itself (and back with bicubic interpolation);
- the mask comes back as an 8-bit PNG (alpha step 1/255);
- the model is identified by its ComfyUI file name, not a local SHA-256.
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from nova_layer.adapters.comfyui.client import (
    ComfyUICancelled,
    ComfyUIClient,
    ComfyUIError,
)
from nova_layer.adapters.comfyui.workflows import (
    BIREFNET_MODEL_FOLDER,
    BIREFNET_RESOLUTION_NODE,
    COMFYUI_CORE_BIREFNET_SIZE,
    MASK_PNG16_KEY,
    MASK_PNG16_NODE,
    REQUIRED_BIREFNET_NODES,
    birefnet_mask_graph,
)
from nova_layer.object_workflow.adapters.birefnet_matting import (
    BiRefNetMattingBackend,
    CancelChecker,
)
from nova_layer.object_workflow.adapters.neural_matting import (
    MattingBackendError,
    MattingCancelled,
)

BACKEND_ID = "birefnet_comfyui"
ENV_BIREFNET_RUNTIME = "NOVA_BIREFNET_RUNTIME"
ENV_COMFYUI_BIREFNET_MODEL = "NOVA_COMFYUI_BIREFNET_MODEL"
RUNTIME_ONNX = "onnx"
RUNTIME_COMFYUI = "comfyui"
BIREFNET_RUNTIMES = (RUNTIME_ONNX, RUNTIME_COMFYUI)
ENV_COMFYUI_BIREFNET_SIZE = "NOVA_COMFYUI_BIREFNET_SIZE"
ENV_COMFYUI_MASK_BITS = "NOVA_COMFYUI_MASK_BITS"
ENV_COMFYUI_RESAMPLE = "NOVA_COMFYUI_BIREFNET_RESAMPLE"
# "comfyui": ComfyUI resizes (bicubic+antialias in, bicubic on logits out). "nova": NOVA sends
# the crop already at model size and resizes the probability mask back exactly like the ONNX
# path (PIL bilinear both ways). Measured 2026-11-28: "nova" + 16-bit masks reproduces ONNX
# (short hair 0.0407 vs 0.0406, long 0.0957 vs 0.0953; green-screen flicker 0.0167 vs 0.0166,
# 0.0134 vs 0.0133); "comfyui" had +5-8% reference-free flicker on green-screen clips.
RESAMPLE_MODES = ("comfyui", "nova")
# ComfyUI's core BiRefNet config (comfy/background_removal/birefnet.json) is fixed at 1024.
# Other sizes need the NOVA helper node (02_Source/comfyui_nodes/nova_birefnet_resolution).
COMFYUI_BIREFNET_SIZE = COMFYUI_CORE_BIREFNET_SIZE


def decode_comfyui_mask_8bit(values: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Undo ComfyUI's 8-bit mask transfer, which *truncates* (``PreviewImage`` saves
    ``(255 * x).astype(uint8)``): code v means x in [v/255, (v+1)/255).

    Mid-bin decode removes the -0.5/255 bias; 0 stays 0 and the top bin (254, 255) maps to
    1, because a saturated sigmoid (x just below 1) truncates to 254. Measured 2026-11-28:
    plain v/255 left the subject interior at 254/255 (0.996) where ONNX gives exactly 1.
    """
    decoded = (values.astype(np.float32) + 0.5) / 255.0
    decoded[values == 0] = 0.0
    decoded[values >= 254] = 1.0
    return decoded


def comfyui_resample(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    raw = env.get(ENV_COMFYUI_RESAMPLE, "").strip().lower() or "comfyui"
    if raw not in RESAMPLE_MODES:
        raise MattingBackendError(
            "CONFIG_INVALID", f"{ENV_COMFYUI_RESAMPLE}={raw!r}: use comfyui or nova"
        )
    return raw


def comfyui_mask_bits(environ: Mapping[str, str] | None = None) -> int:
    """Mask transfer depth: 8 (core PreviewImage, default) or 16 (NOVA ``NovaMaskPNG16`` node)."""
    env = environ if environ is not None else os.environ
    raw = env.get(ENV_COMFYUI_MASK_BITS, "").strip() or "8"
    if raw not in ("8", "16"):
        raise MattingBackendError(
            "CONFIG_INVALID", f"{ENV_COMFYUI_MASK_BITS}={raw!r}: use 8 or 16"
        )
    return int(raw)


def decode_comfyui_mask_png16(payload: str) -> NDArray[np.float32]:
    """Decode one ``NovaMaskPNG16`` item (base64 16-bit PNG, rounded) to float alpha."""
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as image:
        codes = np.asarray(image)
    if codes.dtype != np.uint16 or codes.ndim != 2:
        raise ValueError(f"expected a 16-bit grayscale PNG, got {codes.dtype} {codes.shape}")
    return codes.astype(np.float32) / 65535.0


def comfyui_birefnet_size(environ: Mapping[str, str] | None = None) -> int:
    """Requested BiRefNet input size for the ComfyUI runtime (default 1024)."""
    env = environ if environ is not None else os.environ
    raw = env.get(ENV_COMFYUI_BIREFNET_SIZE, "").strip()
    if not raw:
        return COMFYUI_BIREFNET_SIZE
    try:
        size = int(raw)
    except ValueError:
        size = 0
    if size < 256 or size > 2560 or size % 32:
        raise MattingBackendError(
            "CONFIG_INVALID",
            f"{ENV_COMFYUI_BIREFNET_SIZE}={raw!r}: use a multiple of 32 between 256 and 2560",
        )
    return size


def birefnet_runtime(environ: Mapping[str, str] | None = None) -> str:
    """``onnx`` (default) or ``comfyui``; anything else is a configuration error."""
    env = environ if environ is not None else os.environ
    value = env.get(ENV_BIREFNET_RUNTIME, "").strip().lower() or RUNTIME_ONNX
    if value not in BIREFNET_RUNTIMES:
        raise MattingBackendError(
            "CONFIG_INVALID",
            f"{ENV_BIREFNET_RUNTIME} must be one of {', '.join(BIREFNET_RUNTIMES)}; "
            f"got {value!r}",
        )
    return value


def choose_birefnet_model(names: list[str]) -> str | None:
    """Prefer matting weights (HR first) over general segmentation weights."""

    def rank(name: str) -> tuple[int, int, str]:
        lowered = name.lower()
        # tools/convert_birefnet_for_comfyui.py output: ImageNet normalisation folded in.
        # Measured 2026-11-28: unfolded weights lose ~8-13% edge MAE in ComfyUI.
        folded = 0 if "normfold" in lowered else 1
        if "matting" in lowered and "hr" in lowered:
            return (0, folded, lowered)
        if "matting" in lowered:
            return (1, folded, lowered)
        return (2, folded, lowered)

    return min(names, key=rank) if names else None


class ComfyUIBiRefNetMattingBackend(BiRefNetMattingBackend):
    """BiRefNet crop matting whose inference runs in a ComfyUI server."""

    backend_id = BACKEND_ID

    def __init__(
        self,
        *,
        client: ComfyUIClient | None = None,
        model_name: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(environ=environ)
        env = environ if environ is not None else os.environ
        self._client = client or ComfyUIClient(environ=env)
        self._requested_model = (model_name or env.get(ENV_COMFYUI_BIREFNET_MODEL, "")).strip()
        self._size = comfyui_birefnet_size(env)
        self._mask_bits = comfyui_mask_bits(env)
        self._resample = comfyui_resample(env)
        if self._resample == "nova" and self._mask_bits != 16:
            raise MattingBackendError(
                "CONFIG_INVALID",
                f"{ENV_COMFYUI_RESAMPLE}=nova needs {ENV_COMFYUI_MASK_BITS}=16 "
                "(the model-size mask is resized after transfer)",
            )
        self._model_name: str | None = None
        self._server: dict[str, Any] = {}
        self._upload_name = f"crop_{self._client.client_id}.png"

    @property
    def client(self) -> ComfyUIClient:
        return self._client

    def ensure_ready(self) -> str:
        """Check the server, its core nodes and the model once; return the model name."""
        with self._lock:
            if self._model_name is not None:
                return self._model_name
            try:
                stats = self._client.system_stats()
                missing = [
                    node for node in REQUIRED_BIREFNET_NODES if not self._client.has_node(node)
                ]
                if self._size != COMFYUI_CORE_BIREFNET_SIZE and not self._client.has_node(
                    BIREFNET_RESOLUTION_NODE
                ):
                    raise MattingBackendError(
                        "BACKEND_UNAVAILABLE",
                        f"BiRefNet size {self._size} needs the ComfyUI node "
                        f"{BIREFNET_RESOLUTION_NODE}: copy 02_Source/comfyui_nodes/"
                        "nova_birefnet_resolution into ComfyUI/custom_nodes and restart",
                    )
                if self._mask_bits == 16 and not self._client.has_node(MASK_PNG16_NODE):
                    raise MattingBackendError(
                        "BACKEND_UNAVAILABLE",
                        f"16-bit masks need the ComfyUI node {MASK_PNG16_NODE}: copy "
                        "02_Source/comfyui_nodes/nova_birefnet_resolution into "
                        "ComfyUI/custom_nodes and restart",
                    )
                if missing:
                    raise MattingBackendError(
                        "BACKEND_UNAVAILABLE",
                        "ComfyUI lacks core nodes " + ", ".join(missing)
                        + " (update ComfyUI to v0.34 or newer)",
                    )
                available = self._client.list_models(BIREFNET_MODEL_FOLDER)
            except ComfyUIError as exc:
                raise MattingBackendError(_code(exc), exc.message) from exc
            if self._requested_model:
                if self._requested_model not in available:
                    raise MattingBackendError(
                        "MODEL_MISSING",
                        f"ComfyUI has no {BIREFNET_MODEL_FOLDER}/{self._requested_model} "
                        f"(installed: {', '.join(available) or 'none'})",
                    )
                chosen: str | None = self._requested_model
            else:
                chosen = choose_birefnet_model(available)
            if chosen is None:
                raise MattingBackendError(
                    "MODEL_MISSING",
                    f"no BiRefNet weights in ComfyUI models/{BIREFNET_MODEL_FOLDER}/ "
                    "(see 05_Documents/User/COMFYUI_INTEGRATION.md)",
                )
            self._server = _server_summary(stats)
            self._model_name = chosen
            return chosen

    def ensure_session(self) -> Any:  # pragma: no cover - ONNX path is not used here
        raise MattingBackendError("BACKEND_UNAVAILABLE", "ComfyUI runtime has no ONNX session")

    def shutdown(self) -> None:
        with self._lock:
            self._model_name = None

    def _prepare_inference(self) -> tuple[int, int]:
        self.ensure_ready()
        return self._size, self._size

    def _infer_crop(
        self,
        crop_rgb: NDArray[np.uint8],
        model_size: tuple[int, int],
        should_cancel: CancelChecker,
    ) -> NDArray[np.float32]:
        model_name = self.ensure_ready()
        crop_h, crop_w = crop_rgb.shape[:2]
        crop_image = Image.fromarray(crop_rgb, mode="RGB")
        if self._resample == "nova":
            # Same resize as the ONNX path (BiRefNetMattingBackend._infer_crop); ComfyUI then
            # skips its own resize because the image already has the model's size.
            crop_image = crop_image.resize((self._size, self._size), Image.Resampling.BILINEAR)
        buffer = io.BytesIO()
        crop_image.save(buffer, format="PNG", compress_level=1)
        if should_cancel():
            raise MattingCancelled()
        if self._mask_bits == 16:
            return self._infer_crop_16bit(buffer.getvalue(), model_name, crop_w, crop_h,
                                          should_cancel)
        try:
            image_ref = self._client.upload_image(buffer.getvalue(), self._upload_name)
            results = self._client.run(
                birefnet_mask_graph(image_ref, model_name, self._size),
                should_cancel=should_cancel,
            )
        except ComfyUICancelled as exc:
            raise MattingCancelled() from exc
        except ComfyUIError as exc:
            raise MattingBackendError(_code(exc), exc.message) from exc
        if not results:
            raise MattingBackendError("INFERENCE_FAILED", "ComfyUI returned no mask image")
        try:
            with Image.open(io.BytesIO(results[0][1])) as mask_image:
                mask = mask_image.convert("L")
                if mask.size != (crop_w, crop_h):
                    mask = mask.resize((crop_w, crop_h), Image.Resampling.BILINEAR)
                alpha = decode_comfyui_mask_8bit(np.asarray(mask, dtype=np.uint8))
        except (OSError, ValueError) as exc:
            raise MattingBackendError("INFERENCE_FAILED", f"bad mask image: {exc}") from exc
        if should_cancel():
            raise MattingCancelled()
        return alpha

    def _infer_crop_16bit(
        self,
        png: bytes,
        model_name: str,
        crop_w: int,
        crop_h: int,
        should_cancel: CancelChecker,
    ) -> NDArray[np.float32]:
        try:
            image_ref = self._client.upload_image(png, self._upload_name)
            outputs = self._client.run_ui_outputs(
                birefnet_mask_graph(image_ref, model_name, self._size, mask_bits=16),
                should_cancel=should_cancel,
            )
        except ComfyUICancelled as exc:
            raise MattingCancelled() from exc
        except ComfyUIError as exc:
            raise MattingBackendError(_code(exc), exc.message) from exc
        items = (outputs.get("5") or {}).get(MASK_PNG16_KEY) if isinstance(outputs, dict) else None
        if not isinstance(items, list) or not items or not isinstance(items[0], str):
            raise MattingBackendError("INFERENCE_FAILED", "ComfyUI returned no 16-bit mask")
        try:
            alpha = decode_comfyui_mask_png16(items[0])
        except (OSError, ValueError) as exc:
            raise MattingBackendError("INFERENCE_FAILED", f"bad 16-bit mask: {exc}") from exc
        if alpha.shape != (crop_h, crop_w):
            resized = Image.fromarray(np.clip(alpha, 0.0, 1.0), mode="F").resize(
                (crop_w, crop_h), Image.Resampling.BILINEAR
            )
            alpha = np.asarray(resized, dtype=np.float32)
        if should_cancel():
            raise MattingCancelled()
        return alpha

    def _runtime_metadata(self) -> dict[str, Any]:
        return {
            "runtime": "comfyui",
            "execution_provider": self._server.get("device", "unknown"),
            "model_fingerprint": (
                None
                if self._model_name is None
                else f"comfyui:{self._model_name}"
                + ("" if self._size == COMFYUI_CORE_BIREFNET_SIZE else f"@{self._size}")
            ),
            "model_name": self._model_name,
            "comfyui": {
                "url": self._client.base_url,
                "version": self._server.get("version"),
                "device_name": self._server.get("device_name"),
                "alpha_bit_depth": self._mask_bits,
                "alpha_decode": (
                    "png16_rounded_v1" if self._mask_bits == 16 else "truncated_midpoint_v1"
                ),
                "graph": "birefnet_mask_graph_v1",
                "input_size": self._size,
                "resample": (
                    "nova_bilinear_v1" if self._resample == "nova" else "comfyui_bicubic"
                ),
            },
        }


def _code(exc: ComfyUIError) -> str:
    if exc.code in {"UNREACHABLE", "NOT_FOUND"}:
        return "BACKEND_UNAVAILABLE"
    if exc.code in {"INFERENCE_FAILED", "TIMEOUT", "WORKFLOW_REJECTED"}:
        return "INFERENCE_FAILED"
    return "BACKEND_UNAVAILABLE"


def _server_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    system = stats.get("system") if isinstance(stats.get("system"), dict) else {}
    devices = stats.get("devices") if isinstance(stats.get("devices"), list) else []
    first = devices[0] if devices and isinstance(devices[0], dict) else {}
    return {
        "version": (system or {}).get("comfyui_version"),
        "device": str(first.get("type", "unknown")),
        "device_name": first.get("name"),
    }


def probe_comfyui_birefnet(
    *,
    client: ComfyUIClient | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """('available'|'unavailable', message) for the UI and the probe tool."""
    backend = ComfyUIBiRefNetMattingBackend(client=client, environ=environ)
    try:
        model = backend.ensure_ready()
    except MattingBackendError as exc:
        return "unavailable", f"{exc.code}: {exc.message}"
    device = backend._server.get("device", "unknown")
    return "available", (
        f"BiRefNet via ComfyUI ready ({model} on {device}, {backend.client.base_url})"
    )
