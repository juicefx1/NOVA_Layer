"""Replaceable single-frame background engines and foreground-preserving compositing."""

import base64
import binascii
import io
import json
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, OpenerDirector, Request, build_opener

import numpy as np
from PIL import Image

MAX_PIXELS = 20_000_000
MAX_RESPONSE_BYTES = 120 * 1024 * 1024
MINIMAX_ENDPOINT = "https://api.minimax.io/v1/images/edits"
BACKGROUND_INSTRUCTION = (
    "Create a complete empty background plate based on the reference composition. "
    "Remove foreground people and foreground subjects, reconstruct the environment behind them. "
    "Do not add people, text or watermarks. Keep the camera viewpoint. Requested environment: "
)


class BackgroundError(ValueError):
    pass


@dataclass(frozen=True)
class BackgroundResult:
    rgb: np.ndarray
    provider: str
    model: str
    request_id: str = ""


class BackgroundEngine(Protocol):
    def generate(self, reference: np.ndarray, prompt: str, cancel: Event) -> BackgroundResult: ...


def read_rgba(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGBA":
            raise BackgroundError("Select a straight-alpha RGBA PNG exported by NOVA.")
        if image.width * image.height > MAX_PIXELS:
            raise BackgroundError("Source exceeds the 20-megapixel limit.")
        return np.asarray(image).copy()


def validate_rgb(rgb: np.ndarray) -> None:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise BackgroundError("Background must be an RGB uint8 image.")
    h, w = rgb.shape[:2]
    if min(h, w) < 1 or h * w > MAX_PIXELS:
        raise BackgroundError("Invalid background dimensions.")


def composite_background(foreground: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Straight-alpha over in linear light; original opaque RGB is retained exactly."""
    validate_rgb(background)
    if (
        foreground.dtype != np.uint8
        or foreground.ndim != 3
        or foreground.shape[2] != 4
        or foreground.shape[:2] != background.shape[:2]
    ):
        raise BackgroundError("Foreground RGBA and background must have matching dimensions.")
    fg = foreground[:, :, :3].astype(np.float32) / 255
    bg = background.astype(np.float32) / 255
    alpha = foreground[:, :, 3:4].astype(np.float32) / 255

    def linear(x: np.ndarray) -> np.ndarray:
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    mixed = linear(fg) * alpha + linear(bg) * (1 - alpha)
    srgb = np.where(mixed <= 0.0031308, mixed * 12.92, 1.055 * mixed ** (1 / 2.4) - 0.055)
    result: np.ndarray = np.clip(np.rint(srgb * 255), 0, 255).astype(np.uint8)
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        # Do not forward a credential or image payload to another origin.
        return None


class MiniMaxBackgroundEngine:
    """One paid request, no retries, no redirect, no result-URL fetch."""

    def __init__(self, api_key: str, *, opener: OpenerDirector | None = None) -> None:
        if not api_key.strip():
            raise BackgroundError("Set MINIMAX_API_KEY before starting NOVA.")
        if any(ord(char) < 33 or ord(char) > 126 for char in api_key.strip()):
            raise BackgroundError("API key contains invalid characters.")
        self._api_key = api_key.strip()
        self._opener = opener or build_opener(NoRedirect())

    def generate(self, reference: np.ndarray, prompt: str, cancel: Event) -> BackgroundResult:
        validate_rgb(reference)
        if cancel.is_set():
            raise BackgroundError("Cancelled before submission.")
        instruction = BACKGROUND_INSTRUCTION + prompt.strip()
        if not prompt.strip() or len(instruction) > 32000:
            raise BackgroundError("Enter a background description under 31,000 characters.")
        h, w = reference.shape[:2]
        if min(h, w) < 128 or max(h, w) > 8192 or max(h / w, w / h) > 3:
            raise BackgroundError("H3 preview requires sides 128–8192px and aspect ratio ≤ 3:1.")
        buffer = io.BytesIO()
        Image.fromarray(reference).save(buffer, format="PNG")
        data_uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        payload = {
            "model": "MiniMax-H3-Image",
            "prompt": instruction,
            "images": [{"image_url": data_uri}],
            "n": 1,
            "size": "auto",
            "aspect_ratio": f"{w}:{h}",
            "area": "1K",
            "response_format": "b64_json",
            "output_format": "png",
            "stream": False,
        }
        # Ratio terms in the API must be <=300. Approximate only the requested
        # generation canvas, then explicitly resample the returned background.
        from fractions import Fraction

        ratio = Fraction(w, h).limit_denominator(100)
        payload["aspect_ratio"] = f"{ratio.numerator}:{ratio.denominator}"
        body = json.dumps(payload).encode("utf-8")
        if len(body) > 64 * 1024 * 1024:
            raise BackgroundError("Encoded reference exceeds the API's 64 MiB request limit.")
        request = Request(
            MINIMAX_ENDPOINT,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        if cancel.is_set():
            raise BackgroundError("Cancelled before submission.")
        try:
            with self._opener.open(request, timeout=660) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            raise BackgroundError(
                f"MiniMax HTTP {exc.code}. No automatic retry was made."
            ) from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise BackgroundError(
                "Connection failed or timed out. The server may still finish and charge; "
                "check MiniMax before retrying."
            ) from None
        if cancel.is_set():
            raise BackgroundError("Result discarded. Server-side generation may still be charged.")
        if len(raw) > MAX_RESPONSE_BYTES:
            raise BackgroundError("Response exceeded the size limit; no automatic retry was made.")
        try:
            decoded = json.loads(raw)
            item = decoded["data"][0]
            if item.get("error"):
                raise BackgroundError(
                    "MiniMax returned an image error; review the provider account."
                )
            image_bytes = base64.b64decode(item["b64_json"], validate=True)
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise BackgroundError("Generated image exceeds the pixel limit.")
                # This feature is a display-referred prototype, not scene-linear EXR.
                rgb = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
            request_id = str(decoded.get("request_id", ""))[:200]
        except (
            KeyError,
            IndexError,
            TypeError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            binascii.Error,
            OSError,
        ):
            raise BackgroundError(
                "Invalid MiniMax image response; no automatic retry was made."
            ) from None
        return BackgroundResult(rgb, "minimax", "MiniMax-H3-Image", request_id)
