"""Minimal, dependency-free client for the ComfyUI HTTP API.

Only the endpoints NOVA needs: ``/system_stats``, ``/object_info/{node}``,
``/models/{folder}``, ``/upload/image``, ``/prompt``, ``/history/{id}``, ``/view`` and
``/interrupt``. The transport is injectable so tests run without a server.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib import error as urlerror
from urllib import parse, request

ENV_COMFYUI_URL = "NOVA_COMFYUI_URL"
ENV_COMFYUI_TIMEOUT = "NOVA_COMFYUI_TIMEOUT"
DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_TIMEOUT_SECONDS = 600.0
POLL_INTERVAL_SECONDS = 0.1
CancelChecker = Callable[[], bool]


class ComfyUIError(RuntimeError):
    """Stable error for ComfyUI calls; ``code`` mirrors MattingBackendError codes."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ComfyUICancelled(Exception):
    """Raised when should_cancel() returns True while waiting for ComfyUI."""


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    body: bytes


class HttpTransport(Protocol):
    def __call__(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None,
        headers: Mapping[str, str],
        timeout: float,
    ) -> HttpResponse: ...


class UrllibTransport:
    """Standard-library transport. Connection failures become ComfyUIError(UNREACHABLE)."""

    def __call__(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None,
        headers: Mapping[str, str],
        timeout: float,
    ) -> HttpResponse:
        req = request.Request(url, data=body, method=method, headers=dict(headers))
        try:
            with request.urlopen(req, timeout=timeout) as response:  # noqa: S310
                return HttpResponse(int(response.status), response.read())
        except urlerror.HTTPError as exc:
            return HttpResponse(int(exc.code), exc.read() or b"")
        except (urlerror.URLError, TimeoutError, ConnectionError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ComfyUIError(
                "UNREACHABLE", f"ComfyUI server not reachable at {url}: {reason}"
            ) from exc


@dataclass(frozen=True, slots=True)
class ComfyUIOutputImage:
    node_id: str
    filename: str
    subfolder: str
    folder_type: str


def comfyui_url_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    value = env.get(ENV_COMFYUI_URL, "").strip()
    return (value or DEFAULT_COMFYUI_URL).rstrip("/")


def _timeout_from_env(environ: Mapping[str, str] | None) -> float:
    env = environ if environ is not None else os.environ
    raw = env.get(ENV_COMFYUI_TIMEOUT, "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ComfyUIError("CONFIG_INVALID", f"{ENV_COMFYUI_TIMEOUT} must be seconds") from exc
    if value <= 0:
        raise ComfyUIError("CONFIG_INVALID", f"{ENV_COMFYUI_TIMEOUT} must be positive")
    return value


class ComfyUIClient:
    """Talks to one ComfyUI server. Thread-compatible (no shared mutable state)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        transport: HttpTransport | None = None,
        timeout: float | None = None,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = (base_url or comfyui_url_from_env(environ)).rstrip("/")
        self._transport: HttpTransport = transport or UrllibTransport()
        self.timeout = float(timeout) if timeout is not None else _timeout_from_env(environ)
        self.client_id = f"nova-layer-{uuid.uuid4().hex[:12]}"
        self._sleep = sleep
        self._clock = clock

    # -- low level -----------------------------------------------------------------
    def _call(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        url = self.base_url + path
        if query:
            url += "?" + parse.urlencode(dict(query))
        return self._transport(
            method, url, body=body, headers=dict(headers or {}), timeout=timeout
        )

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._call(method, path, **kwargs)
        if response.status == 404:
            raise ComfyUIError("NOT_FOUND", f"ComfyUI {path} returned 404")
        if response.status >= 400:
            raise ComfyUIError(
                "REQUEST_FAILED", f"ComfyUI {path} returned {response.status}: "
                + _error_text(response.body)
            )
        try:
            return json.loads(response.body.decode("utf-8") or "null")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComfyUIError("BAD_RESPONSE", f"ComfyUI {path} returned non-JSON") from exc

    # -- queries -------------------------------------------------------------------
    def system_stats(self) -> dict[str, Any]:
        data = self._json("GET", "/system_stats", timeout=5.0)
        if not isinstance(data, dict):
            raise ComfyUIError("BAD_RESPONSE", "system_stats is not an object")
        return data

    def has_node(self, node_class: str) -> bool:
        try:
            data = self._json("GET", f"/object_info/{parse.quote(node_class)}")
        except ComfyUIError as exc:
            if exc.code == "NOT_FOUND":
                return False
            raise
        return isinstance(data, dict) and node_class in data

    def list_models(self, folder: str) -> list[str]:
        data = self._json("GET", f"/models/{parse.quote(folder)}")
        if not isinstance(data, list):
            raise ComfyUIError("BAD_RESPONSE", f"/models/{folder} is not a list")
        return sorted(str(item) for item in data)

    # -- execution -----------------------------------------------------------------
    def upload_image(self, png: bytes, name: str, *, subfolder: str = "nova_layer") -> str:
        """Upload PNG bytes to ComfyUI's input folder; returns the LoadImage reference."""
        boundary = f"----nova{uuid.uuid4().hex}"
        parts: list[bytes] = []
        for field, value in (("type", "input"), ("subfolder", subfolder), ("overwrite", "true")):
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n'
                f"{value}\r\n".encode()
            )
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="{name}"\r\nContent-Type: image/png\r\n\r\n'
            ).encode()
            + png
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        data = self._json(
            "POST",
            "/upload/image",
            body=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            timeout=60.0,
        )
        if not isinstance(data, dict) or "name" not in data:
            raise ComfyUIError("BAD_RESPONSE", "upload/image returned no name")
        sub = str(data.get("subfolder") or "")
        return f"{sub}/{data['name']}" if sub else str(data["name"])

    def queue_prompt(self, graph: Mapping[str, Any]) -> str:
        payload = json.dumps({"prompt": graph, "client_id": self.client_id}).encode("utf-8")
        response = self._call(
            "POST", "/prompt", body=payload,
            headers={"Content-Type": "application/json"}, timeout=30.0,
        )
        if response.status >= 400:
            raise ComfyUIError("WORKFLOW_REJECTED", _error_text(response.body))
        try:
            data = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ComfyUIError("BAD_RESPONSE", "prompt returned non-JSON") from exc
        if data.get("node_errors"):
            raise ComfyUIError("WORKFLOW_REJECTED", json.dumps(data["node_errors"])[:2000])
        prompt_id = data.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyUIError("BAD_RESPONSE", "prompt returned no prompt_id")
        return prompt_id

    def wait_for_outputs(
        self,
        prompt_id: str,
        *,
        should_cancel: CancelChecker | None = None,
    ) -> list[ComfyUIOutputImage]:
        """Poll history until the prompt finishes; return its output images in node order."""
        return _output_images(self.wait_for_history_outputs(prompt_id, should_cancel=should_cancel))

    def wait_for_history_outputs(
        self,
        prompt_id: str,
        *,
        should_cancel: CancelChecker | None = None,
    ) -> dict[str, Any]:
        """Poll history until the prompt finishes; return its raw ``outputs`` mapping."""
        deadline = self._clock() + self.timeout
        while True:
            if should_cancel is not None and should_cancel():
                self.interrupt()
                raise ComfyUICancelled()
            try:
                history = self._json("GET", f"/history/{parse.quote(prompt_id)}")
            except ComfyUIError as exc:
                # The prompt is already queued: a busy server (a model loading, memory swapping)
                # can miss one poll. Keep polling until the deadline instead of failing the job
                # (2026-12-02: a SAM 3.1 detection run died on one 30 s history timeout).
                if exc.code != "UNREACHABLE" or self._clock() > deadline:
                    raise
                self._sleep(POLL_INTERVAL_SECONDS)
                continue
            entry = history.get(prompt_id) if isinstance(history, dict) else None
            if isinstance(entry, dict):
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise ComfyUIError("INFERENCE_FAILED", _execution_error(status))
                if status.get("completed", True) and "outputs" in entry:
                    outputs = entry["outputs"]
                    return outputs if isinstance(outputs, dict) else {}
            if self._clock() > deadline:
                self.interrupt()
                raise ComfyUIError(
                    "TIMEOUT", f"ComfyUI prompt {prompt_id} did not finish in {self.timeout:g} s"
                )
            self._sleep(POLL_INTERVAL_SECONDS)

    def fetch_image(self, image: ComfyUIOutputImage) -> bytes:
        response = self._call(
            "GET", "/view",
            query={
                "filename": image.filename,
                "subfolder": image.subfolder,
                "type": image.folder_type,
            },
            timeout=60.0,
        )
        if response.status >= 400:
            raise ComfyUIError("REQUEST_FAILED", f"view {image.filename}: {response.status}")
        return response.body

    def run(
        self,
        graph: Mapping[str, Any],
        *,
        should_cancel: CancelChecker | None = None,
    ) -> list[tuple[ComfyUIOutputImage, bytes]]:
        prompt_id = self.queue_prompt(graph)
        images = self.wait_for_outputs(prompt_id, should_cancel=should_cancel)
        return [(image, self.fetch_image(image)) for image in images]

    def run_ui_outputs(
        self,
        graph: Mapping[str, Any],
        *,
        should_cancel: CancelChecker | None = None,
    ) -> dict[str, Any]:
        """Run a graph whose results come back inside the history (UI outputs), then delete
        that history entry so large payloads do not pile up in the server's memory."""
        prompt_id = self.queue_prompt(graph)
        outputs = self.wait_for_history_outputs(prompt_id, should_cancel=should_cancel)
        try:
            self._call(
                "POST", "/history", body=json.dumps({"delete": [prompt_id]}).encode(),
                headers={"Content-Type": "application/json"}, timeout=10.0,
            )
        except ComfyUIError:
            pass
        return outputs

    def interrupt(self) -> None:
        try:
            self._call("POST", "/interrupt", body=b"", timeout=5.0)
        except ComfyUIError:
            pass


def _error_text(body: bytes) -> str:
    text = body.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text[:2000]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            message = str(err.get("message", ""))
            details = str(err.get("details", ""))
            nodes = data.get("node_errors")
            suffix = f" {json.dumps(nodes)[:1500]}" if nodes else ""
            return (f"{message} {details}".strip() + suffix)[:2000]
    return text[:2000]


def _execution_error(status: Mapping[str, Any]) -> str:
    for message in status.get("messages") or []:
        if isinstance(message, list | tuple) and len(message) == 2:
            kind, detail = message
            if kind == "execution_error" and isinstance(detail, dict):
                node = detail.get("node_type", "?")
                return f"{node}: {detail.get('exception_message', 'execution error')}".strip()
    return "ComfyUI reported an execution error"


def _output_images(outputs: Any) -> list[ComfyUIOutputImage]:
    found: list[ComfyUIOutputImage] = []
    if not isinstance(outputs, dict):
        return found
    for node_id in sorted(outputs, key=lambda key: (len(str(key)), str(key))):
        node_out = outputs[node_id]
        for item in (node_out or {}).get("images", []) if isinstance(node_out, dict) else []:
            if isinstance(item, dict) and "filename" in item:
                found.append(
                    ComfyUIOutputImage(
                        node_id=str(node_id),
                        filename=str(item["filename"]),
                        subfolder=str(item.get("subfolder", "")),
                        folder_type=str(item.get("type", "output")),
                    )
                )
    return found
