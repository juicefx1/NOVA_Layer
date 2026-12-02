"""ComfyUI HTTP client and BiRefNet-in-ComfyUI matting runtime (fake server, no network)."""

from __future__ import annotations

import base64
import io
import json
import re
from urllib import parse

import numpy as np
import pytest
from PIL import Image

from nova_layer.adapters.comfyui.client import (
    ComfyUICancelled,
    ComfyUIClient,
    ComfyUIError,
    HttpResponse,
    comfyui_url_from_env,
)
from nova_layer.adapters.comfyui.workflows import birefnet_mask_graph
from nova_layer.app.alpha_presets import hr_matting_model_installed
from nova_layer.object_workflow.adapters.birefnet_matting import BiRefNetMattingBackend
from nova_layer.object_workflow.adapters.comfyui_birefnet import (
    ComfyUIBiRefNetMattingBackend,
    birefnet_runtime,
    choose_birefnet_model,
    decode_comfyui_mask_8bit,
    probe_comfyui_birefnet,
)
from nova_layer.object_workflow.adapters.local_matting_extraction import (
    LocalMattingExtractionEngine,
)
from nova_layer.object_workflow.adapters.neural_matting import (
    MattingBackendError,
    MattingCancelled,
)
from nova_layer.object_workflow.adapters.trimap import (
    TRIMAP_BACKGROUND,
    TRIMAP_FOREGROUND,
    TRIMAP_UNKNOWN,
)
from nova_layer.object_workflow.domain.binary_mask import BinaryMask
from nova_layer.object_workflow.ports.precision_extraction import (
    PrecisionExtractionError,
    PrecisionExtractionRequest,
)

CORE_NODES = {
    "LoadImage", "LoadBackgroundRemovalModel", "RemoveBackground", "MaskToImage",
    "PreviewImage",
}


class FakeComfyUI:
    """In-memory ComfyUI: the mask it returns is the uploaded image's red channel."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        nodes: set[str] | None = None,
        polls_before_done: int = 1,
        fail_with: str | None = None,
        node_errors: dict[str, object] | None = None,
    ) -> None:
        self.models = ["birefnet.safetensors"] if models is None else models
        self.nodes = CORE_NODES if nodes is None else nodes
        self.polls_before_done = polls_before_done
        self.fail_with = fail_with
        self.node_errors = node_errors or {}
        self.uploads: dict[str, bytes] = {}
        self.graphs: list[dict[str, object]] = []
        self.history_polls = 0
        self.interrupted = 0
        self.calls: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def __call__(self, method, url, *, body, headers, timeout):
        parsed = parse.urlsplit(url)
        path = parsed.path
        self.calls.append((method, path))
        if path == "/system_stats":
            return _json({
                "system": {"comfyui_version": "0.34.0"},
                "devices": [{"type": "mps", "name": "mps"}],
            })
        if path.startswith("/object_info/"):
            node = parse.unquote(path.rsplit("/", 1)[1])
            return _json({node: {}}) if node in self.nodes else _json({})
        if path == "/models/background_removal":
            return _json(self.models)
        if path == "/upload/image":
            return self._upload(body, headers)
        if path == "/prompt":
            payload = json.loads(body)
            self.graphs.append(payload["prompt"])
            if self.node_errors:
                return _json({"prompt_id": "p", "node_errors": self.node_errors})
            return _json({"prompt_id": f"p{len(self.graphs)}", "number": 1, "node_errors": {}})
        if path == "/history" and method == "POST":
            self.deleted.extend(json.loads(body)["delete"])
            return HttpResponse(200, b"")
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[1]
            self.history_polls += 1
            if self.history_polls <= self.polls_before_done:
                return _json({})
            if self.fail_with:
                return _json({prompt_id: {"status": {
                    "status_str": "error", "completed": False,
                    "messages": [["execution_error", {
                        "node_type": "RemoveBackground", "exception_message": self.fail_with,
                    }]],
                }, "outputs": {}}})
            graph = self.graphs[-1]
            if graph.get("5", {}).get("class_type") == "NovaMaskPNG16":
                return _json({prompt_id: {
                    "status": {"status_str": "success", "completed": True},
                    "outputs": {"5": {"nova_mask16": [self._mask_png16()]}},
                }})
            return _json({prompt_id: {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"5": {"images": [
                    {"filename": "m.png", "subfolder": "", "type": "temp"}
                ]}},
            }})
        if path == "/view":
            return HttpResponse(200, self._mask_png())
        if path == "/interrupt":
            self.interrupted += 1
            return HttpResponse(200, b"")
        return HttpResponse(404, b"")

    def _upload(self, body: bytes, headers) -> HttpResponse:
        boundary = re.search(r"boundary=(.+)", headers["Content-Type"]).group(1)
        fields: dict[str, bytes] = {}
        filename = ""
        for part in body.split(b"--" + boundary.encode()):
            if b"\r\n\r\n" not in part:
                continue
            head, _, data = part.partition(b"\r\n\r\n")
            name = re.search(rb'name="([^"]+)"', head).group(1).decode()
            file_match = re.search(rb'filename="([^"]+)"', head)
            if file_match:
                filename = file_match.group(1).decode()
            fields[name] = data[:-2] if data.endswith(b"\r\n") else data
        assert fields["type"] == b"input" and fields["overwrite"] == b"true"
        self.uploads[filename] = fields["image"]
        return _json({"name": filename, "subfolder": fields["subfolder"].decode(), "type": "input"})

    def _mask_png16(self) -> str:
        last = list(self.uploads.values())[-1]
        red = np.asarray(Image.open(io.BytesIO(last)).convert("RGB"))[..., 0].astype(np.uint16)
        out = io.BytesIO()
        Image.fromarray(red * 257).save(out, format="PNG")
        return base64.b64encode(out.getvalue()).decode("ascii")

    def _mask_png(self) -> bytes:
        last = list(self.uploads.values())[-1]
        red = np.asarray(Image.open(io.BytesIO(last)).convert("RGB"))[..., 0]
        out = io.BytesIO()
        Image.fromarray(red, mode="L").convert("RGB").save(out, format="PNG")
        return out.getvalue()


def _json(data: object) -> HttpResponse:
    return HttpResponse(200, json.dumps(data).encode())


def _client(fake: FakeComfyUI, **kwargs) -> ComfyUIClient:
    return ComfyUIClient("http://comfy.test:8188", transport=fake, sleep=lambda _s: None, **kwargs)


class LabelTrimap:
    def __init__(self, labels, unknown_radius: int = 4):
        self.labels, self.unknown_radius = labels, unknown_radius

    def as_array(self):
        return self.labels


def _scene(height: int = 120, width: int = 160):
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[30:90, 50:110, 0] = 255
    rgb[30:90, 46:50, 0] = 128  # half-transparent edge column
    labels = np.full((height, width), TRIMAP_BACKGROUND, dtype=np.uint8)
    labels[26:94, 42:114] = TRIMAP_UNKNOWN
    labels[34:86, 54:106] = TRIMAP_FOREGROUND
    return rgb, labels


# -- client ------------------------------------------------------------------------

def test_url_from_env_defaults_and_strips_slash():
    assert comfyui_url_from_env({}) == "http://127.0.0.1:8188"
    assert comfyui_url_from_env({"NOVA_COMFYUI_URL": "http://pc:8000/"}) == "http://pc:8000"


def test_client_runs_graph_and_fetches_outputs():
    fake = FakeComfyUI(polls_before_done=2)
    client = _client(fake)
    png = io.BytesIO()
    Image.new("RGB", (4, 3), (200, 0, 0)).save(png, format="PNG")
    ref = client.upload_image(png.getvalue(), "crop.png")
    assert ref == "nova_layer/crop.png"
    results = client.run(birefnet_mask_graph(ref, "birefnet.safetensors"))
    assert len(results) == 1 and results[0][0].folder_type == "temp"
    assert Image.open(io.BytesIO(results[0][1])).size == (4, 3)
    graph = fake.graphs[0]
    assert graph["1"]["inputs"]["image"] == "nova_layer/crop.png"
    assert graph["3"]["class_type"] == "RemoveBackground"
    assert fake.history_polls == 3


def test_client_reports_rejected_workflow_and_execution_errors():
    with pytest.raises(ComfyUIError) as rejected:
        _client(FakeComfyUI(node_errors={"3": {"errors": ["bad"]}})).queue_prompt({})
    assert rejected.value.code == "WORKFLOW_REJECTED"
    failing = _client(FakeComfyUI(fail_with="MPS out of memory"))
    with pytest.raises(ComfyUIError) as failed:
        failing.wait_for_outputs(failing.queue_prompt({}))
    assert failed.value.code == "INFERENCE_FAILED"
    assert "RemoveBackground: MPS out of memory" in failed.value.message


def test_client_timeout_and_cancel_interrupt_the_server():
    fake = FakeComfyUI(polls_before_done=10**6)
    ticks = iter(range(10**6))
    client = ComfyUIClient(
        "http://comfy.test", transport=fake, timeout=3.0,
        sleep=lambda _s: None, clock=lambda: float(next(ticks)),
    )
    with pytest.raises(ComfyUIError) as timed_out:
        client.wait_for_outputs("p1")
    assert timed_out.value.code == "TIMEOUT" and fake.interrupted == 1
    with pytest.raises(ComfyUICancelled):
        _client(fake).wait_for_outputs("p1", should_cancel=lambda: True)
    assert fake.interrupted == 2


def test_history_poll_survives_a_busy_server_until_the_deadline():
    fake = FakeComfyUI(polls_before_done=1)
    misses = {"left": 2}

    def flaky(method, url, **kwargs):
        if "/history/" in url and misses["left"]:
            misses["left"] -= 1
            raise ComfyUIError("UNREACHABLE", "timed out")
        return fake(method, url, **kwargs)

    client = ComfyUIClient("http://comfy.test:8188", transport=flaky, sleep=lambda _s: None)
    assert client.wait_for_outputs(client.queue_prompt({}))
    assert misses["left"] == 0

    def down(method, url, **kwargs):
        raise ComfyUIError("UNREACHABLE", "x")

    ticks = iter(range(10**6))
    client = ComfyUIClient("http://comfy.test", transport=down, timeout=3.0,
                           sleep=lambda _s: None, clock=lambda: float(next(ticks)))
    with pytest.raises(ComfyUIError) as exc:
        client.wait_for_history_outputs("p1")
    assert exc.value.code == "UNREACHABLE"


def test_unreachable_server_is_a_clear_error():
    client = ComfyUIClient("http://127.0.0.1:9", timeout=1.0)
    with pytest.raises(ComfyUIError) as exc:
        client.system_stats()
    assert exc.value.code == "UNREACHABLE" and "127.0.0.1:9" in exc.value.message


def test_timeout_env_is_validated():
    assert ComfyUIClient(environ={"NOVA_COMFYUI_TIMEOUT": "42"}).timeout == 42.0
    with pytest.raises(ComfyUIError):
        ComfyUIClient(environ={"NOVA_COMFYUI_TIMEOUT": "soon"})


# -- runtime selection ---------------------------------------------------------------

def test_runtime_env_is_strict():
    assert birefnet_runtime({}) == "onnx"
    assert birefnet_runtime({"NOVA_BIREFNET_RUNTIME": " ComfyUI "}) == "comfyui"
    with pytest.raises(MattingBackendError) as exc:
        birefnet_runtime({"NOVA_BIREFNET_RUNTIME": "coreml"})
    assert exc.value.code == "CONFIG_INVALID"


def test_model_choice_prefers_hr_matting_weights():
    assert choose_birefnet_model([]) is None
    assert choose_birefnet_model(["birefnet.safetensors"]) == "birefnet.safetensors"
    assert choose_birefnet_model([
        "birefnet.safetensors", "birefnet_matting.safetensors", "BiRefNet_HR-matting.safetensors",
    ]) == "BiRefNet_HR-matting.safetensors"
    assert choose_birefnet_model([
        "birefnet_hr2k_matting_raw.safetensors", "birefnet_hr2k_matting_normfold.safetensors",
        "birefnet_matting_1024_normfold.safetensors", "birefnet.safetensors",
    ]) == "birefnet_hr2k_matting_normfold.safetensors"


# -- backend -------------------------------------------------------------------------

def test_backend_runs_crop_in_comfyui_and_places_alpha():
    rgb, labels = _scene()
    fake = FakeComfyUI(models=["birefnet.safetensors", "birefnet_hr_matting.safetensors"])
    backend = ComfyUIBiRefNetMattingBackend(client=_client(fake), environ={})
    alpha = backend.estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
    )
    assert alpha.shape == labels.shape and alpha.dtype == np.float32
    assert alpha[60, 80] == 1.0 and alpha[60, 47] == pytest.approx(128.5 / 255)
    assert alpha[60, 5] == 0.0  # outside the crop
    (uploaded,) = fake.uploads.values()
    crop = np.asarray(Image.open(io.BytesIO(uploaded)))
    y0, x0, y1, x1 = 0, 10, 120, 146  # crop_box with 32 px context, clamped
    assert crop.shape == (y1 - y0, x1 - x0, 3)
    np.testing.assert_array_equal(crop, rgb[y0:y1, x0:x1])
    assert fake.graphs[0]["2"]["inputs"]["bg_removal_name"] == "birefnet_hr_matting.safetensors"
    meta = backend.last_run_metadata
    assert meta["backend_id"] == "birefnet_comfyui" and meta["runtime"] == "comfyui"
    assert meta["execution_provider"] == "mps"
    assert meta["model_fingerprint"] == "comfyui:birefnet_hr_matting.safetensors"
    assert meta["comfyui"]["version"] == "0.34.0" and meta["comfyui"]["alpha_bit_depth"] == 8
    assert meta["inference_resolution"] == [1024, 1024] and meta["crop"] == [10, 0, 136, 120]
    # Server checks run once per backend, not per frame.
    backend.estimate_alpha(source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False)
    assert sum(1 for _m, path in fake.calls if path == "/system_stats") == 1
    assert len(fake.uploads) == 1  # one reused upload name per session


def test_backend_size_option_inserts_nova_resolution_node():
    rgb, labels = _scene()
    fake = FakeComfyUI(nodes=CORE_NODES | {"NovaBiRefNetResolution"})
    backend = ComfyUIBiRefNetMattingBackend(
        client=_client(fake), environ={"NOVA_COMFYUI_BIREFNET_SIZE": "1280"}
    )
    backend.estimate_alpha(source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False)
    graph = fake.graphs[0]
    assert graph["2s"] == {
        "class_type": "NovaBiRefNetResolution",
        "inputs": {"bg_removal_model": ["2", 0], "size": 1280},
    }
    assert graph["3"]["inputs"]["bg_removal_model"] == ["2s", 0]
    meta = backend.last_run_metadata
    assert meta["inference_resolution"] == [1280, 1280]
    assert meta["model_fingerprint"] == "comfyui:birefnet.safetensors@1280"
    assert meta["comfyui"]["input_size"] == 1280
    # Default size keeps the core-only graph (and the old fingerprint).
    assert "2s" not in birefnet_mask_graph("a.png", "m.safetensors")


def test_backend_size_option_needs_node_and_valid_value():
    rgb, labels = _scene()
    backend = ComfyUIBiRefNetMattingBackend(
        client=_client(FakeComfyUI()), environ={"NOVA_COMFYUI_BIREFNET_SIZE": "1280"}
    )
    with pytest.raises(MattingBackendError) as exc:
        backend.estimate_alpha(
            source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
        )
    assert exc.value.code == "BACKEND_UNAVAILABLE" and "custom_nodes" in exc.value.message
    for bad in ("1000", "abc", "64", "4096"):
        with pytest.raises(MattingBackendError) as exc:
            ComfyUIBiRefNetMattingBackend(
                client=_client(FakeComfyUI()), environ={"NOVA_COMFYUI_BIREFNET_SIZE": bad}
            )
        assert exc.value.code == "CONFIG_INVALID"


def test_nova_comfyui_resolution_node_copies_model():
    import importlib.util
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[1]
    path = root / "comfyui_nodes" / "nova_birefnet_resolution" / "__init__.py"
    spec = importlib.util.spec_from_file_location("nova_birefnet_resolution", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Model:
        image_size = 1024

    original = Model()
    node = module.NODE_CLASS_MAPPINGS["NovaBiRefNetResolution"]()
    (resized,) = node.apply(original, 1280)
    assert resized.image_size == 1280 and original.image_size == 1024
    with pytest.raises(ValueError):
        node.apply(original, 1000)
    with pytest.raises(RuntimeError):
        node.apply(object(), 1280)


def test_mask_decode_undoes_comfyui_truncation():
    codes = np.array([0, 1, 127, 253, 254, 255], dtype=np.uint8)
    decoded = decode_comfyui_mask_8bit(codes)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, [0.0, 1.5 / 255, 127.5 / 255, 253.5 / 255, 1.0, 1.0])


def test_backend_16bit_mask_transfer_reads_history_and_cleans_up():
    rgb, labels = _scene()
    fake = FakeComfyUI(nodes=CORE_NODES | {"NovaMaskPNG16"})
    backend = ComfyUIBiRefNetMattingBackend(
        client=_client(fake), environ={"NOVA_COMFYUI_MASK_BITS": "16"}
    )
    alpha = backend.estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
    )
    graph = fake.graphs[0]
    assert graph["5"] == {"class_type": "NovaMaskPNG16", "inputs": {"mask": ["3", 0]}}
    assert "4" not in graph
    # 16-bit: 128 * 257 / 65535 == 128 / 255 exactly, no 8-bit decode offset.
    assert alpha[60, 47] == pytest.approx(128 / 255, abs=1e-6)
    assert fake.deleted == ["p1"]
    assert not any(path == "/view" for _m, path in fake.calls)
    meta = backend.last_run_metadata
    assert meta["comfyui"]["alpha_bit_depth"] == 16
    assert meta["comfyui"]["alpha_decode"] == "png16_rounded_v1"


def test_backend_16bit_needs_node_and_valid_setting():
    rgb, labels = _scene()
    backend = ComfyUIBiRefNetMattingBackend(
        client=_client(FakeComfyUI()), environ={"NOVA_COMFYUI_MASK_BITS": "16"}
    )
    with pytest.raises(MattingBackendError) as exc:
        backend.estimate_alpha(
            source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
        )
    assert exc.value.code == "BACKEND_UNAVAILABLE" and "NovaMaskPNG16" in exc.value.message
    with pytest.raises(MattingBackendError) as exc:
        ComfyUIBiRefNetMattingBackend(
            client=_client(FakeComfyUI()), environ={"NOVA_COMFYUI_MASK_BITS": "12"}
        )
    assert exc.value.code == "CONFIG_INVALID"


def test_nova_mask_png16_node_round_trips():
    import importlib.util
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[1]
    path = root / "comfyui_nodes" / "nova_birefnet_resolution" / "__init__.py"
    spec = importlib.util.spec_from_file_location("nova_birefnet_nodes", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    masks = np.random.default_rng(0).random((2, 9, 11)).astype(np.float32)
    (first, second) = module.NovaMaskPNG16().encode(masks)["ui"]["nova_mask16"]
    from nova_layer.object_workflow.adapters.comfyui_birefnet import decode_comfyui_mask_png16

    decoded = decode_comfyui_mask_png16(second)
    assert decoded.shape == (9, 11)
    np.testing.assert_allclose(decoded, masks[1], atol=0.5 / 65535 + 1e-7)


def test_backend_nova_resample_sends_model_size_and_resizes_back():
    rgb, labels = _scene()
    fake = FakeComfyUI(nodes=CORE_NODES | {"NovaMaskPNG16"})
    backend = ComfyUIBiRefNetMattingBackend(
        client=_client(fake),
        environ={"NOVA_COMFYUI_MASK_BITS": "16", "NOVA_COMFYUI_BIREFNET_RESAMPLE": "nova"},
    )
    alpha = backend.estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False
    )
    (uploaded,) = fake.uploads.values()
    assert Image.open(io.BytesIO(uploaded)).size == (1024, 1024)
    assert alpha.shape == labels.shape
    assert alpha[60, 80] == pytest.approx(1.0, abs=1e-3)
    assert alpha[60, 5] == 0.0
    assert backend.last_run_metadata["comfyui"]["resample"] == "nova_bilinear_v1"
    with pytest.raises(MattingBackendError) as exc:
        ComfyUIBiRefNetMattingBackend(
            client=_client(FakeComfyUI()), environ={"NOVA_COMFYUI_BIREFNET_RESAMPLE": "nova"}
        )
    assert exc.value.code == "CONFIG_INVALID"


def test_bicubic_input_resample_reaches_the_model_input(monkeypatch):
    rgb, labels = _scene()
    fake = FakeComfyUI(nodes=CORE_NODES | {"NovaMaskPNG16"})
    backend = ComfyUIBiRefNetMattingBackend(
        client=_client(fake),
        environ={"NOVA_COMFYUI_MASK_BITS": "16", "NOVA_COMFYUI_BIREFNET_RESAMPLE": "nova"},
    )
    backend.estimate_alpha(
        source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False,
        input_resample="bicubic",
    )
    (uploaded,) = fake.uploads.values()
    crop = Image.fromarray(np.ascontiguousarray(rgb[0:120, 10:146]))
    expected = np.asarray(crop.resize((1024, 1024), Image.Resampling.BICUBIC))
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(uploaded))), expected)
    assert backend.last_run_metadata["input_resample"] == "bicubic"
    with pytest.raises(MattingBackendError):
        backend.estimate_alpha(
            source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: False,
            input_resample="lanczos",
        )


def test_engine_passes_recipe_input_resample_to_birefnet(monkeypatch):
    from nova_layer.app.alpha_extraction import recipe_options
    from nova_layer.domain.models import AlphaExtractionRecipe

    seen: list[str] = []

    class Recording(BiRefNetMattingBackend):
        def estimate_alpha(self, *, source_rgb, trimap, should_cancel, input_resample="x"):
            seen.append(input_resample)
            return np.zeros(source_rgb.shape[:2], np.float32)

    rgb, labels = _scene()
    engine = LocalMattingExtractionEngine(matting_backend="birefnet_onnx", backend=Recording())
    recipe = AlphaExtractionRecipe(mode="birefnet_onnx", matting_input_resample="bicubic")
    mask = (labels > 0).astype(np.uint8) * 255
    result = engine.extract(PrecisionExtractionRequest(
        request_id="r", source_width=rgb.shape[1], source_height=rgb.shape[0],
        source_rgb=rgb.tobytes(),
        mask=BinaryMask.from_pixels(rgb.shape[1], rgb.shape[0], mask.tobytes()),
        provider_options=recipe_options(recipe),
    ))
    assert seen == ["bicubic"]
    assert result.diagnostics["matting_input_resample"] == "bicubic"


def test_backend_errors_are_stable_matting_errors():
    rgb, labels = _scene()
    trimap = LabelTrimap(labels)
    cases = [
        (FakeComfyUI(nodes=CORE_NODES - {"RemoveBackground"}), {}, "BACKEND_UNAVAILABLE"),
        (FakeComfyUI(models=[]), {}, "MODEL_MISSING"),
        (FakeComfyUI(), {"NOVA_COMFYUI_BIREFNET_MODEL": "missing.safetensors"}, "MODEL_MISSING"),
        (FakeComfyUI(fail_with="boom"), {}, "INFERENCE_FAILED"),
    ]
    for fake, env, code in cases:
        backend = ComfyUIBiRefNetMattingBackend(client=_client(fake), environ=env)
        with pytest.raises(MattingBackendError) as exc:
            backend.estimate_alpha(source_rgb=rgb, trimap=trimap, should_cancel=lambda: False)
        assert exc.value.code == code, (code, exc.value.message)


def test_backend_cancel_interrupts_comfyui():
    rgb, labels = _scene()
    fake = FakeComfyUI(polls_before_done=10**6)
    backend = ComfyUIBiRefNetMattingBackend(client=_client(fake), environ={})
    calls = iter([False, False, True])
    with pytest.raises(MattingCancelled):
        backend.estimate_alpha(
            source_rgb=rgb, trimap=LabelTrimap(labels), should_cancel=lambda: next(calls, True)
        )
    assert fake.interrupted == 1


def test_probe_reports_model_and_device():
    status, message = probe_comfyui_birefnet(client=_client(FakeComfyUI()), environ={})
    assert status == "available" and "birefnet.safetensors on mps" in message
    status, message = probe_comfyui_birefnet(
        client=ComfyUIClient("http://127.0.0.1:9", timeout=1.0), environ={}
    )
    assert status == "unavailable" and message.startswith("BACKEND_UNAVAILABLE")


def test_engine_uses_comfyui_runtime_only_when_selected(monkeypatch):
    monkeypatch.delenv("NOVA_BIREFNET_RUNTIME", raising=False)
    engine = LocalMattingExtractionEngine(matting_backend="birefnet_onnx")
    assert type(engine._resolve_backend("birefnet_onnx")) is BiRefNetMattingBackend
    monkeypatch.setenv("NOVA_BIREFNET_RUNTIME", "comfyui")
    engine = LocalMattingExtractionEngine(matting_backend="birefnet_onnx")
    assert isinstance(engine._resolve_backend("birefnet_onnx"), ComfyUIBiRefNetMattingBackend)
    assert hr_matting_model_installed()


def test_engine_with_unreachable_comfyui_fails_instead_of_falling_back(monkeypatch):
    monkeypatch.setenv("NOVA_BIREFNET_RUNTIME", "comfyui")
    monkeypatch.setenv("NOVA_COMFYUI_URL", "http://127.0.0.1:9")
    rgb, _labels = _scene(48, 64)
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[12:36, 16:48] = 255
    engine = LocalMattingExtractionEngine(matting_backend="birefnet_onnx")
    outcome = engine.extract(PrecisionExtractionRequest(
        request_id="r", source_width=64, source_height=48, source_rgb=rgb.tobytes(),
        mask=BinaryMask.from_pixels(64, 48, mask.tobytes()),
    ))
    assert isinstance(outcome, PrecisionExtractionError)
    assert outcome.error_code == "BACKEND_UNAVAILABLE"
