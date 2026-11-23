import base64
import io
import json
from threading import Event
from urllib.error import HTTPError

import numpy as np
import pytest
from PIL import Image

from nova_layer.adapters.media.image_sequence_reader import ImageSequenceReader
from nova_layer.app.ai_background import (
    BackgroundError,
    BackgroundResult,
    MiniMaxBackgroundEngine,
    NoRedirect,
    composite_background,
)
from nova_layer.app.project_controller import ProjectController
from nova_layer.domain.models import BoundingRegion, ExtractionPreview
from nova_layer.ui.ai_background_dialog import AIBackgroundDialog


class FakeTransport:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        if self.error:
            raise self.error
        return io.BytesIO(json.dumps(self.payload).encode())


def response(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return {
        "data": [{"b64_json": base64.b64encode(stream.getvalue()).decode()}],
        "request_id": "test-request",
    }


def test_linear_composite_preserves_foreground_and_uses_background():
    fg = np.array(
        [[[255, 255, 255, 255], [255, 255, 255, 0], [255, 255, 255, 128]]], dtype=np.uint8
    )
    bg = np.zeros((1, 3, 3), dtype=np.uint8)
    original = fg.copy()
    out = composite_background(fg, bg)
    assert out[0, 0].tolist() == [255] * 3
    assert out[0, 1].tolist() == [0] * 3
    assert 187 <= out[0, 2, 0] <= 189
    np.testing.assert_array_equal(fg, original)


def test_adapter_contract_and_resizing():
    transport = FakeTransport(response(np.full((20, 30, 3), 77, dtype=np.uint8)))
    engine = MiniMaxBackgroundEngine("not-a-real-key", opener=transport)
    reference = np.full((128, 256, 3), 100, dtype=np.uint8)
    result = engine.generate(reference, "Moonlit empty street", Event())
    assert result.rgb.shape == reference.shape
    assert (result.rgb == 77).all()
    assert result.request_id == "test-request"
    request, timeout = transport.calls[0]
    assert timeout >= 600
    assert request.full_url == "https://api.minimax.io/v1/images/edits"
    body = json.loads(request.data)
    assert body["images"][0]["image_url"].startswith("data:image/png;base64,")
    assert body["response_format"] == "b64_json"
    assert body["output_format"] == "png"
    assert body["n"] == 1
    assert "mask" not in body
    assert "not-a-real-key" not in json.dumps(body)


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("secret"), HTTPError("https://api.minimax.io", 401, "secret", {}, None)],
)
def test_api_failures_never_retry_or_expose_response(failure):
    transport = FakeTransport(error=failure)
    engine = MiniMaxBackgroundEngine("secret", opener=transport)
    with pytest.raises(BackgroundError) as error:
        engine.generate(np.zeros((128, 128, 3), dtype=np.uint8), "sky", Event())
    assert "secret" not in str(error.value)
    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    "payload", [{}, {"data": []}, {"data": [{"error": "private"}]}, {"data": [{"b64_json": "bad"}]}]
)
def test_invalid_response_is_not_a_success(payload):
    engine = MiniMaxBackgroundEngine("key", opener=FakeTransport(payload))
    with pytest.raises(BackgroundError):
        engine.generate(np.zeros((128, 128, 3), dtype=np.uint8), "sky", Event())


def test_cancel_before_send_and_redirect_refusal():
    transport = FakeTransport()
    engine = MiniMaxBackgroundEngine("key", opener=transport)
    cancel = Event()
    cancel.set()
    with pytest.raises(BackgroundError, match="Cancelled"):
        engine.generate(np.zeros((128, 128, 3), dtype=np.uint8), "sky", cancel)
    assert not transport.calls
    assert NoRedirect().redirect_request(None, None, 307, "", {}, "https://other") is None


@pytest.fixture
def controller_with_preview(tmp_path, qapp):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (128, 128), "white").save(source / "0000.png")
    controller = ProjectController(media_reader=ImageSequenceReader())
    controller.create_project("AI Background", tmp_path)
    controller.import_media(source)
    controller.update_artist_guidance([], BoundingRegion(x=0, y=0, width=1, height=1))
    rgba = np.full((128, 128, 4), 255, dtype=np.uint8)
    rgba[:, 64:, 3] = 0
    path = controller.package_path / "previews/test.png"
    path.parent.mkdir(exist_ok=True)
    Image.fromarray(rgba).save(path)
    controller.active_shot.smart_layers[0].extraction_previews.append(
        ExtractionPreview(
            frame_number=0, image_reference="previews/test.png", mask_reference="mask"
        )
    )
    return controller, rgba


def test_candidate_persistence_stale_context_and_original_preservation(controller_with_preview):
    controller, rgba = controller_with_preview
    layer = controller.active_shot.smart_layers[0]
    before = layer.model_dump(exclude={"ai_backgrounds"})
    result = BackgroundResult(np.zeros((128, 128, 3), dtype=np.uint8), "test", "test")
    context = controller.ai_background_context()
    assert not controller.save_ai_background_candidate(
        context="stale", frame_number=0, foreground=rgba, result=result, prompt="sky"
    )
    assert controller.save_ai_background_candidate(
        context=context, frame_number=0, foreground=rgba, result=result, prompt="sky"
    )
    assert layer.model_dump(exclude={"ai_backgrounds"}) == before
    assert not controller.save_ai_background_candidate(
        context=context, frame_number=0, foreground=rgba, result=result, prompt="sky"
    )
    assert controller.open_project(controller.package_path)
    record = controller.active_shot.smart_layers[0].ai_backgrounds[0]
    assert record.status == "candidate"
    with Image.open(controller.package_path / record.foreground_reference) as image:
        np.testing.assert_array_equal(np.asarray(image), rgba)
    with Image.open(controller.package_path / record.composite_reference) as image:
        out = np.asarray(image)
        assert (out[:, :64] == 255).all()
        assert (out[:, 64:] == 0).all()


def test_dialog_explicit_submission_and_candidate_flow(controller_with_preview, qtbot):
    controller, _rgba = controller_with_preview
    calls = []

    class FakeEngine:
        def __init__(self, key):
            pass

        def generate(self, reference, prompt, cancel):
            calls.append(prompt)
            return BackgroundResult(np.zeros_like(reference), "test", "offline-test")

    dialog = AIBackgroundDialog(controller, engine_factory=FakeEngine)
    qtbot.addWidget(dialog)
    dialog.prompt.setPlainText("empty night street")
    dialog.generate()
    assert not calls
    dialog.consent.setChecked(True)
    dialog.generate()
    qtbot.waitUntil(lambda: not dialog.jobs.is_running)
    assert calls == ["empty night street"]
    assert dialog.save_button.isEnabled()
    assert not dialog.consent.isChecked()
    dialog.save_candidate()
    assert len(controller.active_shot.smart_layers[0].ai_backgrounds) == 1
    dialog.history.setCurrentIndex(1)
    assert "Composite" in dialog.views
    assert not dialog.save_button.isEnabled()
    dialog.key.setText("session-only-test-key")
    dialog.reject()
    assert not dialog.key.text()


def test_pending_network_worker_blocks_close_and_discards_on_cancel(
    controller_with_preview, qtbot,
):
    controller, _ = controller_with_preview
    entered, finish = Event(), Event()

    class SlowEngine:
        def __init__(self, key):
            pass

        def generate(self, reference, prompt, cancel):
            entered.set()
            finish.wait(5)
            return BackgroundResult(np.zeros_like(reference), "test", "test")

    dialog = AIBackgroundDialog(controller, engine_factory=SlowEngine)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.prompt.setPlainText("sky")
    dialog.consent.setChecked(True)
    dialog.generate()
    try:
        qtbot.waitUntil(entered.is_set)
        dialog.reject()
        assert dialog.isVisible()
        assert not controller.shutdown(timeout_ms=0)
    finally:
        finish.set()
    qtbot.waitUntil(lambda: not dialog.jobs.is_running)
    assert dialog.result is None
    assert not controller.active_shot.smart_layers[0].ai_backgrounds
    dialog.reject()
    assert not controller._auxiliary_jobs


def test_invalid_dimensions_or_key_prevent_submission():
    with pytest.raises(BackgroundError, match="invalid characters"):
        MiniMaxBackgroundEngine("secret\nkey")
    transport = FakeTransport()
    engine = MiniMaxBackgroundEngine("key", opener=transport)
    with pytest.raises(BackgroundError, match="128"):
        engine.generate(np.zeros((10, 10, 3), dtype=np.uint8), "sky", Event())
    assert not transport.calls
