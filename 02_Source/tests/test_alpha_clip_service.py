"""Headless clip computation contract; no QApplication or project owner needed."""

import os
import subprocess
import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
from nova_layer.app.video_extraction_service import VideoExtractionError, VideoExtractionService
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.object_workflow.ports.precision_extraction import (
    PrecisionExtractionError,
    PrecisionExtractionSuccess,
    RgbaImage,
)


class Engine:
    def __init__(self, cancel=None, change_provider=False, fail=False, wrong_size=False):
        self.requests = []
        self.cancel = cancel
        self.change_provider = change_provider
        self.fail = fail
        self.wrong_size = wrong_size

    def extract(self, request):
        self.requests.append(request)
        if self.cancel:
            self.cancel.set()
        if self.fail:
            return PrecisionExtractionError(request.request_id, "MODEL_MISSING", "missing", False)
        width = 1 if self.wrong_size else request.source_width
        image = RgbaImage(width, request.source_height, bytes(width * request.source_height * 4))
        return PrecisionExtractionSuccess(
            request.request_id, image, 1.0, "test.engine",
            str(len(self.requests)) if self.change_provider else "1",
            {"algorithm": "test", "backend": "cpu"},
        )


def request():
    return AlphaClipRequest(3, 4, ((3, "mask3"), (4, "mask4")), AlphaExtractionRecipe(
        mode="color_affinity", matting_unknown_radius=2,
    ))


def run(engine, staged, cancel=None, progress=None, sink=None):
    def stage(output):
        staged.append(output.frame_number)
        if sink:
            sink()
        return f"frame_{output.frame_number}.png"

    return extract_alpha_clip(
        request(), VideoExtractionService(engine),
        read_frame=lambda _: np.zeros((2, 3, 3), np.uint8),
        read_mask=lambda _: np.full((2, 3), 255, np.uint8),
        stage_frame=stage,
        should_cancel=(cancel or Event()).is_set,
        report_progress=progress or (lambda *_: None),
    )


def test_order_recipe_provenance_and_progress():
    engine, staged, progress = Engine(), [], []
    result = run(engine, staged, progress=lambda *args: progress.append(args))
    assert staged == [3, 4]
    assert [f.mask_reference for f in result.frames] == ["mask3", "mask4"]
    assert result.alpha_extraction.recipe == request().recipe
    assert result.alpha_extraction.provider_id == "test.engine"
    assert [(p[0], p[1]) for p in progress] == [(0, 2), (1, 2), (1, 2), (2, 2)]
    assert all(r.provider_options["extraction_settings"]["matting_unknown_radius"] == 2
               for r in engine.requests)


@pytest.mark.parametrize("sources", [(), ((3, "m"),), ((3, "m"), (3, "m")),
                                     ((4, "m"), (3, "m")), ((3, ""), (4, "m"))])
def test_invalid_coverage_is_rejected(sources):
    with pytest.raises(VideoExtractionError, match="one ordered mask"):
        AlphaClipRequest(3, 4, sources, AlphaExtractionRecipe())


def test_request_snapshots_mutable_sources():
    sources = [[3, "m3"], [4, "m4"]]
    snapshot = AlphaClipRequest(3, 4, sources, AlphaExtractionRecipe())
    sources[0][1] = "changed"
    assert snapshot.sources[0] == (3, "m3")


@pytest.mark.parametrize("when", ["before", "provider", "sink", "final_progress"])
def test_cancel_never_returns_publishable_result(when):
    cancel, staged = Event(), []
    engine = Engine(cancel=cancel if when == "provider" else None)
    if when == "before":
        cancel.set()

    def progress(current, total, message):
        if when == "final_progress" and current == total:
            cancel.set()

    with pytest.raises(VideoExtractionError) as error:
        run(engine, staged, cancel, progress, cancel.set if when == "sink" else None)
    assert error.value.code == "CANCELLED"
    assert staged == ([] if when in ("before", "provider") else
                      [3] if when == "sink" else [3, 4])


def test_provider_change_stops_before_staging_mixed_frame():
    staged = []
    with pytest.raises(VideoExtractionError) as error:
        run(Engine(change_provider=True), staged)
    assert error.value.code == "PROVIDER_CHANGED"
    assert staged == [3]  # caller must discard the transaction


@pytest.mark.parametrize("option, code", [("fail", "MODEL_MISSING"),
                                          ("wrong_size", "INVALID_OUTPUT")])
def test_bad_provider_result_is_not_staged(option, code):
    staged = []
    with pytest.raises(VideoExtractionError) as error:
        run(Engine(**{option: True}), staged)
    assert error.value.code == code
    assert not staged


def test_sink_failure_propagates_without_success():
    def fail():
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        run(Engine(), [], sink=fail)


def test_real_color_extraction_runs_without_qt_imports():
    script = """
import sys
class RejectQt:
    def find_spec(self, fullname, *args):
        if fullname.startswith(('PySide', 'PyQt')):
            raise RuntimeError('Qt import attempted: ' + fullname)
sys.meta_path.insert(0, RejectQt())
import numpy as np
from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
from nova_layer.app.alpha_extraction import create_matting_engine
from nova_layer.app.render_operation import prepare_render_operation
from nova_layer.app.video_extraction_service import VideoExtractionService
from nova_layer.domain.models import AlphaExtractionRecipe
recipe = AlphaExtractionRecipe(mode='color_affinity')
engine = create_matting_engine(recipe.mode)
try:
    result = extract_alpha_clip(
        AlphaClipRequest(0, 0, ((0, 'mask'),), recipe), VideoExtractionService(engine),
        read_frame=lambda _: np.zeros((16, 16, 3), np.uint8),
        read_mask=lambda _: np.full((16, 16), 255, np.uint8),
        stage_frame=lambda _: 'frame.png', should_cancel=lambda: False,
        report_progress=lambda *_: None,
    )
    assert result.alpha_extraction.provider_id == 'local.matting'
    assert len(result.frames) == 1
finally:
    engine.shutdown()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_lazy_exports_preserve_public_import_identity():
    from importlib import import_module

    import nova_layer.object_workflow as workflow
    import nova_layer.object_workflow.adapters as adapters
    from nova_layer.object_workflow.application.service import ObjectWorkflowService

    assert workflow.ObjectWorkflowService is ObjectWorkflowService
    assert set(adapters.__all__) == set(adapters._EXPORTS)
    for name, module in adapters._EXPORTS.items():
        direct_module = import_module(f"{adapters.__name__}.{module}")
        assert getattr(adapters, name) is getattr(direct_module, name)
    for package in (workflow, adapters):
        with pytest.raises(AttributeError):
            _ = package.nonexistent_adapter
