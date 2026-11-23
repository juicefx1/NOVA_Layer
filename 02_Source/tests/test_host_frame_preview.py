from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PIL import Image
from test_host_render_preflight import package as package
from test_host_session import FakeMediaReader
from test_render_commit_validation import candidate as candidate
from test_render_operation import preparation as preparation
from test_render_readiness import ready_input as ready_input

from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.host.session import HeadlessHostSession, HostSessionError


class SmallReader(FakeMediaReader):
    def inspect(self, path):
        return replace(super().inspect(path), width=12, height=8)

    def read_frame(self, path, frame_number):
        return np.full((8, 12, 3), 120, np.uint8)


@pytest.fixture
def preview_session(package):
    path, shot_id, layer_id = package
    for n in range(2, 5):
        Image.new("L", (12, 8), 127).save(path / f"mask{n}.png")
    with HeadlessHostSession(media_reader=SmallReader()) as session:
        session.open_project(path)
        shot = session.project.sequences[0].shots[0]
        shot.media.width, shot.media.height = 12, 8
        assert session.validate_media_link()["link_state"] == "linked"
        yield session, path, shot_id, layer_id


@pytest.mark.parametrize("mode", ["mask_refine", "color_affinity"])
def test_actual_preview_is_memory_only(preview_session, mode):
    session, path, shot_id, layer_id = preview_session
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    layer.alpha_extraction_recipe = AlphaExtractionRecipe(mode=mode)
    if mode == "color_affinity":
        Image.new("L", (12, 8), 255).save(path / "mask3.png")
    before = session.project.model_dump_json()
    manifest = (path / "manifest.json").read_bytes()
    result = session.render_frame_preview(shot_id=shot_id, layer_id=layer_id, frame_number=3)
    rgba = np.frombuffer(result.image.data, np.uint8).reshape(8, 12, 4)
    assert result.frame_number == 3 and result.color_policy == "source_rgb8"
    assert not result.premultiplied
    np.testing.assert_array_equal(rgba[:, :, :3], 120)
    if mode == "mask_refine":
        np.testing.assert_array_equal(rgba[:, :, 3], 127)
        assert result.alpha_extraction.algorithm == "direct_mask_rgba_v1"
    else:
        assert result.alpha_extraction.provider_id == "local.matting"
    assert session.project.model_dump_json() == before
    assert (path / "manifest.json").read_bytes() == manifest
    assert not layer.renders and not list((path / "renders").glob(".staging_*"))


@pytest.mark.parametrize("failure", ["range", "cancel_before", "cancel_during", "stale",
                                     "media_changed", "metadata_changed", "bad_mask",
                                     "bad_dimensions"])
def test_preview_failures_do_not_publish(preview_session, monkeypatch, failure):
    session, path, shot_id, layer_id = preview_session
    cancel = Event()
    frame = 3
    if failure == "range":
        frame = 10
    elif failure == "cancel_before":
        cancel.set()
    elif failure == "bad_mask":
        (path / "mask3.png").write_bytes(b"invalid")
    elif failure == "bad_dimensions":
        Image.new("L", (2, 2)).save(path / "mask3.png")
    else:
        original = session._media_reader.read_frame

        def changed_read(path, frame_number):
            if failure == "stale":
                session.project.name = "Changed during preview"
            elif failure == "cancel_during":
                cancel.set()
            elif failure == "metadata_changed":
                session._media_reader.frame_count += 1
            else:
                session._media_reader.fingerprint = "changed"
            return original(path, frame_number)

        monkeypatch.setattr(session._media_reader, "read_frame", changed_read)
    with pytest.raises(HostSessionError):
        session.render_frame_preview(shot_id=shot_id, layer_id=layer_id,
                                     frame_number=frame, should_cancel=cancel.is_set)
    assert not session.project.sequences[0].shots[0].smart_layers[0].renders


def test_unavailable_model_does_not_fall_back(preview_session, monkeypatch):
    import nova_layer.host.session as module

    session, _, shot_id, layer_id = preview_session
    session.project.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe = (
        AlphaExtractionRecipe(mode="neural_onnx")
    )
    monkeypatch.setattr(module, "matting_availability", lambda _: (False, "MODEL_MISSING"))
    with pytest.raises(HostSessionError, match="MODEL_MISSING"):
        session.render_frame_preview(shot_id=shot_id, layer_id=layer_id, frame_number=3)


@pytest.mark.parametrize("mode", ["mask_refine", "color_affinity"])
def test_actual_preview_without_qt_imports(preview_session, mode):
    import os
    import subprocess
    import sys
    from pathlib import Path

    session, path, shot_id, layer_id = preview_session
    session.project.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe = (
        AlphaExtractionRecipe(mode=mode)
    )
    Image.new("L", (12, 8), 255).save(path / "mask3.png")
    session.save()
    # The package transaction copies managed asset directories, not fixture-only
    # root PNGs; materialize these test inputs after the save as the base fixture does.
    for n in range(2, 5):
        Image.new("L", (12, 8), 255).save(path / f"mask{n}.png")
    assert session.close()
    script = """
import sys
class RejectQt:
    def find_spec(self, fullname, *args):
        if fullname.startswith(('PySide', 'PyQt')):
            raise RuntimeError('Qt import attempted: ' + fullname)
sys.meta_path.insert(0, RejectQt())
from uuid import UUID
import numpy as np
from nova_layer.host.session import HeadlessHostSession
from nova_layer.ports.media import MediaInfo
class Reader:
    def inspect(self, path):
        return MediaInfo(path, 'sha256:original', 100, 24, 12, 8, '1/24', 'rgb24')
    def read_frame(self, path, frame_number):
        return np.full((8, 12, 3), 120, np.uint8)
with HeadlessHostSession(media_reader=Reader()) as host:
    host.open_project(sys.argv[1])
    result = host.render_frame_preview(shot_id=UUID(sys.argv[2]), layer_id=UUID(sys.argv[3]),
                                       frame_number=3)
    assert len(result.image.data) == 8 * 12 * 4
    assert not host.project.sequences[0].shots[0].smart_layers[0].renders
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run([sys.executable, "-c", script, str(path), str(shot_id), str(layer_id)],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
