import json
import sys
from threading import Event

import numpy as np
import pytest
from PIL import Image
from test_host_frame_preview import SmallReader
from test_host_frame_preview import preview_session as preview_session
from test_host_render_preflight import package as package
from test_render_commit_validation import candidate as candidate
from test_render_operation import preparation as preparation
from test_render_readiness import ready_input as ready_input

from nova_layer.host.session import HeadlessHostSession, HostSessionError


def test_external_png_pixels_and_manifest_unchanged(preview_session, tmp_path):
    session, package_path, shot_id, layer_id = preview_session
    before = (package_path / "manifest.json").read_bytes()
    output = tmp_path / "preview.png"
    report = session.export_frame_preview(
        output, shot_id=shot_id, layer_id=layer_id, frame_number=3,
    )
    with Image.open(output) as image:
        assert image.mode == "RGBA" and image.size == (12, 8)
        rgba = np.asarray(image)
        np.testing.assert_array_equal(rgba[:, :, :3], 120)
        np.testing.assert_array_equal(rgba[:, :, 3], 127)
    assert not report["published_to_project"]
    assert (package_path / "manifest.json").read_bytes() == before
    assert not list(tmp_path.glob(".nova-preview-*"))


@pytest.mark.parametrize("kind", ["existing", "inside", "symlink", "suffix", "parent"])
def test_invalid_output_rejected_before_computation(preview_session, tmp_path, monkeypatch, kind):
    session, path, shot_id, layer_id = preview_session
    output = tmp_path / "preview.png"
    if kind == "existing":
        output.write_bytes(b"keep")
    elif kind == "inside":
        output = path / "preview.png"
    elif kind == "symlink":
        output.symlink_to(path / "preview.png")
    elif kind == "suffix":
        output = tmp_path / "preview.jpg"
    else:
        output = tmp_path / "missing" / "preview.png"
    monkeypatch.setattr(session, "render_frame_preview", lambda **_: pytest.fail("no inference"))
    with pytest.raises(HostSessionError):
        session.export_frame_preview(output, shot_id=shot_id, layer_id=layer_id, frame_number=3)
    if kind == "existing":
        assert output.read_bytes() == b"keep"


@pytest.mark.parametrize("failure", ["cancel", "encode", "collision", "durability"])
def test_failed_export_never_overwrites_or_reports_success(
    preview_session, tmp_path, monkeypatch, failure,
):
    import nova_layer.adapters.persistence.durability as durability
    import nova_layer.host.frame_preview as module

    session, _, shot_id, layer_id = preview_session
    output = tmp_path / "preview.png"
    cancel = Event()
    if failure == "cancel":
        cancel.set()
    elif failure == "encode":
        def fail_save(*args, **kwargs):
            raise OSError("disk full")
        monkeypatch.setattr(Image.Image, "save", fail_save)
    elif failure == "collision":
        link = module.os.link

        def collide(source, destination):
            output.write_bytes(b"another writer")
            link(source, destination)
        monkeypatch.setattr(module.os, "link", collide)
    else:
        def fail_sync(_):
            raise OSError("sync failed")
        monkeypatch.setattr(durability, "directory_durability_barrier", fail_sync)
    with pytest.raises(HostSessionError) as error:
        session.export_frame_preview(output, shot_id=shot_id, layer_id=layer_id,
                                     frame_number=3, should_cancel=cancel.is_set)
    if failure == "collision":
        assert output.read_bytes() == b"another writer"
    elif failure == "durability":
        assert output.is_file() and "preserved" in str(error.value)
    else:
        assert not output.exists()
    assert not list(tmp_path.glob(".nova-preview-*"))


def test_cli_preview_export(preview_session, tmp_path, monkeypatch, capsys):
    from nova_layer import host_session

    session, path, shot_id, layer_id = preview_session
    session.save()
    for n in range(2, 5):
        Image.new("L", (12, 8), 127).save(path / f"mask{n}.png")
    session.close()
    monkeypatch.setattr(host_session, "HeadlessHostSession",
                        lambda: HeadlessHostSession(media_reader=SmallReader()))
    output = tmp_path / "cli-preview.png"
    monkeypatch.setattr(sys, "argv", ["nova-host-session", str(path), "preview-frame",
                                     "--shot-id", str(shot_id), "--layer-id", str(layer_id),
                                     "--frame", "3", "--output", str(output)])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["output"] == str(output)
    assert output.is_file()
    assert host_session.main() == 1
    assert "already exists" in json.loads(capsys.readouterr().out)["error"]
