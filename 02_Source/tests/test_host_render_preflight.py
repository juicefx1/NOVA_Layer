import json
import sys
from uuid import uuid4

import pytest
from test_host_session import FakeMediaReader
from test_render_commit_validation import candidate as candidate
from test_render_operation import preparation as preparation
from test_render_readiness import ready_input as ready_input

from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.host.session import HeadlessHostSession, HostSessionError


@pytest.fixture
def package(tmp_path, preparation):
    project = preparation["project"]
    shot = project.sequences[0].shots[0]
    source = tmp_path / "source.mov"
    source.write_bytes(b"fake footage")
    shot.media.source_path = str(source)
    shot.media.fingerprint = "sha256:original"
    shot.media.width, shot.media.height, shot.media.frame_count = 1920, 1080, 100
    path = tmp_path / "Preflight.nova"
    JsonProjectStore().save(project, path)
    for _, reference in [(n, f"mask{n}.png") for n in range(2, 5)]:
        (path / reference).write_bytes(b"mask placeholder")
    return path, shot.id, shot.smart_layers[0].id


@pytest.mark.parametrize("mode", ["mask_refine", "color_affinity"])
def test_preflight_reports_recipe_without_save_or_inference(package, monkeypatch, mode):
    path, shot_id, layer_id = package
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(path)
        session.project.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe = (
            AlphaExtractionRecipe(mode=mode)
        )
        before = session.project.model_dump_json()
        manifest_before = (path / "manifest.json").read_bytes()
        monkeypatch.setattr(session, "save", lambda: pytest.fail("must not save"))
        report = session.render_preflight(shot_id=shot_id, layer_id=layer_id)
        assert report["ready"]
        assert report["request"]["execution"] == (
            "direct_mask" if mode == "mask_refine" else "matting"
        )
        assert report["request"]["frame_count"] == 3
        assert session.project.model_dump_json() == before
        assert (path / "manifest.json").read_bytes() == manifest_before
        assert not session.project.sequences[0].shots[0].smart_layers[0].renders


@pytest.mark.parametrize("failure", ["shot", "layer", "mask", "media", "model", "recovery",
                                     "old_anchor"])
def test_preflight_blockers(package, monkeypatch, failure):
    path, shot_id, layer_id = package
    reader = FakeMediaReader()
    with HeadlessHostSession(media_reader=reader) as session:
        session.open_project(path)
        if failure == "shot":
            shot_id = uuid4()
        elif failure == "layer":
            layer_id = uuid4()
        elif failure == "mask":
            (path / "mask3.png").unlink()
        elif failure == "media":
            reader.fingerprint = "changed"
        elif failure == "model":
            import nova_layer.host.session as module

            session.project.sequences[0].shots[0].smart_layers[0].alpha_extraction_recipe = (
                AlphaExtractionRecipe(mode="neural_onnx")
            )
            monkeypatch.setattr(module, "matting_availability", lambda _: (False, "MODEL_MISSING"))
        elif failure == "old_anchor":
            session.project.sequences[0].shots[0].smart_layers[0].frame_results[-1].frame_number = 3
        else:
            monkeypatch.setattr(session._store, "has_recovery", lambda _: True)
        before = session.project.model_dump_json()
        result = session.render_preflight(shot_id=shot_id, layer_id=layer_id)
        assert not result["ready"] and result["reason"] and result["request"] is None
        assert session.project.model_dump_json() == before


def test_preflight_requires_open_session():
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        with pytest.raises(HostSessionError, match="No project"):
            session.render_preflight(shot_id=uuid4(), layer_id=uuid4())


@pytest.mark.parametrize("valid", [True, False])
def test_deep_preflight_decodes_masks_and_reports_scope(package, valid):
    from PIL import Image

    path, shot_id, layer_id = package
    for n in range(2, 5):
        Image.new("L", (1920, 1080), 127).save(path / f"mask{n}.png")
    if not valid:
        (path / "mask3.png").write_bytes(b"broken PNG")
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(path)
        before = (path / "manifest.json").read_bytes()
        quick = session.render_preflight(shot_id=shot_id, layer_id=layer_id)
        assert quick["ready"] and quick["validation"]["mask_check"] == "existence"
        deep = session.render_preflight(shot_id=shot_id, layer_id=layer_id, verify_masks=True)
        assert deep["ready"] is valid
        assert deep["validation"]["mask_check"] == "decode"
        assert deep["validation"]["verified_mask_files"] == (3 if valid else 1)
        assert deep["validation"]["source_metadata_checked"]
        assert (path / "manifest.json").read_bytes() == before


def test_source_metadata_mismatch_blocks_even_with_same_fingerprint(package):
    path, shot_id, layer_id = package
    with HeadlessHostSession(media_reader=FakeMediaReader(frame_count=99)) as session:
        session.open_project(path)
        report = session.render_preflight(shot_id=shot_id, layer_id=layer_id)
        assert not report["ready"]
        assert "frame count" in report["reason"]
        assert not report["validation"]["source_metadata_checked"]


@pytest.mark.parametrize("blocked", [False, True])
def test_cli_preflight_json_and_exit_status(package, monkeypatch, capsys, blocked):
    from nova_layer import host_session

    path, shot_id, layer_id = package
    if blocked:
        layer_id = uuid4()
    monkeypatch.setattr(host_session, "HeadlessHostSession",
                        lambda: HeadlessHostSession(media_reader=FakeMediaReader()))
    monkeypatch.setattr(sys, "argv", ["nova-host-session", str(path), "render-preflight",
                                     "--shot-id", str(shot_id), "--layer-id", str(layer_id)])
    assert host_session.main() == (2 if blocked else 0)
    assert json.loads(capsys.readouterr().out)["ready"] is not blocked
    # CLI releases package ownership even on a blocked result.
    with HeadlessHostSession(media_reader=FakeMediaReader()) as reopened:
        reopened.open_project(path)


@pytest.mark.parametrize("command", ["render-preflight", "list-render-targets"])
def test_cli_preflight_imports_and_runs_without_qt(tmp_path, command):
    import os
    import subprocess
    from pathlib import Path

    from nova_layer.domain.models import Project

    path = tmp_path / "Empty.nova"
    JsonProjectStore().save(Project(name="Empty"), path)
    script = """
import sys
class RejectQt:
    def find_spec(self, fullname, *args):
        if fullname.startswith(('PySide', 'PyQt')):
            raise RuntimeError('Unexpected Qt dependency: ' + fullname)
sys.meta_path.insert(0, RejectQt())
from nova_layer.host_session import main
raise SystemExit(main())
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    args = [sys.executable, "-c", script, str(path), command]
    if command == "render-preflight":
        args.extend(["--shot-id", str(uuid4()), "--layer-id", str(uuid4())])
    result = subprocess.run(
        args,
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == (2 if command == "render-preflight" else 0), result.stderr
    if command == "render-preflight":
        assert not json.loads(result.stdout)["ready"]
    else:
        assert json.loads(result.stdout)["targets"] == []


def test_cli_deep_flag_rejects_existing_but_corrupt_masks(package, monkeypatch, capsys):
    from nova_layer import host_session

    path, shot_id, layer_id = package
    monkeypatch.setattr(host_session, "HeadlessHostSession",
                        lambda: HeadlessHostSession(media_reader=FakeMediaReader()))
    monkeypatch.setattr(sys, "argv", ["nova-host-session", str(path), "render-preflight",
                                     "--shot-id", str(shot_id), "--layer-id", str(layer_id),
                                     "--verify-masks"])
    assert host_session.main() == 2
    result = json.loads(capsys.readouterr().out)
    assert not result["ready"]
    assert result["validation"]["mask_check"] == "decode"
    assert "mask2.png" in result["reason"]
