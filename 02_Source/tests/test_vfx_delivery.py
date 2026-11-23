"""Read-only NOVA VFX handoff contract; no legacy VFX project writes."""

import json
import sys
from hashlib import sha256

import pytest
from test_host_clip_render import candidate as candidate
from test_host_clip_render import clip_session as clip_session
from test_host_clip_render import package as package
from test_host_clip_render import preparation as preparation
from test_host_clip_render import preview_session as preview_session
from test_host_clip_render import ready_input as ready_input

from nova_layer.host.vfx_delivery import inspect_vfx_delivery


def test_vfx_delivery_describes_verified_frames_and_source_policy(clip_session, tmp_path):
    session, _, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    destination = tmp_path / "vfx-delivery.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    result = inspect_vfx_delivery(destination)
    assert result["format_version"] == 1
    assert result["snapshot_manifest_sha256"] == sha256(
        (destination / "manifest.json").read_bytes()
    ).hexdigest()
    assert result["project_id"] == str(session.project.id)
    assert result["shot_id"] == str(shot_id) and result["layer_id"] == str(layer_id)
    assert result["render_version"] == 1 and result["layer_version"] >= 1
    assert result["source_relink_required"]
    assert result["color_policy"] == "source_rgb8"
    assert result["alpha_association"] == "straight" and not result["scene_linear"]
    assert result["pixel_aspect"] is None and result["orientation"] is None
    assert [frame["frame_number"] for frame in result["frames"]] == [2, 3, 4]
    for frame in result["frames"]:
        assert (destination / frame["rgba_reference"]).is_file()
        assert (destination / frame["mask_reference"]).is_file()
    assert result["alpha_extraction"]["algorithm"] == "direct_mask_rgba_v1"


def test_vfx_delivery_rejects_unsupported_color_even_with_valid_bundle_hashes(
    clip_session, tmp_path,
):
    session, _, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    destination = tmp_path / "wrong-color.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    sidecar = destination / "assets" / "renders" / "v0001" / "color_policy.json"
    payload = json.loads(sidecar.read_text())
    payload["color_policy"] = "scene_linear"
    sidecar.write_text(json.dumps(payload))
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["assets"]:
        if item["reference"] == "renders/v0001/color_policy.json":
            item["sha256"] = sha256(sidecar.read_bytes()).hexdigest()
            item["bytes"] = sidecar.stat().st_size
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="color or alpha"):
        inspect_vfx_delivery(destination)


def test_vfx_delivery_cli_never_opens_layer_project(clip_session, tmp_path, monkeypatch, capsys):
    from nova_layer import host_session

    session, _, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    destination = tmp_path / "vfx-cli.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(destination), "inspect-vfx-delivery",
        "--render-version", "1",
    ])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["frames"][0]["frame_number"] == 2


def test_vfx_delivery_rechecks_asset_after_bundle_inspection(
    clip_session, tmp_path, monkeypatch,
):
    import nova_layer.host.vfx_delivery as module

    session, _, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    destination = tmp_path / "changed-during-read.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    original = module.inspect_layer_snapshot

    def change_after_inspection(source):
        result = original(source)
        (destination / "assets" / "renders" / "v0001" / "frame_000002.png").write_bytes(
            b"changed after inspection",
        )
        return result

    monkeypatch.setattr(module, "inspect_layer_snapshot", change_after_inspection)
    with pytest.raises(ValueError, match="asset changed"):
        inspect_vfx_delivery(destination)


def test_vfx_delivery_rejects_manifest_symlink_outside_snapshot(
    clip_session, tmp_path,
):
    session, _, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    destination = tmp_path / "symlink-manifest.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    foreign_manifest = tmp_path / "foreign-manifest.json"
    foreign_manifest.write_bytes(manifest_path.read_bytes())
    manifest_path.unlink()
    manifest_path.symlink_to(foreign_manifest)

    with pytest.raises(ValueError, match="escapes package root"):
        inspect_vfx_delivery(destination)
