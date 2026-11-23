from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from nova_layer.host.nuke_plugin import nova_nuke
from nova_layer.host.nuke_plugin.nova_nuke import (
    NovaNukeError,
    build_node_specs,
    load_export,
    render_nk,
    tcl_quote,
)


def _export(
    root: Path,
    *,
    format_id: str = "png_sequence",
    frames: range = range(10, 13),
    names: list[str] | None = None,
    extra: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    extension = {"png_sequence": ".png", "rgba_mov": ".mov"}.get(format_id, ".exr")
    if names is None:
        names = (
            ["Layer.mov"] if format_id == "rgba_mov"
            else [f"frame_{n:06d}{extension}" for n in frames]
        )
    files = []
    for name in names:
        data = f"pixels {name}".encode()
        (root / name).write_bytes(data)
        files.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {
        "format": "NOVA test",
        "format_id": format_id,
        "project": {"id": "p-1", "name": "Demo"},
        "shot": {"id": "s-1", "name": "sh010", "frame_rate": 24.0, "width": 640, "height": 360},
        "smart_layer": {"id": "l-1", "name": "Smart Layer 1"},
        "render": {"version": 3, "source_layer_version": 2,
                   "frame_start": frames.start, "frame_end": frames.stop - 1},
        "files": files,
        "premultiplied": False,
        "color_policy": {"alpha_extraction": {"algorithm": "neural_onnx_matting_v1",
                                              "model_fingerprint": "abc123"}},
    }
    manifest.update(extra or {})
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root / "manifest.json"


def _knobs(spec: dict) -> dict[str, str]:
    return dict(spec["knobs"])


def test_png_export_builds_read_premult_with_padded_pattern(tmp_path: Path) -> None:
    info = load_export(_export(tmp_path / "exp"), verify=True)
    assert info["file_pattern"] == "frame_%06d.png"
    assert info["verified"] is True
    specs = build_node_specs(info)
    classes = [spec["class"] for spec in specs]
    assert classes == ["BackdropNode", "Read", "Premult"]
    read = _knobs(specs[1])
    assert read["file"].endswith("/exp/frame_%06d.png")
    assert (read["first"], read["last"]) == ("10", "12")
    assert read["premultiplied"] == "false"
    assert read["colorspace"] == "sRGB"
    assert read["on_error"] == "error"
    assert specs[2]["inputs"] == [specs[1]["name"]]
    assert specs[1]["name"] == "NOVA_Smart_Layer_1_v0003"
    user = {key: value for key, _, value in specs[1]["user_knobs"]}
    assert user["nova_alpha_algorithm"] == "neural_onnx_matting_v1"
    assert user["nova_manifest_sha256"] == info["manifest_sha256"]


def test_plate_merge_puts_plate_on_b_and_matches_colorspace(tmp_path: Path) -> None:
    info = load_export(_export(tmp_path / "exp"))
    specs = build_node_specs(info, plate="/plates/sh010.mov", source_colorspace="rec709")
    by_name = {spec["name"]: spec for spec in specs}
    merge = specs[-1]
    assert merge["class"] == "Merge2" and _knobs(merge)["operation"] == "over"
    plate, foreground = merge["inputs"]
    assert by_name[plate]["class"] == "Read" and by_name[foreground]["class"] == "Premult"
    assert _knobs(by_name[plate])["colorspace"] == "rec709"
    assert _knobs(by_name[plate])["frame_mode"] == "start at"
    assert _knobs(by_name[plate])["frame"] == "0"
    assert _knobs(specs[1])["colorspace"] == "rec709"


def test_scene_exr_uses_tagged_colorspace_and_mov_starts_at_render_frame(
    tmp_path: Path,
) -> None:
    scene = load_export(_export(
        tmp_path / "scene", format_id="scene_openexr_sequence",
        extra={"export_color_space": "ACES - ACEScg"},
    ))
    read = _knobs(build_node_specs(scene, source_colorspace="sRGB")[1])
    assert read["colorspace"] == "ACES - ACEScg"
    untagged = load_export(_export(
        tmp_path / "untagged", format_id="scene_openexr_sequence",
        extra={"export_color_space": "unspecified"},
    ))
    assert "colorspace" not in _knobs(build_node_specs(untagged)[1])
    movie = load_export(_export(tmp_path / "mov", format_id="rgba_mov", frames=range(5, 9)))
    read = _knobs(build_node_specs(movie)[1])
    assert read["file"].endswith("/mov/Layer.mov")
    assert (read["frame_mode"], read["frame"]) == ("start at", "5")


def test_premultiplied_export_skips_premult(tmp_path: Path) -> None:
    info = load_export(_export(tmp_path / "exp", extra={"premultiplied": True}))
    specs = build_node_specs(info)
    assert [spec["class"] for spec in specs] == ["BackdropNode", "Read"]
    assert _knobs(specs[1])["premultiplied"] == "true"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"names": ["frame_000010.png", "frame_000012.png"]}, "missing 11"),
        ({"names": ["a_000010.png", "b_000011.png", "a_000012.png"]}, "prefix"),
        ({"names": ["../escape.png"]}, "unsafe"),
        ({"format_id": "tiff_sequence"}, "Unsupported"),
    ],
)
def test_invalid_exports_fail_closed(tmp_path: Path, kwargs: dict, message: str) -> None:
    names = kwargs.get("names")
    manifest = tmp_path / "exp" / "manifest.json"
    if names and any("/" in name for name in names):
        _export(tmp_path / "exp")
        payload = json.loads(manifest.read_text())
        payload["files"][0]["name"] = names[0]
        manifest.write_text(json.dumps(payload))
    else:
        _export(tmp_path / "exp", **kwargs)
    with pytest.raises(NovaNukeError, match=message):
        load_export(manifest)


def test_verify_detects_changed_and_missing_files(tmp_path: Path) -> None:
    manifest = _export(tmp_path / "exp")
    (tmp_path / "exp" / "frame_000011.png").write_bytes(b"edited")
    load_export(manifest)  # structure is still valid without hashing
    with pytest.raises(NovaNukeError, match="changed since export: frame_000011"):
        load_export(manifest, verify=True)
    (tmp_path / "exp" / "frame_000011.png").unlink()
    with pytest.raises(NovaNukeError, match="missing: frame_000011"):
        load_export(manifest)


def test_tcl_quote_escapes_substitution_characters() -> None:
    assert tcl_quote("frame_%06d.png") == "frame_%06d.png"
    assert tcl_quote("a b") == '"a b"'
    assert tcl_quote('x$[y]{z}"\\') == '"x\\$\\[y\\]\\{z\\}\\"\\\\"'
    assert tcl_quote("line1\nline2") == '"line1\\nline2"'
    assert tcl_quote("") == '""'


def test_render_nk_produces_balanced_script_with_explicit_inputs(tmp_path: Path) -> None:
    info = load_export(_export(tmp_path / "my exp"))
    specs = build_node_specs(info, plate="/plates/sh 010.mov")
    text = render_nk(specs, info, standalone=True)
    assert text.startswith("#! nuke\nversion 13.0 v1\nRoot {")
    assert ' format "640 360 0 0 640 360 1 NOVA_640x360"' in text
    assert " first_frame 10\n last_frame 12\n" in text and " fps 24.0\n" in text
    unescaped = re.sub(r'\\.', "", text)
    unescaped = re.sub(r'"[^"]*"', "", unescaped)
    assert unescaped.count("{") == unescaped.count("}")
    merge = text[text.index("Merge2 {") - 60:text.index("Merge2 {")]
    # Plate (B) must be pushed last so it is the top of the stack = input 0.
    assert merge.strip().splitlines()[-2:] == ["push $N_nova_2", "push $N_nova_3"]
    assert "addUserKnob {1 nova_manifest l Manifest}" in text
    snippet = render_nk(specs)
    assert "Root {" not in snippet


class _Knob:
    def __init__(self, name: str = "", label: str = "") -> None:
        self.name, self.label, self.script, self.flags = name, label, None, []

    def fromScript(self, value: str) -> None:  # noqa: N802 - Nuke API name
        self.script = value

    def setValue(self, value: str) -> None:  # noqa: N802
        self.script = value

    def value(self) -> str | None:
        return self.script

    def setFlag(self, flag: int) -> None:  # noqa: N802
        self.flags.append(flag)


class _Node:
    def __init__(self, node_class: str) -> None:
        self.node_class, self.knobs, self.inputs = node_class, {}, {}

    def __getitem__(self, name: str) -> _Knob:
        return self.knobs.setdefault(name, _Knob(name))

    def knob(self, name: str) -> _Knob:
        return self[name]

    def setInput(self, index: int, node: _Node | None) -> None:  # noqa: N802
        self.inputs[index] = node

    def addKnob(self, knob: _Knob) -> None:  # noqa: N802
        self.knobs[knob.name] = knob


class _FakeNuke:
    READ_ONLY = 0x10
    Tab_Knob = _Knob
    String_Knob = _Knob

    def __init__(self) -> None:
        self.created: list[_Node] = []

    def createNode(self, node_class: str, inpanel: bool = True) -> _Node:  # noqa: N802
        assert inpanel is False
        node = _Node(node_class)
        self.created.append(node)
        return node


def test_create_nodes_wires_inputs_by_name_through_nuke_api(tmp_path: Path) -> None:
    fake = _FakeNuke()
    info, nodes = nova_nuke.import_export(
        _export(tmp_path / "exp"), plate="/plates/sh010.mov", nuke_module=fake,
    )
    assert info["verified"] is True
    merge = nodes["NOVA_Smart_Layer_1_v0003_Over"]
    assert merge.inputs[0] is nodes["NOVA_Smart_Layer_1_v0003_Plate"]
    assert merge.inputs[1] is nodes["NOVA_Smart_Layer_1_v0003_Premult"]
    read = nodes["NOVA_Smart_Layer_1_v0003"]
    assert read["file"].value().endswith("frame_%06d.png")
    assert read["nova_manifest_sha256"].value() == info["manifest_sha256"]
    assert fake.READ_ONLY in read["nova_layer"].flags
    assert len(fake.created) == 5


def test_cli_writes_standalone_script_and_reports_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _export(tmp_path / "exp")
    assert nova_nuke.main([str(manifest.parent), "--plate", "/p/plate.%04d.exr",
                           "--plate-start-frame", "1000"]) == 0
    script = (tmp_path / "exp" / "nova_import.nk").read_text()
    assert "Root {" in script and "frame_mode offset" in script
    assert "verified" in capsys.readouterr().out
    custom = tmp_path / "out.nk"
    assert nova_nuke.main([str(manifest), "-o", str(custom), "--snippet",
                           "--source-colorspace", ""]) == 0
    assert "Root {" not in custom.read_text() and "colorspace" not in custom.read_text()
    assert nova_nuke.main([str(tmp_path / "missing")]) == 2
    assert "not found" in capsys.readouterr().err
