"""Build Nuke node graphs from NOVA Layer Smart Layer exports.

Standard library only and Python 3.7 compatible, so the same file runs inside
Nuke (via ``menu.py`` on NUKE_PATH) and in the NOVA command line
(``nova-nuke-script``). One node specification feeds two renderers:
``render_nk`` writes ``.nk`` text and ``create_nodes`` uses the Nuke API.

Conventions read from the export ``manifest.json``:

- Every NOVA export stores **straight** alpha. The Read keeps
  ``premultiplied`` off and a Premult node follows it.
- PNG, current-look EXR and QuickTime exports hold the **source RGB** values
  (8-bit, display/source encoded). They use the same colorspace as the plate.
- Scene-linear EXR exports carry their own source colorspace tag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile

FORMAT_SPECS = {
    "png_sequence": {"extension": ".png", "kind": "sequence", "encoding": "source"},
    "openexr_sequence": {"extension": ".exr", "kind": "sequence", "encoding": "source"},
    "scene_openexr_sequence": {"extension": ".exr", "kind": "sequence", "encoding": "scene"},
    "rgba_mov": {"extension": ".mov", "kind": "movie", "encoding": "source"},
}
DEFAULT_SOURCE_COLORSPACE = "sRGB"
MOVIE_EXTENSIONS = (".mov", ".mp4", ".mxf", ".avi", ".m4v")
NODE_PREFIX = "NOVA"
_SAFE_TCL = re.compile(r"^[A-Za-z0-9_./:+,=@%-]+$")
_NAME_CHARS = re.compile(r"[^A-Za-z0-9_]+")


class NovaNukeError(Exception):
    """Raised when an export cannot be turned into a trustworthy Nuke graph."""


# --------------------------------------------------------------------------- export


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sequence_pattern(names, extension, frame_start, frame_end):
    pattern = re.compile(r"^(.*?)(\d+)" + re.escape(extension) + r"$", re.IGNORECASE)
    prefixes, widths, numbers = set(), set(), []
    for name in names:
        match = pattern.match(name)
        if match is None:
            raise NovaNukeError("Export file is not a numbered frame: " + name)
        prefixes.add(match.group(1))
        widths.add(len(match.group(2)))
        numbers.append(int(match.group(2)))
    if len(prefixes) != 1:
        raise NovaNukeError("Export frames do not share one filename prefix.")
    expected = list(range(frame_start, frame_end + 1))
    if sorted(numbers) != expected:
        missing = sorted(set(expected) - set(numbers))
        detail = (" missing " + ", ".join(str(n) for n in missing[:10])) if missing else ""
        raise NovaNukeError(
            f"Export frames do not cover render range {frame_start}-{frame_end} exactly{detail}."
        )
    width = widths.pop() if len(widths) == 1 else None
    if width is None:
        token = "%d"
    else:
        token = f"%0{width}d"
    return prefixes.pop() + token + extension


def load_export(manifest_path, verify=False):
    """Read and validate a NOVA export manifest. ``verify`` re-hashes every file."""
    path = os.path.abspath(os.path.expanduser(str(manifest_path)))
    if os.path.isdir(path):
        path = os.path.join(path, "manifest.json")
    if not os.path.isfile(path):
        raise NovaNukeError("Export manifest not found: " + path)
    with open(path, "rb") as stream:
        raw = stream.read()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except ValueError as error:
        raise NovaNukeError(f"Export manifest is not valid JSON: {error}") from error
    if not isinstance(manifest, dict):
        raise NovaNukeError("Export manifest must be a JSON object.")
    format_id = manifest.get("format_id")
    if format_id not in FORMAT_SPECS:
        raise NovaNukeError(f"Unsupported NOVA export format: {format_id!r}")
    spec = FORMAT_SPECS[format_id]
    render = manifest.get("render") or {}
    try:
        frame_start = int(render["frame_start"])
        frame_end = int(render["frame_end"])
        render_version = int(render["version"])
    except (KeyError, TypeError, ValueError):
        raise NovaNukeError("Export manifest has no valid render frame range.") from None
    if frame_end < frame_start:
        raise NovaNukeError("Export render range is empty.")
    root = os.path.dirname(path)
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise NovaNukeError("Export manifest lists no files.")
    names = []
    for entry in files:
        name = entry.get("name") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str) or not name or name in (".", "..")
            or "/" in name or "\\" in name
        ):
            raise NovaNukeError("Export manifest contains an unsafe file name.")
        if not name.lower().endswith(spec["extension"]):
            raise NovaNukeError(f"Unexpected file for {format_id}: {name}")
        file_path = os.path.join(root, name)
        if not os.path.isfile(file_path):
            raise NovaNukeError("Export file is missing: " + name)
        if verify:
            expected = entry.get("sha256")
            if not isinstance(expected, str) or _sha256(file_path) != expected:
                raise NovaNukeError("Export file changed since export: " + name)
        names.append(name)
    if spec["kind"] == "movie":
        if len(names) != 1:
            raise NovaNukeError("A QuickTime export must contain exactly one movie.")
        file_pattern = names[0]
    else:
        file_pattern = _sequence_pattern(names, spec["extension"], frame_start, frame_end)

    policy = manifest.get("color_policy") if isinstance(manifest.get("color_policy"), dict) else {}
    premultiplied = bool(manifest.get("premultiplied", policy.get("premultiplied", False)))
    scene_colorspace = None
    if spec["encoding"] == "scene":
        tag = manifest.get("export_color_space") or policy.get("export_color_space")
        if isinstance(tag, str) and tag.strip() and tag.strip() != "unspecified":
            scene_colorspace = tag.strip()
    shot = manifest.get("shot") or {}
    layer = manifest.get("smart_layer") or {}
    project = manifest.get("project") or {}
    extraction = policy.get("alpha_extraction") or render.get("alpha_extraction") or {}
    return {
        "manifest_path": path,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "directory": root,
        "format_id": format_id,
        "format_label": manifest.get("format") or format_id,
        "kind": spec["kind"],
        "encoding": spec["encoding"],
        "file_pattern": file_pattern,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "render_version": render_version,
        "source_layer_version": render.get("source_layer_version"),
        "premultiplied": premultiplied,
        "scene_colorspace": scene_colorspace,
        "frame_rate": shot.get("frame_rate"),
        "width": shot.get("width"),
        "height": shot.get("height"),
        "project_name": project.get("name") or "",
        "project_id": str(project.get("id") or ""),
        "shot_name": shot.get("name") or "",
        "shot_id": str(shot.get("id") or ""),
        "layer_name": layer.get("name") or "Smart Layer",
        "layer_id": str(layer.get("id") or ""),
        "alpha_algorithm": str(extraction.get("algorithm") or extraction.get("backend_id") or ""),
        "alpha_model_fingerprint": str(extraction.get("model_fingerprint") or ""),
        "verified": bool(verify),
    }


# --------------------------------------------------------------------------- spec


def _node_name(text):
    cleaned = _NAME_CHARS.sub("_", text).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = "N_" + cleaned
    return cleaned


def _nuke_path(path):
    return os.path.abspath(path).replace("\\", "/")


def build_node_specs(
    info,
    plate=None,
    source_colorspace=DEFAULT_SOURCE_COLORSPACE,
    plate_start_frame=None,
    x=0,
    y=0,
):
    """Return ordered node specs: {"class", "name", "knobs", "inputs", "user_knobs"}."""
    base = "{}_{}_v{:04d}".format(
        NODE_PREFIX, _node_name(info["layer_name"]), info["render_version"]
    )
    start, end = info["frame_start"], info["frame_end"]
    if info["encoding"] == "scene":
        nova_colorspace = info["scene_colorspace"]
        color_note = "scene-linear ({})".format(nova_colorspace or "file default")
    else:
        nova_colorspace = source_colorspace
        color_note = "source RGB as {}".format(source_colorspace or "Nuke default")
    read_knobs = [
        ("file", _nuke_path(os.path.join(info["directory"], info["file_pattern"]))),
        ("first", str(start)),
        ("last", str(end)),
        ("origfirst", str(start)),
        ("origlast", str(end)),
        ("origset", "true"),
        ("on_error", "error"),
        ("premultiplied", "true" if info["premultiplied"] else "false"),
    ]
    if info["kind"] == "movie":
        read_knobs.extend([("frame_mode", "start at"), ("frame", str(start))])
    if nova_colorspace:
        read_knobs.append(("colorspace", nova_colorspace))
    read_knobs.append(
        ("label", "{} v{:04d}\n{}-{} · {}".format(
            info["layer_name"], info["render_version"], start, end, color_note))
    )
    user_knobs = [
        ("nova_manifest", "Manifest", _nuke_path(info["manifest_path"])),
        ("nova_manifest_sha256", "Manifest SHA-256", info["manifest_sha256"]),
        ("nova_format", "Format", info["format_id"]),
        ("nova_project", "Project", "{} ({})".format(info["project_name"], info["project_id"])),
        ("nova_shot", "Shot", "{} ({})".format(info["shot_name"], info["shot_id"])),
        ("nova_layer", "Smart Layer", "{} ({})".format(info["layer_name"], info["layer_id"])),
        ("nova_render_version", "Render version", str(info["render_version"])),
        ("nova_alpha", "Alpha", "straight in file; premultiplied downstream"),
        ("nova_alpha_algorithm", "Alpha algorithm", info["alpha_algorithm"]),
        ("nova_alpha_model", "Alpha model", info["alpha_model_fingerprint"]),
    ]
    specs = []
    backdrop_height = 300 if plate is None else 420
    specs.append({
        "class": "BackdropNode", "name": base + "_Backdrop", "inputs": [], "user_knobs": [],
        "knobs": [
            ("label", "NOVA Layer\n{} · {}".format(info["shot_name"], info["layer_name"])),
            ("note_font_size", "16"),
            ("tile_color", "0x34506bff"),
            ("xpos", str(x - 40)), ("ypos", str(y - 60)),
            ("bdwidth", "360" if plate is None else "440"),
            ("bdheight", str(backdrop_height)),
        ],
    })
    specs.append({
        "class": "Read", "name": base, "inputs": [],
        "knobs": read_knobs + [("xpos", str(x)), ("ypos", str(y))],
        "user_knobs": user_knobs,
    })
    if not info["premultiplied"]:
        specs.append({
            "class": "Premult", "name": base + "_Premult", "inputs": [base], "user_knobs": [],
            "knobs": [("xpos", str(x)), ("ypos", str(y + 110))],
        })
    foreground = specs[-1]["name"]
    if plate is not None:
        plate_name = base + "_Plate"
        plate_knobs = [
            ("file", _nuke_path(plate)),
            ("on_error", "error"),
        ]
        if plate.lower().endswith(MOVIE_EXTENSIONS):
            first = 0 if plate_start_frame is None else int(plate_start_frame)
            plate_knobs.extend([("frame_mode", "start at"), ("frame", str(first))])
        elif plate_start_frame is not None:
            plate_knobs.extend([("frame_mode", "offset"), ("frame", str(int(plate_start_frame)))])
        if source_colorspace:
            plate_knobs.append(("colorspace", source_colorspace))
        plate_knobs.append(("label", "source plate"))
        specs.append({
            "class": "Read", "name": plate_name, "inputs": [], "user_knobs": [],
            "knobs": plate_knobs + [("xpos", str(x + 220)), ("ypos", str(y))],
        })
        specs.append({
            "class": "Merge2", "name": base + "_Over",
            "inputs": [plate_name, foreground],  # input 0 = B (plate), 1 = A (NOVA)
            "user_knobs": [],
            "knobs": [("operation", "over"), ("xpos", str(x + 220)), ("ypos", str(y + 220))],
        })
    return specs


# --------------------------------------------------------------------------- .nk


def tcl_quote(value):
    """Quote a knob value for a .nk file."""
    text = str(value)
    if text and _SAFE_TCL.match(text):
        return text
    escaped = (
        text.replace("\\", "\\\\").replace('"', '\\"').replace("[", "\\[")
        .replace("]", "\\]").replace("$", "\\$").replace("{", "\\{").replace("}", "\\}")
        .replace("\n", "\\n")
    )
    return '"' + escaped + '"'


def render_nk(specs, info=None, standalone=False):
    """Serialize specs as .nk text. Uses explicit stack variables for every input."""
    lines = []
    if standalone:
        if info is None:
            raise NovaNukeError("A standalone script needs export info.")
        lines.extend(["#! nuke", "version 13.0 v1", "Root {", " inputs 0"])
        lines.append(" frame " + str(info["frame_start"]))
        lines.append(" first_frame " + str(info["frame_start"]))
        lines.append(" last_frame " + str(info["frame_end"]))
        if info.get("frame_rate"):
            lines.append(" fps " + str(info["frame_rate"]))
        if info.get("width") and info.get("height"):
            w, h = int(info["width"]), int(info["height"])
            lines.append(f' format "{w} {h} 0 0 {w} {h} 1 NOVA_{w}x{h}"')
        lines.append("}")
    variables = {}
    for index, spec in enumerate(specs):
        inputs = spec["inputs"]
        # Push inputs so the top of the stack is input 0.
        for source in reversed(inputs):
            lines.append("push $" + variables[source])
        lines.append(spec["class"] + " {")
        if not inputs:
            lines.append(" inputs 0")
        elif len(inputs) > 1:
            lines.append(f" inputs {len(inputs)}")
        for knob, value in spec["knobs"]:
            lines.append(f" {knob} {tcl_quote(value)}")
        lines.append(" name " + spec["name"])
        if spec["user_knobs"]:
            lines.append(" addUserKnob {20 nova_tab l \"NOVA Layer\"}")
            for knob, label, value in spec["user_knobs"]:
                lines.append(f" addUserKnob {{1 {knob} l {tcl_quote(label)}}}")
                lines.append(f" {knob} {tcl_quote(value)}")
        lines.append("}")
        variable = f"N_nova_{index}"
        lines.append(f"set {variable} [stack 0]")
        variables[spec["name"]] = variable
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Nuke API


def create_nodes(specs, nuke_module=None):
    """Create nodes through the Nuke API and wire inputs explicitly by name."""
    nuke = nuke_module
    if nuke is None:
        import nuke  # noqa: F811 - only available inside Nuke
    created = {}
    for spec in specs:
        node = nuke.createNode(spec["class"], inpanel=False)
        node.setInput(0, None)
        for knob, value in spec["knobs"]:
            node[knob].fromScript(str(value))
        node["name"].setValue(spec["name"]) if node.knob("name") else None
        if spec["user_knobs"]:
            node.addKnob(nuke.Tab_Knob("nova_tab", "NOVA Layer"))
            for knob, label, value in spec["user_knobs"]:
                field = nuke.String_Knob(knob, label)
                node.addKnob(field)
                field.setValue(str(value))
                field.setFlag(nuke.READ_ONLY) if hasattr(nuke, "READ_ONLY") else None
        created[spec["name"]] = node
    for spec in specs:
        for index, source in enumerate(spec["inputs"]):
            created[spec["name"]].setInput(index, created[source])
    return created


def import_export(manifest_path, plate=None, source_colorspace=DEFAULT_SOURCE_COLORSPACE,
                  plate_start_frame=None, verify=True, nuke_module=None):
    info = load_export(manifest_path, verify=verify)
    specs = build_node_specs(info, plate=plate, source_colorspace=source_colorspace,
                             plate_start_frame=plate_start_frame)
    return info, create_nodes(specs, nuke_module=nuke_module)


def import_export_interactive(with_plate=False):
    import nuke

    manifest = nuke.getFilename("NOVA Layer export manifest", "manifest.json")
    if not manifest:
        return None
    plate = None
    if with_plate:
        plate = nuke.getFilename("Source plate (movie or sequence)")
        if not plate:
            return None
    colorspace = nuke.getInput(
        "Source RGB colorspace (must match the plate)", DEFAULT_SOURCE_COLORSPACE
    )
    if colorspace is None:
        return None
    try:
        info, nodes = import_export(manifest, plate=plate, source_colorspace=colorspace or None)
    except NovaNukeError as error:
        nuke.message("NOVA Layer import failed:\n" + str(error))
        return None
    nuke.root()["first_frame"].setValue(min(nuke.root().firstFrame(), info["frame_start"]))
    nuke.root()["last_frame"].setValue(max(nuke.root().lastFrame(), info["frame_end"]))
    return nodes


def verify_selected_interactive():
    import nuke

    try:
        node = nuke.selectedNode()
    except ValueError:
        nuke.message("Select a NOVA Read node first.")
        return
    knob = node.knob("nova_manifest")
    if knob is None:
        nuke.message("The selected node was not created by NOVA Layer.")
        return
    try:
        info = load_export(knob.value(), verify=True)
    except NovaNukeError as error:
        nuke.message("NOVA verification FAILED:\n" + str(error))
        return
    stored = node.knob("nova_manifest_sha256")
    if stored is not None and stored.value() != info["manifest_sha256"]:
        nuke.message("NOVA verification FAILED:\nThe export manifest changed after import.")
        return
    nuke.message(
        "NOVA verification passed: {} frames ({}-{}) match their export checksums.".format(
            info["frame_end"] - info["frame_start"] + 1, info["frame_start"], info["frame_end"]
        )
    )


# --------------------------------------------------------------------------- CLI


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="nova-nuke-script",
        description="Write a Nuke script (.nk) that reads a NOVA Layer Smart Layer export.",
    )
    parser.add_argument("manifest", help="Export manifest.json or its directory")
    parser.add_argument("-o", "--output", help="Output .nk (default: <export>/nova_import.nk)")
    parser.add_argument("--plate", help="Source plate to composite under the Smart Layer")
    parser.add_argument("--plate-start-frame", type=int,
                        help="Movie: Nuke frame of the plate's first frame (default 0). "
                             "Sequence: frame offset")
    parser.add_argument("--source-colorspace", default=DEFAULT_SOURCE_COLORSPACE,
                        help="Colorspace of source RGB, used for the plate and 8-bit exports "
                             "(default: sRGB; use your OCIO name, or '' for Nuke default)")
    parser.add_argument("--snippet", action="store_true",
                        help="Write pasteable nodes only, without a Root node")
    parser.add_argument("--no-verify", action="store_true",
                        help="Skip SHA-256 verification of exported files")
    args = parser.parse_args(argv)
    try:
        info = load_export(args.manifest, verify=not args.no_verify)
        specs = build_node_specs(
            info, plate=args.plate, source_colorspace=args.source_colorspace or None,
            plate_start_frame=args.plate_start_frame,
        )
        text = render_nk(specs, info, standalone=not args.snippet)
    except NovaNukeError as error:
        print(f"nova-nuke-script: ERROR - {error}", file=sys.stderr)
        return 2
    output = args.output or os.path.join(info["directory"], "nova_import.nk")
    directory = os.path.dirname(os.path.abspath(output))
    handle, temporary = tempfile.mkstemp(prefix=".nova_nk_", dir=directory)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.replace(temporary, output)
    print("Nuke script: {} ({} frames {}-{}{})".format(
        output, info["frame_end"] - info["frame_start"] + 1, info["frame_start"],
        info["frame_end"], ", verified" if info["verified"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
