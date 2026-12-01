"""Build an animated Roto node from a NOVA roto-shape file (``nova_roto_shapes_v1`` JSON).

Standard library only and Python 3.7 compatible (runs inside Nuke from NUKE_PATH). The JSON comes
from ``nova-roto-shapes`` (``nova_layer/roto_shapes.py``): Nuke pixel coordinates (origin
bottom-left), one entry per key frame and point: [x, y, left_tangent_x, left_tangent_y,
right_tangent_x, right_tangent_y], tangents as offsets from the point. Every key of a shape has the
same number of points, so the shape animates and each point can be edited by the artist.
"""

from __future__ import annotations

import json

FORMAT_ID = "nova_roto_shapes_v1"


class NovaRotoError(Exception):
    pass


def load_shapes(path):
    with open(path, encoding="utf-8") as handle:
        try:
            document = json.load(handle)
        except ValueError as error:
            raise NovaRotoError(f"not a JSON file: {error}") from error
    if document.get("format") != FORMAT_ID:
        raise NovaRotoError(
            f"unsupported roto file format {document.get('format')!r} (expected {FORMAT_ID})"
        )
    shapes = document.get("shapes") or []
    if not shapes:
        raise NovaRotoError("the file holds no shapes")
    for shape in shapes:
        keys = shape.get("keys") or {}
        if not keys:
            raise NovaRotoError(f"shape {shape.get('name')!r} has no keys")
        counts = set(len(points) for points in keys.values())
        if counts != {shape.get("points")}:
            raise NovaRotoError(
                f"shape {shape.get('name')!r}: every key must have {shape.get('points')} points "
                f"(found {sorted(counts)})"
            )
    return document


def frame_range(document):
    frames = [int(frame) for shape in document["shapes"] for frame in shape["keys"]]
    return min(frames), max(frames)


def _vector(curvelib, x, y):
    if curvelib is not None and hasattr(curvelib, "CVec2"):
        return curvelib.CVec2(float(x), float(y))
    return (float(x), float(y))


def build_roto(document, nuke_module=None, rotopaint_module=None, curvelib_module=None,
               node_name="NOVA_Roto"):
    """Create a Roto node with one animated Bezier shape per document shape; return the node."""
    nuke = nuke_module
    if nuke is None:
        import nuke  # noqa: F811 - only available inside Nuke
    rp = rotopaint_module
    if rp is None:
        import nuke.rotopaint as rp  # noqa: F811
    curvelib = curvelib_module
    if curvelib is None:
        curvelib = getattr(nuke, "curvelib", None)
    node = nuke.createNode("Roto", inpanel=False)
    node.setInput(0, None)
    if node.knob("name") is not None:
        node["name"].setValue(node_name)
    curves = node["curves"]
    for spec in document["shapes"]:
        frames = sorted(int(frame) for frame in spec["keys"])
        first = spec["keys"][str(frames[0])]
        shape = rp.Shape(curves)
        for point in first:
            shape.append((float(point[0]), float(point[1])))
        for frame in frames:
            for index, point in enumerate(spec["keys"][str(frame)]):
                control = shape[index]
                control.center.addPositionKey(frame, _vector(curvelib, point[0], point[1]))
                control.leftTangent.addPositionKey(frame, _vector(curvelib, point[2], point[3]))
                control.rightTangent.addPositionKey(frame, _vector(curvelib, point[4], point[5]))
        shape.name = str(spec.get("name") or "nova_outline")
        curves.rootLayer.append(shape)
    curves.changed()
    if hasattr(nuke, "Tab_Knob") and hasattr(nuke, "String_Knob"):
        node.addKnob(nuke.Tab_Knob("nova_tab", "NOVA Layer"))
        for knob, label, value in (
            ("nova_roto_algorithm", "algorithm", document.get("algorithm", "")),
            ("nova_roto_source", "source masks", document.get("source", "")),
            ("nova_roto_settings", "settings", json.dumps(document.get("settings", {}))),
        ):
            field = nuke.String_Knob(knob, label)
            node.addKnob(field)
            field.setValue(str(value))
    return node


def import_shapes_interactive():
    import nuke

    path = nuke.getFilename("NOVA roto shapes", "*.json")
    if not path:
        return None
    try:
        document = load_shapes(path)
        node = build_roto(document)
    except (NovaRotoError, OSError) as error:
        nuke.message("NOVA roto import failed:\n" + str(error))
        return None
    start, end = frame_range(document)
    nuke.root()["first_frame"].setValue(min(nuke.root().firstFrame(), start))
    nuke.root()["last_frame"].setValue(max(nuke.root().lastFrame(), end))
    return node
