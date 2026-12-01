from __future__ import annotations

import json

import numpy as np
import pytest

from nova_layer.host.nuke_plugin import nova_roto
from nova_layer.roto_shapes import (
    FORMAT_ID,
    main,
    mask_outline,
    rasterize,
    reduce_keys,
    to_document,
    track_outline,
)

H, W = 120, 200


def ellipse(cx, cy, rx=30, ry=45):
    y, x = np.mgrid[:H, :W]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_moving_subject_keeps_point_count_and_shape():
    masks = {f: ellipse(60 + 3 * f, 60) for f in range(10)}
    track = track_outline(masks, sigma=0)
    assert set(track.keys) == set(range(10))
    assert all(k.shape == (track.points, 6) for k in track.keys.values())
    assert track.points <= 8  # a smooth ellipse needs few points: the handles do the curve
    for f in (0, 9):
        assert iou(rasterize(track.keys[f], (H, W)), masks[f]) > 0.95


def test_corners_get_points_and_straight_sides_do_not():
    mask = np.zeros((H, W), bool)
    mask[20:100, 40:160] = True  # a rectangle: four corners, four straight sides
    track = track_outline({0: mask}, sigma=0, min_points=4)
    pts = track.keys[0][:, :2]
    assert track.points == 4
    for corner in ((40, 20), (159, 20), (40, 99), (159, 99)):
        assert np.min(np.linalg.norm(pts - corner, axis=1)) < 4
    assert iou(rasterize(track.keys[0], (H, W)), mask) > 0.95


def test_subject_cut_by_the_frame_edge_stays_one_shape():
    mask = np.zeros((H, W), bool)
    mask[10:40, 0:30] = True  # head, touching the left edge
    mask[60:110, 0:50] = True  # body, also touching the left edge, separate inside the frame
    outline = mask_outline(mask, smooth=0)
    assert outline is not None and outline[:, 0].min() < 0  # joined off-screen
    track = track_outline({0: mask}, sigma=0)
    filled = rasterize(track.keys[0], (H, W))
    assert filled[20, 10] and filled[80, 20]  # both pieces inside the one shape
    assert not filled[50, 40]  # the gap between them stays open inside the frame


def test_key_reduction_keeps_ends_and_respects_tolerance():
    keys = {f: np.array([[float(f), 0.0, -1, 0, 1, 0], [f + 10.0, 5.0, 0, -1, 0, 1]])
            for f in range(20)}  # linear motion
    assert sorted(reduce_keys(keys, 0.5)) == [0, 19]
    keys[10] = keys[10] + 5
    kept = reduce_keys(keys, 0.5)
    assert {0, 19} <= set(kept) and len(kept) < 20 and (9 in kept or 10 in kept)
    assert len(reduce_keys(keys, 0)) == 20


def test_document_is_in_nuke_coordinates():
    track = track_outline({5: ellipse(100, 40, ry=25)}, sigma=0)
    doc = to_document(track, width=W, height=H, frame_offset=1000)
    key = doc["shapes"][0]["keys"]["1005"]
    assert doc["format"] == FORMAT_ID and len(key) == track.points
    x, y = np.array([p[0] for p in key]), np.array([p[1] for p in key])
    assert abs(x.mean() - 100) < 3 and abs(y.mean() - (H - 40)) < 3  # y flipped (bottom-left)


def test_cli_writes_a_loadable_file(tmp_path):
    from PIL import Image

    folder = tmp_path / "masks"
    folder.mkdir()
    for f in range(3):
        Image.fromarray(np.where(ellipse(70 + f, 60), 255, 0).astype(np.uint8)).save(
            folder / f"frame_{f:04d}.png")
    plates = tmp_path / "plates"
    plates.mkdir()
    for f in range(3):
        rgb = np.full((H, W, 3), 120, np.uint8)
        rgb[108:119, 120:190] = 0  # a timecode box (bottom right) ...
        rgb[111:116, 124:186:4] = 255  # ... with text
        Image.fromarray(rgb).save(plates / f"frame_{f:04d}.png")
    out = tmp_path / "shapes.json"
    assert main([str(folder), str(out), "--frame-offset", "1001", "--frames", str(plates)]) == 0
    doc = nova_roto.load_shapes(str(out))
    assert nova_roto.frame_range(doc) == (1001, 1003)
    assert len(doc["burnin"]["boxes"]) == 1 and doc["burnin"]["frames_cleaned"] == 3


# ---------------------------------------------------------------- Nuke builder (simulated API)
class Anim:
    def __init__(self):
        self.keys = {}

    def addPositionKey(self, time, value):
        self.keys[time] = tuple(value)


class Point:
    def __init__(self, xy):
        self.start = xy
        self.center, self.leftTangent, self.rightTangent = Anim(), Anim(), Anim()


class Shape:
    def __init__(self, curves):
        self.points, self.name = [], None

    def append(self, xy):
        self.points.append(Point(xy))

    def __getitem__(self, i):
        return self.points[i]


class Layer(list):
    pass


class Curves:
    def __init__(self):
        self.rootLayer, self.changed_calls = Layer(), 0

    def changed(self):
        self.changed_calls += 1


class Knob:
    def __init__(self, name="", label=""):
        self.name, self.value = name, None

    def setValue(self, v):
        self.value = v


class Node:
    def __init__(self):
        self.knobs = {"curves": Curves(), "name": Knob("name")}
        self.inputs = {}

    def __getitem__(self, k):
        return self.knobs[k]

    def knob(self, k):
        return self.knobs.get(k)

    def setInput(self, i, n):
        self.inputs[i] = n

    def addKnob(self, k):
        self.knobs[k.name] = k


class Nuke:
    Tab_Knob = Knob
    String_Knob = Knob

    def __init__(self):
        self.created = []

    def createNode(self, cls, inpanel=True):
        assert cls == "Roto" and inpanel is False
        node = Node()
        self.created.append(node)
        return node


class RP:
    Shape = Shape


def test_build_roto_creates_one_animated_shape():
    doc = {"format": FORMAT_ID, "algorithm": "a", "source": "s", "settings": {},
           "shapes": [{"name": "hero", "points": 3, "keys": {
               "10": [[0, 0, -1, 0, 1, 0], [10, 0, 0, -1, 0, 1], [5, 8, 1, 0, -1, 0]],
               "11": [[1, 0, -1, 0, 1, 0], [11, 0, 0, -1, 0, 1], [6, 8, 1, 0, -1, 0]]}}]}
    nuke = Nuke()
    node = nova_roto.build_roto(doc, nuke_module=nuke, rotopaint_module=RP, curvelib_module=None)
    shape = node["curves"].rootLayer[0]
    assert shape.name == "hero" and len(shape.points) == 3
    assert shape[1].center.keys == {10: (10.0, 0.0), 11: (11.0, 0.0)}
    assert shape[2].rightTangent.keys[11] == (-1.0, 0.0)
    assert node["curves"].changed_calls == 1 and node["name"].value == "NOVA_Roto"
    assert node.knobs["nova_roto_algorithm"].value == "a"


def test_load_rejects_unequal_point_counts(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": FORMAT_ID, "shapes": [
        {"name": "x", "points": 2, "keys": {"1": [[0] * 6, [0] * 6], "2": [[0] * 6]}}]}))
    with pytest.raises(nova_roto.NovaRotoError, match="every key"):
        nova_roto.load_shapes(str(bad))
