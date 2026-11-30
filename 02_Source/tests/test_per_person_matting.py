"""Per-person matting (recipe matting_subjects="per_person"): split, track, matte, merge."""

from threading import Event

import numpy as np
import pytest

from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
from nova_layer.app.per_person_matting import (
    PerPersonUnavailable,
    build_person_parts,
    merge_part_rgba,
    split_group,
)
from nova_layer.app.video_extraction_service import FrameExtractionOutput, VideoExtractionError
from nova_layer.domain.models import AlphaExtractionRecipe

H, W = 120, 200


def box(x0, y0, x1, y1):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def test_split_group_keeps_people_inside_and_adds_leftovers():
    left, right, outsider = box(10, 10, 70, 110), box(80, 10, 140, 110), box(150, 10, 195, 60)
    bag = box(140, 70, 190, 115)  # part of the selection, not a detected person
    group = left | right | bag
    parts, info = split_group(group, [left, right, outsider], min_area=500)
    assert info["people"] == 2 and info["leftover_parts"] == 1
    assert info["group_coverage"] == pytest.approx(1.0, abs=0.02)
    union = np.zeros((H, W), bool)
    for part in parts:
        assert not (part & union).any()  # disjoint
        assert not (part & ~group).any()  # inside the selection
        union |= part
    assert not (union & outsider & ~group).any()


def test_smaller_instance_stays_on_top():
    adult, child = box(10, 10, 110, 110), box(40, 60, 80, 110)
    parts, _ = split_group(adult, [adult, child], min_area=100)
    sizes = sorted(int(p.sum()) for p in parts)
    assert sizes[0] == int(child.sum())


def test_merge_takes_max_alpha_and_its_colour():
    a = np.zeros((2, 2, 4), np.uint8)
    b = np.zeros((2, 2, 4), np.uint8)
    a[0, 0] = (255, 0, 0, 200)
    b[0, 0] = (0, 255, 0, 100)
    b[1, 1] = (0, 0, 255, 50)
    merged = merge_part_rgba([a, b])
    assert tuple(merged[0, 0]) == (255, 0, 0, 200)
    assert tuple(merged[1, 1]) == (0, 0, 255, 50)


class Detector:
    provenance = {"adapter": "fake"}

    def __init__(self, instances):
        self.instances = instances

    def detect_people(self, rgb):
        return self.instances


class Result:
    def __init__(self, number, mask):
        self.frame_number, self.mask = number, mask


class Tracker:
    """Moves every part 5 px right per frame and reports it as uint8."""

    def propagate(self, *, master_frame, target_frames, reference_mask, reference_mask_data,
                  frames):
        seed = reference_mask_data > 127
        return [Result(n, np.where(np.roll(seed, 5 * (n - master_frame), axis=1), 255, 0)
                       .astype(np.uint8)) for n in target_frames]


def test_build_parts_tracks_and_clips_to_the_selection():
    left, right = box(10, 10, 60, 110), box(100, 10, 150, 110)
    group = {n: left | right for n in (1, 2, 3)}
    group[2] = group[2] | box(0, 0, 1, 1)  # frame 2 is the largest -> master
    parts = build_person_parts(
        [1, 2, 3], read_frame=lambda n: np.zeros((H, W, 3), np.uint8),
        read_group_mask=lambda n: group[n], detector=Detector([left, right]), tracker=Tracker(),
    )
    assert parts.diagnostics["master_frame"] == 2 and parts.diagnostics["parts"] == 2
    for n in (1, 2, 3):
        masks = parts.parts_for(n)
        assert len(masks) == 2
        for mask in masks:  # within 8 px of the selection
            assert not ((mask > 127) & ~np.roll(group[n], 0, axis=1)).sum() > 8 * 2 * H


def test_no_person_found_keeps_the_selection_as_one_part():
    parts = build_person_parts(
        [1], read_frame=lambda n: np.zeros((H, W, 3), np.uint8),
        read_group_mask=lambda n: box(10, 10, 60, 110), detector=Detector([]),
        tracker=Tracker(),
    )
    assert parts.diagnostics["people"] == 0 and parts.diagnostics["parts"] == 1


def test_empty_selection_is_unavailable():
    with pytest.raises(PerPersonUnavailable):
        build_person_parts(
            [1], read_frame=lambda n: np.zeros((H, W, 3), np.uint8),
            read_group_mask=lambda n: np.zeros((H, W), bool), detector=Detector([]),
            tracker=Tracker(),
        )


class Service:
    """Alpha = the given mask; records which masks it saw."""

    def __init__(self):
        self.calls = []

    def extract_frame(self, item, *, should_cancel, provider_options):
        self.calls.append((item.frame_number, int((item.mask > 127).sum())))
        rgba = np.zeros((*item.rgb.shape[:2], 4), np.uint8)
        rgba[..., 3] = item.mask
        return FrameExtractionOutput(item.frame_number, rgba, {
            "algorithm": "test", "provider_id": "test", "provider_version": "1",
        })


def clip(subjects, factory):
    staged = []
    left, right = box(10, 10, 60, 110), box(100, 10, 150, 110)
    result = extract_alpha_clip(
        AlphaClipRequest(1, 2, ((1, "m1"), (2, "m2")), AlphaExtractionRecipe(
            mode="color_affinity", matting_subjects=subjects,
        )),
        service := Service(),
        read_frame=lambda n: np.zeros((H, W, 3), np.uint8),
        read_mask=lambda ref: np.where(left | right, 255, 0).astype(np.uint8),
        stage_frame=lambda output: staged.append(output) or f"f{output.frame_number}",
        should_cancel=Event().is_set, report_progress=lambda *_: None,
        person_parts_factory=factory,
    )
    return result, service, staged, (left, right)


def test_clip_mattes_each_person_and_merges():
    def factory(numbers, *, read_frame, read_group_mask, check_cancelled):
        return build_person_parts(
            numbers, read_frame=read_frame, read_group_mask=read_group_mask,
            detector=Detector([box(10, 10, 60, 110), box(100, 10, 150, 110)]),
            tracker=Tracker(), check_cancelled=check_cancelled,
        )

    result, service, staged, (left, right) = clip("per_person", factory)
    assert len(service.calls) == 6  # (selection + two people) x two frames
    assert result.alpha_extraction.recipe.matting_subjects == "per_person"
    assert result.diagnostics["per_person"]["parts"] == 2
    master = [o for o in staged if o.frame_number == result.diagnostics["per_person"][
        "master_frame"]][0]
    assert ((master.rgba[..., 3] > 127) == (left | right)).all()


def test_selection_matte_keeps_a_person_no_part_covers():
    from nova_layer.app.alpha_clip_service import _extract_per_person
    from nova_layer.app.video_extraction_service import FrameExtractionInput

    left, right = box(10, 10, 60, 110), box(100, 10, 150, 110)
    group = np.where(left | right, 255, 0).astype(np.uint8)

    class LostRight:  # the right person's track was lost on this frame
        def parts_for(self, frame_number):
            return [np.where(left, 255, 0).astype(np.uint8)]

    output = _extract_per_person(
        service := Service(), FrameExtractionInput(1, np.zeros((H, W, 3), np.uint8), group),
        LostRight(), should_cancel=Event().is_set, provider_options={},
    )
    assert len(service.calls) == 2  # selection + the one remaining part
    assert ((output.rgba[..., 3] > 127) == (left | right)).all()
    assert output.diagnostics["per_person_parts"] == 1


def test_together_is_unchanged_and_ignores_the_factory():
    def factory(*_args, **_kwargs):
        raise AssertionError("must not be called")

    result, service, _, _ = clip("together", factory)
    assert len(service.calls) == 2
    assert "per_person" not in result.diagnostics


def test_unavailable_detector_stops_the_render():
    def factory(*_args, **_kwargs):
        raise PerPersonUnavailable("no ComfyUI")

    with pytest.raises(VideoExtractionError) as err:
        clip("per_person", factory)
    assert err.value.code == "PER_PERSON_UNAVAILABLE"


def test_detect_graph_asks_for_many_people():
    from nova_layer.adapters.comfyui.workflows import sam3_detect_graph

    graph = sam3_detect_graph("img.png", "sam3.1.safetensors", max_detections=25)
    assert graph["text"]["inputs"]["text"] == "person:25"  # bare "person" returns one detection
    assert graph["detect"]["inputs"]["individual_masks"] is True
    assert graph["detect"]["class_type"] == "SAM3_Detect"
