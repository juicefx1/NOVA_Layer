from __future__ import annotations

import numpy as np
import pytest

from nova_layer.adapters.capabilities.person_snap_segmentation import (
    PersonSnapSegmentation,
    snap_to_person,
)
from nova_layer.domain.models import BoundingRegion, CapabilityProvenance, GuidancePoint
from nova_layer.ports.capabilities import SegmentationResult

H, W = 100, 200


def box(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


PERSON = box(10, 90, 20, 60)  # head to feet
OTHER = box(10, 90, 120, 160)
JACKET = box(30, 60, 22, 58)  # what SAM 2 returns for a click on the jacket


def pos(x, y):
    return GuidancePoint(x=x / W, y=y / H, polarity="positive")


class Sam2:
    def __init__(self, mask):
        self.mask = np.where(mask, 255, 0).astype(np.uint8)
        self.calls = 0

    def predict(self, *, frame_number, image, width, height, points, bounding_region):
        self.calls += 1
        return SegmentationResult(
            "masks/h.png", self.mask, 0.9,
            CapabilityProvenance(capability="segmentation", adapter="sam2", adapter_version="1"),
        )


class Detector:
    def __init__(self, people=None, error=None):
        self.people, self.error, self.calls = people or [], error, 0

    def detect_people(self, rgb):
        self.calls += 1
        if self.error:
            raise RuntimeError(self.error)
        return self.people

    @property
    def provenance(self):
        return {"model": "sam3.1"}


def predict(cap, points, region=None):
    return cap.predict(frame_number=0, image=np.zeros((H, W, 3), np.uint8), width=W, height=H,
                       points=points, bounding_region=region)


def test_click_on_jacket_selects_the_whole_person():
    out = predict(PersonSnapSegmentation(Sam2(JACKET), Detector([OTHER, PERSON])), [pos(40, 45)])
    assert ((out.mask > 127) == PERSON).all()
    assert out.provenance.settings["person_snap_result"] == "person"
    assert out.provenance.settings["person_snap_detected"] == 2


def test_negative_points_and_regions_stay_sam2_without_detection():
    detector = Detector([PERSON])
    cap = PersonSnapSegmentation(Sam2(JACKET), detector)
    neg = GuidancePoint(x=0.1, y=0.1, polarity="negative")
    assert ((predict(cap, [pos(40, 45), neg]).mask > 127) == JACKET).all()
    region = BoundingRegion(x=0.0, y=0.0, width=0.5, height=0.5)
    out = predict(cap, [pos(40, 45)], region)
    assert ((out.mask > 127) == JACKET).all()
    assert out.provenance.settings["person_snap_result"] == "refinement_uses_sam2"
    assert detector.calls == 0


def test_click_off_any_person_keeps_sam2():
    out = predict(PersonSnapSegmentation(Sam2(box(0, 5, 0, 5)), Detector([PERSON])), [pos(2, 2)])
    assert out.provenance.settings["person_snap_result"] == "no_person_under_click"
    assert (out.mask > 127).sum() == 25


def test_object_in_front_of_a_person_is_not_replaced():
    bag = box(40, 95, 10, 70)  # SAM 2 selected a bag that sticks out of the person
    mask, reason = snap_to_person(np.where(bag, 255, 0).astype(np.uint8), [PERSON], [pos(40, 50)])
    assert mask is None and reason == "click_mask_outside_person"


def test_two_positive_clicks_must_be_on_the_same_person():
    mask, reason = snap_to_person(np.where(JACKET, 255, 0).astype(np.uint8), [PERSON, OTHER],
                                  [pos(40, 45), pos(140, 45)])
    assert mask is None and reason == "no_person_under_click"


def test_no_detection_is_reported_and_an_outage_raises():
    nobody = PersonSnapSegmentation(Sam2(JACKET), Detector(error="INFERENCE_FAILED: empty"))
    out = predict(nobody, [pos(40, 45)])
    assert out.provenance.settings["person_snap_result"] == "no_person_detected"
    down = PersonSnapSegmentation(Sam2(JACKET), Detector(error="UNREACHABLE: refused"))
    with pytest.raises(RuntimeError, match="NOVA_PERSON_SELECT=off"):
        predict(down, [pos(40, 45)])


def test_selection_setting(monkeypatch):
    from nova_layer.adapters.capabilities import comfyui_sam3_detect
    from nova_layer.adapters.capabilities.comfyui_sam3_video import ComfyUISam3UnavailableError
    from nova_layer.app import capability_selection

    sam2 = Sam2(JACKET)
    monkeypatch.setenv("NOVA_PERSON_SELECT", "off")
    assert capability_selection._with_person_snap(sam2)[0] is sam2

    ready = {"ok": False}

    def ensure_ready(self):
        if not ready["ok"]:
            raise ComfyUISam3UnavailableError("ComfyUI unreachable")
        return "sam3.1.safetensors"

    monkeypatch.setattr(comfyui_sam3_detect.ComfyUISam3PersonDetector, "ensure_ready", ensure_ready)
    monkeypatch.setenv("NOVA_PERSON_SELECT", "auto")
    cap, mode, message = capability_selection._with_person_snap(sam2)
    assert cap is sam2 and mode == "" and "not ready" in message
    monkeypatch.setenv("NOVA_PERSON_SELECT", "on")
    with pytest.raises(RuntimeError, match="NOVA_PERSON_SELECT=on"):
        capability_selection._with_person_snap(sam2)
    ready["ok"] = True
    cap, mode, _ = capability_selection._with_person_snap(sam2)
    assert isinstance(cap, PersonSnapSegmentation) and mode == "_person_snap"
    monkeypatch.setenv("NOVA_PERSON_SELECT", "maybe")
    with pytest.raises(RuntimeError, match="auto, on or off"):
        capability_selection._with_person_snap(sam2)
