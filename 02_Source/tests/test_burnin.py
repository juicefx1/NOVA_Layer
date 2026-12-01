from __future__ import annotations

import numpy as np

from nova_layer.burnin import active_boxes, clean_mask, detect_burnin_boxes, sample_frames

H, W = 270, 480


def plate(shift: int, *, burnin: bool = True, black_floor: bool = False) -> np.ndarray:
    rng = np.random.default_rng(shift)
    rgb = rng.integers(60, 200, (H, W, 3), dtype=np.uint8)  # a busy, moving picture
    if black_floor:
        rgb[250:, 200:400] = 5  # dark picture without text
    if burnin:
        rgb[255:268, 10:130] = 0  # the timecode box
        rgb[258:265, 14:126:4] = 255  # its text
    return rgb


def test_detects_the_box_and_not_a_dark_floor():
    frames = [plate(i, black_floor=True) for i in range(5)]
    boxes = detect_burnin_boxes(frames)
    assert len(boxes) == 1
    box = boxes[0]
    assert box.edge == "bottom" and box.x0 <= 10 and box.x1 >= 130 and box.y0 <= 255


def test_needs_the_box_in_two_frames_and_checks_each_frame():
    single = [plate(0)] + [plate(i, burnin=False) for i in range(1, 5)]
    assert detect_burnin_boxes(single) == []
    late = [plate(i, burnin=i >= 3) for i in range(5)]  # burn-in only at the end of the shot
    boxes = detect_burnin_boxes(late)
    assert len(boxes) == 1
    assert active_boxes(late[0], boxes) == [] and active_boxes(late[4], boxes) == boxes


def test_clean_mask_continues_the_subject_through_the_box():
    boxes = detect_burnin_boxes([plate(i) for i in range(3)])
    mask = np.zeros((H, W), np.uint8)
    mask[100:, 40:90] = 255  # a person standing behind the timecode
    mask[255:268, 10:130] = 255  # the mask also took the box
    out = clean_mask(mask, boxes)
    box = boxes[0]
    assert (out[box.y0:box.y1, 40:90] == 255).all()  # the person goes on down to the edge
    assert (out[box.y0:box.y1, box.x0:40] == 0).all() and (out[box.y0:box.y1, 90:box.x1] == 0).all()
    assert (out[:box.y0] == mask[:box.y0]).all()  # nothing above the box changes


def test_sample_frames_spreads_over_the_shot():
    picks = sample_frames(range(100, 400), count=5)
    assert picks[0] == 100 and picks[-1] == 399 and len(picks) == 5


def test_alpha_clip_continues_the_subject_through_the_burnin():
    from threading import Event

    from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
    from nova_layer.app.video_extraction_service import FrameExtractionOutput
    from nova_layer.domain.models import AlphaExtractionRecipe

    seen = []

    class Service:  # alpha = the mask it is given
        def extract_frame(self, item, *, should_cancel, provider_options):
            seen.append(item.mask.copy())
            rgba = np.zeros((*item.rgb.shape[:2], 4), np.uint8)
            rgba[..., 3] = item.mask
            rgba[255:268, 10:130, 3] = 255  # a matte that also took the box
            return FrameExtractionOutput(item.frame_number, rgba, {
                "algorithm": "test", "provider_id": "test", "provider_version": "1",
            })

    mask = np.zeros((H, W), np.uint8)
    mask[100:, 40:90] = 255
    mask[255:268, 10:130] = 255
    staged = []
    result = extract_alpha_clip(
        AlphaClipRequest(0, 3, tuple((n, f"m{n}") for n in range(4)),
                         AlphaExtractionRecipe(mode="color_affinity")),
        Service(), read_frame=plate, read_mask=lambda ref: mask,
        stage_frame=lambda o: staged.append(o) or "x", should_cancel=Event().is_set,
        report_progress=lambda *_: None,
    )
    assert result.diagnostics["burnin"]["frames"] == 4
    assert (seen[0][262, 20] == 0) and (seen[0][262, 60] == 255)  # mask cleaned before matting
    assert staged[0].rgba[262, 20, 3] == 0 and staged[0].rgba[262, 60, 3] == 255


def test_alpha_clip_without_burnin_is_unchanged():
    from threading import Event

    from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
    from nova_layer.app.video_extraction_service import FrameExtractionOutput
    from nova_layer.domain.models import AlphaExtractionRecipe

    class Service:
        def extract_frame(self, item, *, should_cancel, provider_options):
            rgba = np.zeros((*item.rgb.shape[:2], 4), np.uint8)
            rgba[..., 3] = item.mask
            return FrameExtractionOutput(item.frame_number, rgba, {
                "algorithm": "test", "provider_id": "test", "provider_version": "1",
            })

    mask = np.zeros((H, W), np.uint8)
    mask[255:268, 10:130] = 255
    staged = []
    result = extract_alpha_clip(
        AlphaClipRequest(0, 2, tuple((n, f"m{n}") for n in range(3)),
                         AlphaExtractionRecipe(mode="color_affinity")),
        Service(), read_frame=lambda n: plate(n, burnin=False), read_mask=lambda ref: mask,
        stage_frame=lambda o: staged.append(o) or "x", should_cancel=Event().is_set,
        report_progress=lambda *_: None,
    )
    assert "burnin" not in result.diagnostics
    assert (staged[0].rgba[..., 3] == mask).all()
