"""Motion-aware SAM 2 candidate selection (SAMURAI-style Kalman prior)."""

from __future__ import annotations

import numpy as np
import pytest

from nova_layer.adapters.capabilities.motion_selection import (
    BoxKalmanFilter,
    MotionAwareSelector,
    box_iou,
    mask_box,
    select_in_decoder_outputs,
)


def _box(x: float, w: float = 0.1, y: float = 0.4, h: float = 0.2):
    return (x, y, x + w, y + h)


def _mask(box, size: int = 100) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    x0, y0, x1, y1 = (int(round(v * size)) for v in box)
    mask[y0:y1, x0:x1] = True
    return mask


def test_mask_box_and_iou():
    assert mask_box(np.zeros((4, 4), dtype=bool)) is None
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:5, 4:10] = True
    assert mask_box(mask) == (0.2, 0.2, 0.5, 0.5)
    assert box_iou(_box(0.1), _box(0.1)) == pytest.approx(1.0)
    assert box_iou(_box(0.1), _box(0.5)) == 0.0
    assert box_iou(None, _box(0.1)) == 0.0


def test_kalman_filter_extrapolates_constant_motion():
    kf = BoxKalmanFilter(_box(0.10))
    for step in range(1, 12):
        kf.predict()
        kf.update(_box(0.10 + 0.02 * step))
    kf.predict()
    predicted = kf.box()
    assert predicted[0] == pytest.approx(0.10 + 0.02 * 12, abs=0.01)


def _track_with_distractor(selector: MotionAwareSelector, *, steps: int = 30):
    """Target moves right; from step 20 a distractor on the left scores slightly higher."""
    chosen_x = []
    for step in range(steps):
        target = _box(0.10 + 0.01 * step)
        distractor = _box(0.70 - 0.005 * step)
        fragment = _box(0.10 + 0.01 * step, w=0.03)
        if step >= 20:
            scores = np.array([0.80, 0.84, 0.30])
        else:
            scores = np.array([0.90, 0.40, 0.30])
        index = selector.choose(scores, [target, distractor, fragment])
        chosen_x.append([target, distractor, fragment][index][0])
    return chosen_x


def test_motion_prior_keeps_target_when_distractor_scores_higher():
    plain = _track_with_distractor(MotionAwareSelector(kf_weight=0.0))
    assert plain[25] > 0.5  # SAM's best score alone jumps to the distractor
    selector = MotionAwareSelector(stable_frames=10)
    aware = _track_with_distractor(selector)
    assert all(x < 0.5 for x in aware)
    assert selector.stats.motion_overrides == 10
    assert selector.stats.override_steps[0] == 21


def test_unstable_or_absent_object_falls_back_to_sam_and_resets():
    selector = MotionAwareSelector(stable_frames=2)
    boxes = [_box(0.1), _box(0.6)]
    for _ in range(3):
        selector.choose(np.array([0.9, 0.2]), boxes)
    # Low SAM confidence on the chosen candidate breaks stability...
    selector.choose(np.array([0.2, 0.1]), boxes)
    assert selector._stable == 0
    # ...so the next frame trusts SAM's ranking and re-initialises from it.
    assert selector.choose(np.array([0.3, 0.8]), boxes) == 1
    # An absent object never updates the filter and returns SAM's choice.
    selector = MotionAwareSelector(stable_frames=1)
    selector.choose(np.array([0.9, 0.2]), boxes)
    assert selector.choose(np.array([0.1, 0.9]), boxes, object_present=False) == 1
    assert selector._stable == 0


def test_reanchor_from_confirmed_mask_and_empty_mask():
    selector = MotionAwareSelector()
    selector.reset(_mask(_box(0.2)))
    assert selector._filter is not None and selector.stats.resets == 1
    selector.reanchor(np.zeros((10, 10), dtype=bool))
    assert selector._filter is None
    with pytest.raises(ValueError):
        selector.choose(np.array([0.5]), [])
    with pytest.raises(ValueError):
        MotionAwareSelector(kf_weight=2.0)


def _decoder_outputs(boxes, scores, present=True):
    masks = np.stack([np.where(_mask(box, 64), 5.0, -5.0) for box in boxes])[None]
    tokens = np.arange(len(boxes) * 2, dtype=np.float32).reshape(1, len(boxes), 2)
    objects = np.array([[1.0 if present else -1.0]])
    return masks, np.array([scores], dtype=np.float32), tokens, objects


def test_decoder_hook_raises_only_the_chosen_score():
    selector = MotionAwareSelector(stable_frames=1)
    target, distractor = _box(0.1), _box(0.6)
    select_in_decoder_outputs(selector, _decoder_outputs([target, distractor], [0.9, 0.2]))
    moved = _box(0.12)
    outputs = _decoder_outputs([moved, distractor], [0.80, 0.82])
    masks, ious, tokens, objects = select_in_decoder_outputs(selector, outputs)
    assert int(np.argmax(ious[0])) == 0
    assert ious[0, 0] == pytest.approx(0.82 + 1e-3)
    assert ious[0, 1] == pytest.approx(0.82)
    assert masks is outputs[0] and tokens is outputs[2] and objects is outputs[3]


def test_decoder_hook_passes_through_unchanged_cases():
    selector = MotionAwareSelector()
    single = _decoder_outputs([_box(0.1)], [0.9])
    assert select_in_decoder_outputs(selector, single) is single
    agree = _decoder_outputs([_box(0.1), _box(0.6)], [0.9, 0.1])
    assert select_in_decoder_outputs(selector, agree) is agree
