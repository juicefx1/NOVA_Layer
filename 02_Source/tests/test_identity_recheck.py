from __future__ import annotations

import numpy as np
import pytest

from nova_layer.adapters.capabilities.identity_recheck_propagation import (
    ENV_IDENTITY_RECHECK,
    ENV_IDENTITY_RECHECK_EVERY,
    IdentityRecheckPropagation,
    check_frames,
    choose_correction,
    recheck_every,
)
from nova_layer.domain.models import CapabilityProvenance
from nova_layer.ports.capabilities import (
    CorrectionAwareTemporalPropagationCapability,
    PropagationResult,
    VideoFrame,
)

H, W = 60, 100


def box(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


PERSON = box(10, 50, 20, 40)
NEIGHBOUR = box(10, 50, 42, 62)
LEAKED = PERSON | box(10, 50, 40, 52)  # the track took in part of the neighbour


class Tracker:
    """Returns LEAKED on every frame unless frame 48 has a correction; records the calls."""

    def __init__(self):
        self.calls = []

    def _result(self, n, mask):
        return PropagationResult(
            n, f"m/{n}.png", np.where(mask, 255, 0).astype(np.uint8), 0.9,
            CapabilityProvenance(capability="propagation", adapter="sam2", adapter_version="1",
                                 settings={"keep": "yes"}),
        )

    def propagate_with_corrections(self, *, master_frame, target_frames, reference_mask,
                                   reference_mask_data, frames, correction_masks):
        self.calls.append(dict(correction_masks))
        mask = PERSON if 48 in correction_masks else LEAKED
        return [self._result(n, mask) for n in target_frames]

    def propagate(self, **kwargs):
        return self.propagate_with_corrections(correction_masks={}, **kwargs)


class Detector:
    def __init__(self, people=None, error=None):
        self.people, self.error, self.frames = people, error, []

    def detect_people(self, rgb):
        self.frames.append(rgb)
        if self.error:
            raise RuntimeError(self.error)
        return self.people

    @property
    def provenance(self):
        return {"model": "sam3.1"}


def run(cap, frames=range(0, 50), master=0, corrections=None):
    vf = [VideoFrame(n, np.zeros((H, W, 3), np.uint8)) for n in frames]
    targets = [n for n in frames if n != master]
    return cap.propagate_with_corrections(
        master_frame=master, target_frames=targets, reference_mask="m/0.png",
        reference_mask_data=np.where(PERSON, 255, 0).astype(np.uint8), frames=vf,
        correction_masks=corrections or {},
    )


def test_check_frames_both_directions_from_master():
    assert check_frames(30, list(range(0, 80)), 24) == [6, 54, 78]


def test_choose_correction_rules():
    # the person's detection still overlaps the leaked track clearly -> correct
    chosen, overlap, _ = choose_correction(LEAKED, [NEIGHBOUR, PERSON])
    assert chosen is PERSON and 0.5 <= overlap < 0.85
    # track matches its detection -> nothing to do
    assert choose_correction(PERSON, [PERSON])[0] is None
    # track lost (no detection overlaps it enough) -> never jump to someone else
    assert choose_correction(box(0, 5, 90, 99), [PERSON, NEIGHBOUR])[0] is None
    assert choose_correction(PERSON, [])[0] is None


def test_small_leak_blob_triggers_although_iou_is_high():
    big = box(0, 60, 0, 90)  # a large person: a small blob barely moves IoU
    track = big | box(10, 40, 90, 100)  # 300 px beside the person, ~150 px beyond the tolerance
    chosen, overlap, share = choose_correction(track, [big])
    assert overlap >= 0.85 and share > 0.012 and chosen is big
    thin = big.copy()
    thin[:, 89] = False  # a 1 px boundary difference is no leak (tolerance + opening)
    chosen, overlap, share = choose_correction(big, [thin])
    assert chosen is None and share == 0.0


def test_leak_is_corrected_and_tracked_again():
    tracker, detector = Tracker(), Detector([PERSON, NEIGHBOUR])
    cap = IdentityRecheckPropagation(tracker, detector, every=24)
    assert isinstance(cap, CorrectionAwareTemporalPropagationCapability)
    results = run(cap)
    assert len(detector.frames) == 2  # frames 24 and 48
    assert len(tracker.calls) == 2 and sorted(tracker.calls[1]) == [24, 48]
    assert all((r.mask > 127).sum() == PERSON.sum() for r in results)
    settings = results[0].provenance.settings
    assert settings["identity_recheck_corrections"] == 2
    assert settings["keep"] == "yes"
    assert "24:" in settings["identity_recheck_log"]


def test_max_corrections_keeps_the_most_severe():
    tracker, detector = Tracker(), Detector([PERSON, NEIGHBOUR])
    results = run(IdentityRecheckPropagation(tracker, detector, every=12, max_corrections=1),
                  frames=range(0, 50))
    assert len(tracker.calls[1]) == 1  # 12, 24, 36, 48 all leaked; one kept
    settings = results[0].provenance.settings
    assert settings["identity_recheck_corrections"] == 1
    assert "kept:" in settings["identity_recheck_log"]


def test_no_leak_tracks_once():
    tracker = Tracker()
    tracker.propagate_with_corrections = (  # type: ignore[method-assign]
        lambda **kw: [Tracker()._result(n, PERSON) for n in kw["target_frames"]]
    )
    detector = Detector([PERSON])
    results = run(IdentityRecheckPropagation(tracker, detector, every=24))
    assert results[0].provenance.settings["identity_recheck_corrections"] == 0


def test_artist_corrections_kept_and_win():
    tracker, detector = Tracker(), Detector([PERSON])
    artist = {24: np.full((H, W), 255, np.uint8)}
    run(IdentityRecheckPropagation(tracker, detector, every=24), corrections=artist)
    assert len(detector.frames) == 1  # frame 24 is the artist's, only 48 is checked
    assert tracker.calls[0].keys() == {24}
    assert tracker.calls[1][24] is artist[24] and 48 in tracker.calls[1]


def test_empty_detection_is_not_an_outage_but_other_errors_are():
    cap = IdentityRecheckPropagation(Tracker(), Detector(error="INFERENCE_FAILED: empty"), every=24)
    assert run(cap)[0].provenance.settings["identity_recheck_corrections"] == 0
    cap = IdentityRecheckPropagation(Tracker(), Detector(error="connection refused"), every=24)
    with pytest.raises(RuntimeError, match="Identity re-check needs SAM 3.1"):
        run(cap)


def test_every_from_environment(monkeypatch):
    monkeypatch.delenv(ENV_IDENTITY_RECHECK_EVERY, raising=False)
    assert recheck_every() == 24
    monkeypatch.setenv(ENV_IDENTITY_RECHECK_EVERY, "12")
    assert recheck_every() == 12
    monkeypatch.setenv(ENV_IDENTITY_RECHECK_EVERY, "x")
    with pytest.raises(RuntimeError):
        recheck_every()
    from nova_layer.adapters.capabilities.identity_recheck_propagation import (
        ENV_IDENTITY_RECHECK_MAX,
        recheck_max,
    )
    monkeypatch.delenv(ENV_IDENTITY_RECHECK_MAX, raising=False)
    assert recheck_max() == 2
    monkeypatch.setenv(ENV_IDENTITY_RECHECK_MAX, "0")
    assert recheck_max() == 0
    monkeypatch.setenv(ENV_IDENTITY_RECHECK_MAX, "3")
    assert recheck_max() == 3


def test_selection_off_by_default_and_on_needs_comfyui(monkeypatch):
    from nova_layer.app import capability_selection as cs

    sentinel = object()
    monkeypatch.delenv(ENV_IDENTITY_RECHECK, raising=False)
    assert cs._with_identity_recheck(sentinel)[0] is sentinel  # type: ignore[arg-type]

    class NotReady:
        def __init__(self, **kwargs):
            assert kwargs == {"refine_iterations": 0}  # the re-check skips per-instance refinement

        def ensure_ready(self):
            raise cs.ComfyUISam3UnavailableError("not running")

    import nova_layer.adapters.capabilities.comfyui_sam3_detect as det

    monkeypatch.setattr(det, "ComfyUISam3PersonDetector", NotReady)
    monkeypatch.setenv(ENV_IDENTITY_RECHECK, "on")
    with pytest.raises(RuntimeError, match="Identity re-check was requested"):
        cs._with_identity_recheck(sentinel)  # type: ignore[arg-type]
    monkeypatch.setenv(ENV_IDENTITY_RECHECK, "maybe")
    with pytest.raises(RuntimeError, match="must be on or off"):
        cs._with_identity_recheck(sentinel)  # type: ignore[arg-type]
