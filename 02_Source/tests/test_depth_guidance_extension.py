from __future__ import annotations

import pytest

from nova_layer.app.depth_guidance import extend_depth_guidance, guidance_point_key
from nova_layer.domain.models import BoundingRegion, GuidancePoint


@pytest.mark.parametrize(
    ("x", "y", "obsolete"),
    [(0.1, 0.5, 0), (0.9, 0.5, 1), (0.5, 0.1, 2), (0.5, 0.9, 3)],
)
def test_include_expands_only_automatic_bound_and_obsolete_negative(
    x: float, y: float, obsolete: int
) -> None:
    box = BoundingRegion(x=0.3, y=0.3, width=0.4, height=0.4)
    negatives = [
        GuidancePoint(x=0.32, y=0.5, polarity="negative"),
        GuidancePoint(x=0.68, y=0.5, polarity="negative"),
        GuidancePoint(x=0.5, y=0.32, polarity="negative"),
        GuidancePoint(x=0.5, y=0.68, polarity="negative"),
    ]
    positive = GuidancePoint(x=0.5, y=0.5, polarity="positive")
    manual_negative = GuidancePoint(x=x, y=y, polarity="negative")
    include = GuidancePoint(x=x, y=y, polarity="positive")
    points, expanded = extend_depth_guidance(
        [positive, *negatives, manual_negative],
        box,
        include,
        depth_keys={guidance_point_key(p) for p in negatives},
        depth_bbox_owned=True,
    )
    assert expanded is not None
    assert expanded.x <= x <= expanded.x + expanded.width
    assert expanded.y <= y <= expanded.y + expanded.height
    assert positive in points and manual_negative in points and include in points
    assert negatives[obsolete] not in points
    assert all(p in points for i, p in enumerate(negatives) if i != obsolete)
    assert box == BoundingRegion(x=0.3, y=0.3, width=0.4, height=0.4)


@pytest.mark.parametrize("owned", [True, False])
def test_existing_points_and_manual_bounds_are_preserved(owned: bool) -> None:
    box = BoundingRegion(x=0.3, y=0.3, width=0.4, height=0.4)
    negative = GuidancePoint(x=0.5, y=0.32, polarity="negative")
    include = GuidancePoint(x=0.5, y=0.5 if owned else 0.1, polarity="positive")
    points, result = extend_depth_guidance(
        [negative],
        box,
        include,
        depth_keys={guidance_point_key(negative)},
        depth_bbox_owned=owned,
    )
    assert points == [negative, include]
    assert result == box


def test_manual_bbox_edit_relinquishes_depth_ownership(tmp_path):
    from test_media_flow import FakeMediaReader

    from nova_layer.app.project_controller import ProjectController

    controller = ProjectController(media_reader=FakeMediaReader())
    assert controller.create_project("Manual bounds", tmp_path)
    assert controller.import_media(tmp_path / "source.mov")
    original = BoundingRegion(x=0.3, y=0.3, width=0.4, height=0.4)
    point = GuidancePoint(x=0.5, y=0.5, polarity="positive")
    assert controller.update_artist_guidance([point], original)
    controller._depth_bbox_owned = True
    manual = BoundingRegion(x=0.2, y=0.2, width=0.6, height=0.6)
    try:
        assert controller.update_artist_guidance([point], manual)
        assert not controller.depth_bbox_owned
    finally:
        assert controller.shutdown()


def test_shift_on_non_master_does_not_change_master_guidance(tmp_path):
    from test_media_flow import FakeMediaReader

    from nova_layer.app.project_controller import ProjectController

    controller = ProjectController(media_reader=FakeMediaReader())
    assert controller.create_project("Frame safety", tmp_path)
    assert controller.import_media(tmp_path / "source.mov")
    point = GuidancePoint(x=0.5, y=0.5, polarity="positive")
    assert controller.update_artist_guidance([point], None)
    controller._preview_frame_number = controller.active_shot.master_frame + 1
    try:
        assert not controller.extend_one_click_selection(1, 1)
        assert controller.active_shot.smart_layers[0].artist_intent.points == [point]
        assert "Master Frame" in controller.last_one_click_failure_reason
    finally:
        assert controller.shutdown()
