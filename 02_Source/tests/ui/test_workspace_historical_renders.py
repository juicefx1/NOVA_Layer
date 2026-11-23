"""Range-change historical render labels in the Workspace inspector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from pytestqt.qtbot import QtBot

from nova_layer.adapters.media.image_sequence_reader import ImageSequenceReader
from nova_layer.app.project_controller import ProjectController
from nova_layer.domain.models import (
    BoundingRegion,
    GuidancePoint,
    MaturityState,
    SmartLayerRender,
)
from nova_layer.object_workflow.application.workspace_manager import WorkspaceManager
from nova_layer.ui.workspace import WorkspaceWindow, render_combo_label


def _png_sequence(tmp_path: Path, frames: int = 8) -> Path:
    seq = tmp_path / "seq"
    seq.mkdir(parents=True, exist_ok=True)
    for index in range(frames):
        Image.fromarray(
            np.full((20, 30, 3), fill_value=40 + index * 8, dtype=np.uint8),
            mode="RGB",
        ).save(seq / f"frame_{index:04d}.png")
    return seq


def test_render_combo_label_marks_off_range_as_historical() -> None:
    render = SmartLayerRender(version=2, frame_start=0, frame_end=7, frames=[], protected=True)
    assert render_combo_label(render, range_start=0, range_end=7) == (
        "Render v0002 · 0–7 · Protected"
    )
    assert render_combo_label(render, range_start=0, range_end=5) == (
        "Render v0002 · 0–7 · Historical · Protected"
    )


def test_workspace_render_combo_shows_historical_after_range_change(
    tmp_path: Path,
    qtbot: QtBot,
) -> None:
    WorkspaceManager.reset_shared_for_tests()
    workspace = WorkspaceManager(tmp_path / "workspace.json")
    workspace.load()
    root = tmp_path / "proj"
    root.mkdir()
    controller = ProjectController(media_reader=ImageSequenceReader())
    assert controller.create_project("Historical Render", root) is not None
    window = WorkspaceWindow(controller, workspace=workspace)
    qtbot.addWidget(window)
    window.show()
    seq = _png_sequence(tmp_path)
    assert controller.import_media(seq)
    shot = controller.active_shot
    assert shot is not None
    assert controller.update_shot_selection(0, 7, 4)
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    layer.renders.append(SmartLayerRender(version=1, frame_start=0, frame_end=7, frames=[]))
    layer.render_version_counter = 1
    window._refresh_render_controls(layer.renders)
    assert window.render_version.itemText(0) == "Render v0001 · 0–7"
    assert window.verify_render_button.isVisible()
    assert window.export_button.isEnabled()

    assert controller.update_shot_selection(0, 5, 4)
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    assert window.render_version.itemText(0) == "Render v0001 · 0–7 · Historical"
    assert window.verify_render_button.isVisible()
    window._refresh_workflow_enabled()
    assert window.render_button.isEnabled() is False
    assert window.export_button.isEnabled()
    assert window.propagate_button.isEnabled()
    assert window._selected_render() is not None
    assert window._selected_render().version == 1
