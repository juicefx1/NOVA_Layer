import numpy as np
from test_workspace_selection_tools import _png_sequence, _workspace


def test_alpha_selector_restores_saved_layer_recipe(tmp_path, qtbot):
    window = _workspace(tmp_path, qtbot)
    controller = window.controller
    try:
        assert controller.import_media(_png_sequence(tmp_path))
        assert controller.update_artist_guidance([], None)
        combo = window.alpha_extraction_mode
        combo.setCurrentIndex(combo.findData("color_affinity"))
        path = controller.package_path
        # Simulate a different displayed selection without changing saved state.
        combo.blockSignals(True)
        combo.setCurrentIndex(combo.findData("mask_refine"))
        combo.blockSignals(False)
        assert controller.open_project(path)
        # MainWindow rebuilds WorkspaceWindow on project_changed.
        from nova_layer.ui.workspace import WorkspaceWindow

        reopened = WorkspaceWindow(controller)
        qtbot.addWidget(reopened)
        assert reopened.alpha_extraction_mode.currentData() == "color_affinity"
    finally:
        assert controller.shutdown()


def test_alpha_mode_routes_to_controller(tmp_path, qtbot):
    window = _workspace(tmp_path, qtbot)
    combo = window.alpha_extraction_mode
    combo.setCurrentIndex(combo.findData("color_affinity"))
    assert window.controller.alpha_extraction_mode == "color_affinity"
    assert "RGB" in combo.toolTip()
    assert window.controller.shutdown()


def test_alpha_preview_displays_composited_image(tmp_path, qtbot):
    window = _workspace(tmp_path, qtbot)
    rgba = np.full((20, 30, 4), 255, np.uint8)
    rgba[:, :15, 3] = 0
    window._background_removal_preview_ready(0, rgba)
    assert window.viewer._mask_overlay is None
    assert "preview" in window.frame_label.text()
    assert window.controller.shutdown()


def test_render_respects_selected_alpha_mode(tmp_path, qtbot, monkeypatch):
    window = _workspace(tmp_path, qtbot)
    calls = []
    monkeypatch.setattr(window.controller, "start_smart_layer_render", lambda: calls.append("mask"))
    monkeypatch.setattr(window, "_request_background_removal_clip", lambda: calls.append("matting"))
    window._request_smart_layer_render()
    window.alpha_extraction_mode.setCurrentIndex(
        window.alpha_extraction_mode.findData("color_affinity")
    )
    window._request_smart_layer_render()
    assert calls == ["mask", "matting"]
    assert window.controller.shutdown()



def test_alpha_preview_does_not_replace_a_different_timeline_frame(tmp_path, qtbot, monkeypatch):
    window = _workspace(tmp_path, qtbot)
    window._current_frame = 3
    frames = []
    monkeypatch.setattr(window.viewer, "set_frame", frames.append)
    window._background_removal_preview_ready(0, np.full((20, 30, 4), 255, np.uint8))
    assert frames == []
    assert "frame 0" in window.statusBar().currentMessage()
    assert window.controller.shutdown()


def test_alpha_modes_are_accessible_from_advanced_menu(tmp_path, qtbot):
    window = _workspace(tmp_path, qtbot)
    menu = window.advanced_button.menu()
    alpha = next(action.menu() for action in menu.actions() if action.text() == "Alpha")
    assert alpha is not None
    action = next(action for action in alpha.actions() if "Color matting" in action.text())
    action.trigger()
    window._sync_advanced_menu()
    assert window.controller.alpha_extraction_mode == "color_affinity"
    assert action.isChecked()
    assert sum(action.isChecked() for action in alpha.actions()) == 1
    assert window.controller.shutdown()


def test_matte_view_modes_redraw_the_alpha_preview(tmp_path, qtbot, monkeypatch):
    window = _workspace(tmp_path, qtbot)
    frames = []
    monkeypatch.setattr(window.viewer, "set_frame", lambda image: frames.append(image.copy()))
    rgba = np.zeros((20, 30, 4), np.uint8)
    rgba[..., :3] = (200, 150, 100)
    rgba[:, 15:, 3] = 255
    window._background_removal_preview_ready(0, rgba)
    assert "Checkerboard" in window.frame_label.text()
    window.matte_view_actions["alpha"].trigger()
    assert frames[-1][0, 20].tolist() == [255, 255, 255] and frames[-1][0, 0].tolist() == [0, 0, 0]
    window._cycle_matte_view()  # alpha -> overlay
    assert window._matte_view_mode == "overlay"
    assert frames[-1][0, 20].tolist() == [200, 150, 100]  # kept matte untouched
    assert frames[-1][0, 0, 0] > frames[-1][0, 0, 1]  # excluded area tinted red
    assert "Red Overlay" in window.frame_label.text()
    window._current_frame = 2  # another frame: nothing to redraw
    count = len(frames)
    window.set_matte_view_mode("black")
    assert len(frames) == count
    assert window.controller.shutdown()
