from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nova_layer.adapters.media.image_sequence_reader import ImageSequenceReader
from nova_layer.app.project_controller import ProjectController
from nova_layer.app.relighting import load_passes, relight_preview
from nova_layer.domain.models import BoundingRegion, SmartLayer
from nova_layer.ui.relight_dialog import RelightDialog


@pytest.fixture
def passes(tmp_path):
    arrays = (np.full((16, 24, 3), 128, dtype=np.uint8),
              np.broadcast_to(np.array([128, 128, 255], dtype=np.uint8), (16, 24, 3)),
              np.tile(np.arange(24, dtype=np.uint8) * 10, (16, 1)))
    paths = tuple(tmp_path / f"{name}.png" for name in ("base", "normal", "alpha"))
    for path, array in zip(paths, arrays, strict=True):
        Image.fromarray(array).save(path)
    return paths


def test_front_light_preserves_base_and_alpha_back_light_goes_dark(passes):
    base, normal, alpha = load_passes(*passes)
    front = relight_preview(base, normal, alpha, ambient=0)
    back = relight_preview(base, normal, alpha, azimuth=180, ambient=0)
    np.testing.assert_array_equal(front[:, :, :3], base)
    np.testing.assert_array_equal(front[:, :, 3], alpha)
    assert not back[:, :, :3].any()
    np.testing.assert_array_equal(back[:, :, 3], alpha)


def test_mismatched_passes_rejected(passes):
    Image.new("L", (2, 3)).save(passes[2])
    with pytest.raises(ValueError, match="identical"):
        load_passes(*passes)


def test_nonfinite_light_rejected(passes):
    with pytest.raises(ValueError, match="finite"):
        relight_preview(*load_passes(*passes), intensity=float("nan"))


def test_high_bit_depth_rejected_instead_of_silently_quantized(passes):
    Image.fromarray(np.full((16, 24), 65535, dtype=np.uint16)).save(passes[2])
    with pytest.raises(ValueError, match="8-bit"):
        load_passes(*passes)


def test_import_persists_independent_copy_and_dialog_reopens(passes, tmp_path, qtbot, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (24, 16)).save(source / "0000.png")
    controller = ProjectController(media_reader=ImageSequenceReader())
    assert controller.create_project("Relight", tmp_path)
    assert controller.import_media(source)
    controller.update_artist_guidance([], BoundingRegion(x=0, y=0, width=1, height=1))
    assert controller.import_relight_passes(0, passes)
    layer = controller.active_shot.smart_layers[0]
    record = layer.relight_passes[0]
    assert not Path(record.normal).is_absolute()
    assert (controller.package_path / record.normal).is_file()
    assert controller.open_project(controller.package_path)
    assert controller.active_shot.smart_layers[0].relight_passes[0] == record
    restored = SmartLayer.model_validate_json(layer.model_dump_json())
    assert restored.relight_passes == layer.relight_passes
    Image.new("RGB", (24, 16), "red").save(passes[0])
    dialog = RelightDialog(controller)
    qtbot.addWidget(dialog)
    assert dialog.export_button.isEnabled()
    before = dialog.result_rgba.copy()
    dialog.controls["azimuth"].setValue(180)
    assert not np.array_equal(before[:, :, :3], dialog.result_rgba[:, :, :3])
    np.testing.assert_array_equal(before[:, :, 3], dialog.result_rgba[:, :, 3])
    assert dialog.arrays[0][0, 0, 0] == 128
    assert not controller.import_relight_passes(5, passes)
    from nova_layer.ui import relight_dialog

    exported = tmp_path / "preview.png"
    monkeypatch.setattr(relight_dialog.QFileDialog, "getSaveFileName",
                        lambda *a: (str(exported), "PNG"))
    dialog.export_preview()
    with Image.open(exported) as image:
        np.testing.assert_array_equal(np.asarray(image), dialog.result_rgba)
    protected = controller.package_path / record.base_color
    original = protected.read_bytes()
    monkeypatch.setattr(relight_dialog.QFileDialog, "getSaveFileName",
                        lambda *a: (str(protected), "PNG"))
    warnings = []
    monkeypatch.setattr(relight_dialog.QMessageBox, "warning", lambda *a: warnings.append(a))
    dialog.export_preview()
    assert warnings
    assert protected.read_bytes() == original
