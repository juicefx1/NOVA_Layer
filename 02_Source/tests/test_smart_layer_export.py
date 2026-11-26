from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import nova_layer.export.smart_layer as smart_layer_export_module
from nova_layer.adapters.persistence.preview_store import PngPreviewStore
from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease
from nova_layer.domain.models import ExtractionPreview, SmartLayerRender
from nova_layer.export.smart_layer import (
    ExportFormat,
    SmartLayerExportError,
    export_smart_layer_assets,
    load_rgba_png,
    write_openexr_rgba,
    write_rgba_mov,
)


def _write_rgba_package(tmp_path: Path) -> tuple[Path, SmartLayerRender]:
    package = tmp_path / "project.nova"
    package.mkdir()
    store = PngPreviewStore()
    frames: list[ExtractionPreview] = []
    checksums: dict[str, str] = {}
    for index in range(3):
        rgba = np.zeros((12, 16, 4), dtype=np.uint8)
        rgba[..., 0] = 40 + index * 20
        rgba[..., 1] = 80
        rgba[..., 2] = 120
        rgba[..., 3] = 200
        reference = f"renders/v0001/frame_{index:06d}.png"
        store.save(package, reference, rgba)
        frames.append(
            ExtractionPreview(
                frame_number=index,
                image_reference=reference,
                mask_reference=f"masks/frame_{index:06d}.png",
            )
        )
        checksums[reference] = "unused"
    render = SmartLayerRender(
        version=1,
        frame_start=0,
        frame_end=2,
        frames=frames,
        checksums=checksums,
    )
    return package, render


def test_openexr_round_trip_preserves_normalized_rgba(tmp_path: Path) -> None:
    OpenEXR = pytest.importorskip("OpenEXR")
    Imath = pytest.importorskip("Imath")
    rgba = np.zeros((8, 10, 4), dtype=np.uint8)
    rgba[..., 0] = 64
    rgba[..., 1] = 128
    rgba[..., 2] = 192
    rgba[..., 3] = 255
    path = tmp_path / "frame.exr"
    write_openexr_rgba(path, rgba)
    assert path.is_file()
    inp = OpenEXR.InputFile(str(path))
    red = np.frombuffer(
        inp.channel("R", Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32
    ).reshape(8, 10)
    alpha = np.frombuffer(
        inp.channel("A", Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32
    ).reshape(8, 10)
    assert red[0, 0] == pytest.approx(64 / 255, abs=1e-3)
    assert alpha[0, 0] == pytest.approx(1.0, abs=1e-3)


def test_rgba_mov_writes_quicktime_container(tmp_path: Path) -> None:
    frames = [
        np.full((8, 8, 4), fill_value=(180, 40, 90, 255), dtype=np.uint8),
        np.full((8, 8, 4), fill_value=(20, 200, 40, 128), dtype=np.uint8),
    ]
    path = tmp_path / "layer.mov"
    write_rgba_mov(path, frames, frame_rate=24.0)
    assert path.stat().st_size > 0


def test_rgba_mov_stops_when_cancelled_during_encoding(tmp_path: Path) -> None:
    frames = [
        np.full((8, 8, 4), fill_value=(180, 40, 90, 255), dtype=np.uint8),
        np.full((8, 8, 4), fill_value=(20, 200, 40, 128), dtype=np.uint8),
    ]
    checks = {"count": 0}

    def should_cancel() -> bool:
        checks["count"] += 1
        return checks["count"] >= 3

    with pytest.raises(SmartLayerExportError, match="cancelled"):
        write_rgba_mov(
            tmp_path / "cancelled.mov",
            frames,
            frame_rate=24.0,
            should_cancel=should_cancel,
        )


def test_png_export_cancellation_removes_staging_and_final_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, render = _write_rgba_package(tmp_path)
    destination = tmp_path / "exports"
    destination.mkdir()
    cancelled = {"value": False}
    real_copy2 = smart_layer_export_module.copy2

    def copy_then_cancel(source: Path, target: Path) -> Path:
        result = real_copy2(source, target)
        cancelled["value"] = True
        return result

    monkeypatch.setattr(smart_layer_export_module, "copy2", copy_then_cancel)
    stem = "cancelled_png"
    with pytest.raises(SmartLayerExportError, match="cancelled"):
        export_smart_layer_assets(
            package_path=package,
            destination_directory=destination,
            export_stem=stem,
            render=render,
            format=ExportFormat.PNG_SEQUENCE,
            project={"id": "p", "name": "Demo"},
            shot={"id": "s", "name": "Shot"},
            smart_layer={"id": "l", "name": "Layer"},
            frame_rate=24.0,
            should_cancel=lambda: cancelled["value"],
        )

    assert not (destination / stem).exists()
    assert not list(destination.glob(f".{stem}.staging_*"))


def test_export_rejects_busy_final_path_then_recovers(tmp_path: Path) -> None:
    package, render = _write_rgba_package(tmp_path)
    destination = tmp_path / "exports"
    destination.mkdir()
    stem = "shared_export"
    blocker = ProjectPackageLease.acquire(destination / stem)
    arguments = {
        "package_path": package,
        "destination_directory": destination,
        "export_stem": stem,
        "render": render,
        "format": ExportFormat.PNG_SEQUENCE,
        "project": {"id": "p", "name": "Demo"},
        "shot": {"id": "s", "name": "Shot"},
        "smart_layer": {"id": "l", "name": "Layer"},
        "frame_rate": 24.0,
    }

    try:
        with pytest.raises(SmartLayerExportError, match="already being written"):
            export_smart_layer_assets(**arguments)  # type: ignore[arg-type]
    finally:
        assert blocker.release()

    result = export_smart_layer_assets(**arguments)  # type: ignore[arg-type]
    assert result.path == destination / stem


def test_export_cancellation_after_manifest_prevents_final_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package, render = _write_rgba_package(tmp_path)
    destination = tmp_path / "exports"
    destination.mkdir()
    cancelled = {"value": False}
    real_write_text = Path.write_text

    def write_then_cancel(
        path: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        written = real_write_text(
            path,
            data,
            encoding=encoding,
            errors=errors,
            newline=newline,
        )
        if path.name == "manifest.json" and ".staging_" in path.parent.name:
            cancelled["value"] = True
        return written

    monkeypatch.setattr(Path, "write_text", write_then_cancel)
    stem = "late_cancel"
    with pytest.raises(SmartLayerExportError, match="cancelled"):
        export_smart_layer_assets(
            package_path=package,
            destination_directory=destination,
            export_stem=stem,
            render=render,
            format=ExportFormat.PNG_SEQUENCE,
            project={"id": "p", "name": "Demo"},
            shot={"id": "s", "name": "Shot"},
            smart_layer={"id": "l", "name": "Layer"},
            frame_rate=24.0,
            should_cancel=lambda: cancelled["value"],
        )

    assert not (destination / stem).exists()
    assert not list(destination.glob(f".{stem}.staging_*"))


def test_export_smart_layer_assets_all_formats(tmp_path: Path) -> None:
    pytest.importorskip("OpenEXR")
    package, render = _write_rgba_package(tmp_path)
    destination = tmp_path / "exports"
    destination.mkdir()
    common = {
        "package_path": package,
        "destination_directory": destination,
        "render": render,
        "project": {"id": "p", "name": "Demo"},
        "shot": {"id": "s", "name": "Shot", "frame_rate": 24.0, "width": 16, "height": 12},
        "smart_layer": {"id": "l", "name": "Layer"},
        "frame_rate": 24.0,
    }
    png = export_smart_layer_assets(
        export_stem="demo_png", format=ExportFormat.PNG_SEQUENCE, **common
    )
    exr = export_smart_layer_assets(
        export_stem="demo_exr", format=ExportFormat.OPENEXR_SEQUENCE, **common
    )
    mov = export_smart_layer_assets(export_stem="demo_mov", format=ExportFormat.RGBA_MOV, **common)
    assert len(list(png.path.glob("frame_*.png"))) == 3
    assert len(list(exr.path.glob("frame_*.exr"))) == 3
    assert list(mov.path.glob("*.mov"))
    png_manifest = json.loads((png.path / "manifest.json").read_text(encoding="utf-8"))
    assert png_manifest["format_id"] == "png_sequence"
    assert exr.path.name.endswith("demo_exr")
    loaded = load_rgba_png(next(png.path.glob("frame_*.png")))
    assert loaded.shape == (12, 16, 4)


def test_export_names_frames_by_source_frame_number(tmp_path: Path) -> None:
    from nova_layer.host.nuke_plugin.nova_nuke import load_export

    package, render = _write_rgba_package(tmp_path)
    destination = tmp_path / "exports"
    destination.mkdir()
    result = export_smart_layer_assets(
        package_path=package, destination_directory=destination, export_stem="plate180",
        render=render, format=ExportFormat.PNG_SEQUENCE,
        project={"id": "p", "name": "Demo"},
        shot={"id": "s", "name": "Shot", "frame_rate": 24.0, "width": 16, "height": 12},
        smart_layer={"id": "l", "name": "Layer"}, frame_rate=24.0, source_frame_offset=180,
    )
    names = sorted(path.name for path in result.path.glob("frame_*.png"))
    assert names == ["frame_000180.png", "frame_000181.png", "frame_000182.png"]
    manifest = json.loads((result.path / "manifest.json").read_text(encoding="utf-8"))
    record = manifest["render"]
    assert (record["frame_start"], record["frame_end"]) == (180, 182)
    assert (record["index_frame_start"], record["index_frame_end"]) == (0, 2)
    assert record["source_frame_offset"] == 180
    assert [f["source_frame_number"] for f in record["frames"]] == [180, 181, 182]
    # The pixels are the render's, frame for frame.
    first = load_rgba_png(result.path / "frame_000180.png")
    assert int(first[0, 0, 0]) == 40
    # Nuke reads it on the plate's own frame numbers.
    info = load_export(result.path)
    assert (info["frame_start"], info["frame_end"]) == (180, 182)
    assert info["file_pattern"] == "frame_%06d.png"


def test_export_rejects_negative_frame_offset(tmp_path: Path) -> None:
    package, render = _write_rgba_package(tmp_path)
    with pytest.raises(SmartLayerExportError):
        export_smart_layer_assets(
            package_path=package, destination_directory=tmp_path, export_stem="bad",
            render=render, format=ExportFormat.PNG_SEQUENCE, project={}, shot={},
            smart_layer={}, frame_rate=24.0, source_frame_offset=-1,
        )
