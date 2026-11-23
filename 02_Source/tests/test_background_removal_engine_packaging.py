"""Wheel packaging for plugins/nova_background_removal/engine.py."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from nova_layer.app.video_extraction_service import (
    FrameExtractionInput,
    VideoExtractionService,
    load_background_removal_engine,
    resolve_background_removal_engine_path,
)

SOURCE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SOURCE_ROOT.parent
CHECKOUT_ENGINE = REPO_ROOT / "plugins" / "nova_background_removal" / "engine.py"
WHEEL_ENGINE_MEMBER = "nova_layer/plugins/nova_background_removal/engine.py"


def _build_wheel(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(dest)],
        cwd=SOURCE_ROOT,
        check=True,
    )
    wheels = list(dest.glob("nova_layer-*.whl"))
    assert wheels, "hatchling did not produce a nova_layer wheel"
    return max(wheels, key=lambda path: path.stat().st_mtime)


def _archive_has_no_bytecode(archive: zipfile.ZipFile) -> None:
    names = archive.namelist()
    assert not any("__pycache__" in name or name.endswith((".pyc", ".pyo")) for name in names)


def _build_sdist(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "sdist", "-d", str(dest)],
        cwd=SOURCE_ROOT,
        check=True,
    )
    sdists = list(dest.glob("nova_layer-*.tar.gz"))
    assert sdists, "hatchling did not produce a nova_layer sdist"
    return max(sdists, key=lambda path: path.stat().st_mtime)


def test_sdist_rebuilds_wheel_without_checkout_plugins(tmp_path: Path) -> None:
    import tarfile

    sdist = _build_sdist(tmp_path / "sdist")
    with tarfile.open(sdist, "r:gz") as archive:
        names = archive.getnames()
        assert any(name.endswith("hatch_build.py") for name in names)
        assert any(
            name.endswith("plugins/nova_background_removal/engine.py") for name in names
        )
        assert not any(
            "__pycache__" in name or name.endswith((".pyc", ".pyo")) for name in names
        )
        archive.extractall(tmp_path / "unpacked", filter="data")
    unpacked = next(path for path in (tmp_path / "unpacked").iterdir() if path.is_dir())
    assert (unpacked / "plugins" / "nova_background_removal" / "engine.py").is_file()
    wheel_dir = tmp_path / "from-sdist"
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(wheel_dir)],
        cwd=unpacked,
        check=True,
    )
    wheels = list(wheel_dir.glob("nova_layer-*.whl"))
    assert wheels
    with zipfile.ZipFile(wheels[0]) as archive:
        _archive_has_no_bytecode(archive)
        assert WHEEL_ENGINE_MEMBER in archive.namelist()


def test_resolver_preserves_checkout_engine_path() -> None:
    resolved = resolve_background_removal_engine_path()
    assert resolved.is_file()
    assert resolved.resolve() == CHECKOUT_ENGINE.resolve()


def test_checkout_engine_still_extracts() -> None:
    engine = load_background_removal_engine()
    rgb = np.full((8, 8, 3), 40, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    out = VideoExtractionService(engine).extract_frame(
        FrameExtractionInput(frame_number=0, rgb=rgb, mask=mask)
    )
    assert out.rgba.shape == (8, 8, 4)


def test_wheel_bundles_engine_and_installed_copy_extracts_outside_repo(
    tmp_path: Path,
) -> None:
    wheel = _build_wheel(tmp_path / "dist")
    with zipfile.ZipFile(wheel) as archive:
        assert WHEEL_ENGINE_MEMBER in archive.namelist()
        _archive_has_no_bytecode(archive)

    target = tmp_path / "site-packages"
    target.mkdir()
    pip_env = os.environ.copy()
    pip_env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--disable-pip-version-check",
            "--target",
            str(target),
            str(wheel),
        ],
        check=True,
        env=pip_env,
    )
    installed_engine = target / "nova_layer" / "plugins" / "nova_background_removal" / "engine.py"
    assert installed_engine.is_file()

    outside = tmp_path / "outside"
    outside.mkdir()
    script = f"""
from pathlib import Path
import nova_layer
from nova_layer.app.video_extraction_service import (
    FrameExtractionInput,
    VideoExtractionService,
    load_background_removal_engine,
    resolve_background_removal_engine_path,
)
import numpy as np
target = Path({str(target.resolve())!r})
checkout = Path({str(CHECKOUT_ENGINE.resolve())!r})
package = Path(nova_layer.__file__).resolve()
assert package.is_relative_to(target), package
engine_path = resolve_background_removal_engine_path()
assert engine_path.is_file()
assert engine_path.resolve() != checkout
assert engine_path.resolve().is_relative_to(target)
normalized = str(engine_path.resolve()).replace("\\\\", "/")
assert normalized.endswith("nova_layer/plugins/nova_background_removal/engine.py")
engine = load_background_removal_engine()
rgb = np.full((8, 8, 3), 40, dtype=np.uint8)
mask = np.zeros((8, 8), dtype=np.uint8)
mask[2:6, 2:6] = 255
out = VideoExtractionService(engine).extract_frame(
    FrameExtractionInput(frame_number=0, rgb=rgb, mask=mask)
)
assert out.rgba.shape == (8, 8, 4)
assert out.rgba.dtype == np.uint8
print("ok", engine_path)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(target.resolve())
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=outside,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "ok" in completed.stdout
