"""macOS development launcher scripts and generated .app structure."""

from __future__ import annotations

import os
import plistlib
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MACOS_TOOLS = REPO_ROOT / "tools" / "macos"
CREATE_APP = MACOS_TOOLS / "create_dev_app.sh"
LAUNCHER = MACOS_TOOLS / "launch_nova_layer.sh"


def test_launcher_scripts_exist_and_are_valid_bash() -> None:
    assert CREATE_APP.is_file()
    assert LAUNCHER.is_file()
    subprocess.run(["/bin/bash", "-n", str(CREATE_APP)], check=True)
    subprocess.run(["/bin/bash", "-n", str(LAUNCHER)], check=True)


def test_create_dev_app_writes_bundle_and_checkout_root(tmp_path: Path) -> None:
    destination = tmp_path / "apps"
    subprocess.run(
        ["/bin/bash", str(CREATE_APP), str(destination)],
        check=True,
        cwd=str(REPO_ROOT),
    )
    app = destination / "NOVA Layer.app"
    executable = app / "Contents" / "MacOS" / "nova-layer-launcher"
    plist_path = app / "Contents" / "Info.plist"
    checkout_file = app / "Contents" / "Resources" / "checkout-root"

    assert executable.is_file()
    mode = executable.stat().st_mode
    assert mode & stat.S_IXUSR
    assert checkout_file.read_text(encoding="utf-8").strip() == str(REPO_ROOT)

    with plist_path.open("rb") as handle:
        plist = plistlib.load(handle)
    assert plist["CFBundleName"] == "NOVA Layer"
    assert plist["CFBundleDisplayName"] == "NOVA Layer"
    assert plist["CFBundleExecutable"] == "nova-layer-launcher"
    assert plist["CFBundlePackageType"] == "APPL"
    assert plist["CFBundleIdentifier"] == "com.supernovastudios.nova-layer.dev"
    assert "LSUIElement" not in plist

    lint = subprocess.run(
        ["/usr/bin/plutil", "-lint", str(plist_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert lint.returncode == 0, lint.stdout + lint.stderr


def test_dry_run_resolves_venv_executable(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["HOME"] = str(tmp_path / "home")
    env["NOVA_LAYER_DEV_LAUNCHER_NO_UI"] = "1"
    env["NOVA_LAYER_DEV_LAUNCHER_DRY_RUN"] = "1"
    env["NOVA_LAYER_CHECKOUT_ROOT"] = str(REPO_ROOT)
    result = subprocess.run(
        ["/bin/bash", str(LAUNCHER)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    log = tmp_path / "home" / "Library" / "Logs" / "NOVA Layer" / "nova-layer-launcher.log"
    assert result.returncode == 0, result.stderr
    text = log.read_text(encoding="utf-8")
    executable = REPO_ROOT / "02_Source" / ".venv" / "bin" / "nova-layer"
    assert executable.is_file()
    assert os.access(executable, os.X_OK)
    assert str(executable) in text
    assert "dry-run ok" in text


def test_missing_venv_fails_without_gui(tmp_path: Path) -> None:
    fake_root = tmp_path / "checkout"
    source = fake_root / "02_Source"
    source.mkdir(parents=True)
    (source / "pyproject.toml").write_text('version = "0.0.0"\n', encoding="utf-8")
    env = os.environ.copy()
    env["HOME"] = str(tmp_path / "home")
    env["NOVA_LAYER_DEV_LAUNCHER_NO_UI"] = "1"
    env["NOVA_LAYER_CHECKOUT_ROOT"] = str(fake_root)
    result = subprocess.run(
        ["/bin/bash", str(LAUNCHER)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    log = tmp_path / "home" / "Library" / "Logs" / "NOVA Layer" / "nova-layer-launcher.log"
    assert result.returncode == 1
    text = log.read_text(encoding="utf-8")
    assert "Missing virtualenv" in text
    assert str(source / ".venv") in text


def test_missing_executable_fails_without_gui(tmp_path: Path) -> None:
    fake_root = tmp_path / "checkout"
    venv_bin = fake_root / "02_Source" / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (fake_root / "02_Source" / "pyproject.toml").write_text(
        'version = "0.0.0"\n', encoding="utf-8"
    )
    env = os.environ.copy()
    env["HOME"] = str(tmp_path / "home")
    env["NOVA_LAYER_DEV_LAUNCHER_NO_UI"] = "1"
    env["NOVA_LAYER_CHECKOUT_ROOT"] = str(fake_root)
    result = subprocess.run(
        ["/bin/bash", str(LAUNCHER)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    log = tmp_path / "home" / "Library" / "Logs" / "NOVA Layer" / "nova-layer-launcher.log"
    assert result.returncode == 1
    text = log.read_text(encoding="utf-8")
    assert "Missing nova-layer executable" in text
    assert str(venv_bin / "nova-layer") in text
