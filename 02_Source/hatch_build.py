"""Hatch build hook: ship Background Removal engine in sdist and wheel."""

from __future__ import annotations

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_SKIP_SUFFIXES = {".pyc", ".pyo"}
_ENGINE = "engine.py"
_PLUGIN = "nova_background_removal"


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, object]) -> None:
        del version
        root = Path(self.root)
        bundled = root / "plugins" / _PLUGIN
        checkout = root.parent / "plugins" / _PLUGIN
        source = bundled if (bundled / _ENGINE).is_file() else checkout
        if not (source / _ENGINE).is_file():
            raise FileNotFoundError(
                "Background Removal engine.py not found for packaging "
                f"(looked at {bundled} and {checkout})"
            )
        target = (
            f"nova_layer/plugins/{_PLUGIN}"
            if self.target_name == "wheel"
            else f"plugins/{_PLUGIN}"
        )
        mapping = build_data.setdefault("force_include", {})
        if not isinstance(mapping, dict):
            raise TypeError("hatch force_include must be a dict")
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix in _SKIP_SUFFIXES or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(source).as_posix()
            mapping[str(path)] = f"{target}/{relative}"
