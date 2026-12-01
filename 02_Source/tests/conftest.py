"""Drain controllers created by tests, matching the application's close lifecycle."""
from __future__ import annotations

import os

import pytest

# Qt's native macOS menu backend aborts in headless CI/Codex sessions. Preserve
# an explicitly selected platform while making the default test command portable.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Tests never reach a live ComfyUI for person snap (a running one would wrap SAM 2 selections).
os.environ.setdefault("NOVA_PERSON_SELECT", "off")


@pytest.fixture(autouse=True)
def close_test_controllers(monkeypatch):
    # Tests often create controllers without a WorkspaceWindow. Retain them until
    # their worker pools drain; Qt signal owners must not be garbage-collected
    # while a frame request or prefetch from that test is still running.
    from nova_layer.app.project_controller import ProjectController

    controllers = []
    original = ProjectController.__init__

    def tracked_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        controllers.append(self)

    monkeypatch.setattr(ProjectController, "__init__", tracked_init)
    yield
    for controller in reversed(controllers):
        assert controller.shutdown(timeout_ms=10000), "Test left controller workers running"
