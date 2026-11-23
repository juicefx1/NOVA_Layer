from __future__ import annotations

import json
import struct
import threading
import zlib
from pathlib import Path

import pytest

from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.adapters.mock_operation_executor import MockOperationExecutor
from nova_layer.object_workflow.adapters.mock_precision_extraction import (
    MockPrecisionExtractionEngine,
)
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import Project
from nova_layer.object_workflow.ports.core_inference import (
    CandidateResult,
    CoreInferenceError,
    CoreInferenceRequest,
)
from nova_layer.object_workflow.ports.precision_extraction import (
    PrecisionExtractionError,
    PrecisionExtractionRequest,
    PrecisionExtractionSuccess,
)


class _BlockingCoreInference:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._delegate = MockCoreInferenceEngine()

    def generate_hypothesis(
        self,
        request: CoreInferenceRequest,
    ) -> CandidateResult | CoreInferenceError:
        self.entered.set()
        if not self.release.wait(timeout=5.0):
            raise TimeoutError("test did not release core inference")
        return self._delegate.generate_hypothesis(request)


class _BlockingPrecisionExtraction:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._delegate = MockPrecisionExtractionEngine()

    def extract(
        self,
        request: PrecisionExtractionRequest,
    ) -> PrecisionExtractionSuccess | PrecisionExtractionError:
        self.entered.set()
        if not self.release.wait(timeout=5.0):
            raise TimeoutError("test did not release precision extraction")
        return self._delegate.extract(request)


def _png_bytes(width: int, height: int, fill: int = 128) -> bytes:
    raw = bytearray()
    for _ in range(height):
        raw.append(0)
        raw.extend([fill] * width)
    compressed = zlib.compress(bytes(raw), level=9)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag)
        crc = zlib.crc32(data, crc) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def _package_snapshot(package_path: Path) -> dict[str, bytes]:
    return {
        path.relative_to(package_path).as_posix(): path.read_bytes()
        for path in sorted(package_path.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("operation_kind", ["generate_hypothesis", "generate_extraction"])
@pytest.mark.parametrize("persistence_action", ["save", "load"])
def test_running_operation_blocks_persistence_without_mutation(
    tmp_path: Path,
    operation_kind: str,
    persistence_action: str,
) -> None:
    blocking_inference = _BlockingCoreInference()
    blocking_extraction = _BlockingPrecisionExtraction()
    executor = MockOperationExecutor(step_delay_seconds=0.0)
    service = ObjectWorkflowService(
        store=JsonProjectStore(),
        inference=(
            blocking_inference
            if operation_kind == "generate_hypothesis"
            else MockCoreInferenceEngine()
        ),
        extraction=blocking_extraction,
        executor=executor,
    )
    operation_id = None
    blocker = blocking_inference if operation_kind == "generate_hypothesis" else blocking_extraction

    try:
        service.create_project("active")
        source_path = tmp_path / "source.png"
        source_path.write_bytes(_png_bytes(32, 24, fill=90))
        service.load_source(source_path)
        service.create_artist_intent(
            {
                "schema": "nova.intent.guidance.v1",
                "payload": {
                    "signals": [{"type": "positive_point", "x": 0.5, "y": 0.5}]
                },
            }
        )

        if operation_kind == "generate_extraction":
            candidate_set = service.generate_hypothesis()
            service.select_candidate(candidate_set.candidates[0].id)
            service.confirm_hypothesis()

        active_package = tmp_path / "active.nova"
        service.save_project(active_package)
        replacement_package = tmp_path / "replacement.nova"
        JsonProjectStore().save(Project(name="replacement"), replacement_package, {})

        active_project = service.project
        assert active_project is not None
        active_package_path = service.active_package_path
        active_before = _package_snapshot(active_package)
        replacement_before = _package_snapshot(replacement_package)

        if operation_kind == "generate_hypothesis":
            operation_id = service.start_generate_hypothesis()
        else:
            operation_id = service.start_generate_extraction()
        assert blocker.entered.wait(timeout=5.0)
        assert service.has_running_operation()
        project_before_rejection = active_project.model_dump(mode="json")

        with pytest.raises(ApplicationError) as exc_info:
            if persistence_action == "save":
                service.save_project(active_package)
            else:
                service.load_project(replacement_package)
        assert exc_info.value.code == "OPERATION_IN_PROGRESS"

        assert service.project is active_project
        assert active_project.model_dump(mode="json") == project_before_rejection
        assert service.active_package_path == active_package_path
        assert _package_snapshot(active_package) == active_before
        assert _package_snapshot(replacement_package) == replacement_before

        blocker.release.set()
        terminal = service.wait_operation(operation_id)
        assert terminal.status == "succeeded"

        assert service.save_project(active_package) == active_package
        manifest = json.loads((active_package / "manifest.json").read_text(encoding="utf-8"))
        assert all(operation["status"] != "running" for operation in manifest["operations"])
    finally:
        blocker.release.set()
        service.shutdown()
