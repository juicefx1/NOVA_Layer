from __future__ import annotations

import struct
import threading
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from nova_layer.object_workflow.adapters.json_project_store import JsonProjectStore
from nova_layer.object_workflow.adapters.mock_core_inference import MockCoreInferenceEngine
from nova_layer.object_workflow.adapters.mock_operation_executor import MockOperationExecutor
from nova_layer.object_workflow.adapters.mock_precision_extraction import (
    MockPrecisionExtractionEngine,
)
from nova_layer.object_workflow.application import service as service_module
from nova_layer.object_workflow.application.errors import ApplicationError
from nova_layer.object_workflow.application.service import ObjectWorkflowService
from nova_layer.object_workflow.domain.models import (
    ExtractionSettings,
    OperationStatus,
    WorkflowState,
)
from nova_layer.object_workflow.ports.core_inference import (
    CandidateResult,
    CoreInferenceError,
    CoreInferenceRequest,
)
from nova_layer.object_workflow.ports.operation_executor import OperationProgress, OperationSnapshot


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


def _intent(*signals: dict[str, object]) -> dict[str, object]:
    return {
        "schema": "nova.intent.guidance.v1",
        "payload": {"signals": list(signals)},
    }


class FailingInference:
    def generate_hypothesis(self, request: CoreInferenceRequest) -> CoreInferenceError:
        return CoreInferenceError(
            request_id=request.request_id,
            error_code="INFERENCE_FAILED",
            message="mock failure",
            retryable=False,
        )


class BlockingInference:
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


class MutatingInference:
    def __init__(self) -> None:
        self._delegate = MockCoreInferenceEngine()

    def generate_hypothesis(
        self,
        request: CoreInferenceRequest,
    ) -> CandidateResult | CoreInferenceError:
        request.intent_instruction.payload.signals[0]["x"] = 0.9
        return self._delegate.generate_hypothesis(request)


class BlockingExtraction:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._delegate = MockPrecisionExtractionEngine()

    def extract(self, request):  # type: ignore[no-untyped-def]
        self.entered.set()
        if not self.release.wait(timeout=5.0):
            raise TimeoutError("test did not release precision extraction")
        return self._delegate.extract(request)


class MutatingExtractionSettings:
    def __init__(self) -> None:
        self.adapter_settings: dict[str, object] | None = None
        self._delegate = MockPrecisionExtractionEngine()

    def extract(self, request):  # type: ignore[no-untyped-def]
        settings = request.provider_options["extraction_settings"]
        assert isinstance(settings, dict)
        settings["feather_radius"] = 999.0
        self.adapter_settings = settings
        return self._delegate.extract(request)


class OperationRuntimeTests(TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.executor = MockOperationExecutor(step_delay_seconds=0.0)
        self.service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=MockCoreInferenceEngine(),
            extraction=MockPrecisionExtractionEngine(),
            executor=self.executor,
        )
        self.service.create_project("ops")
        source = Path(self._tmp.name) / "plate.png"
        source.write_bytes(_png_bytes(40, 30, fill=90))
        self.service.load_source(source)
        self.service.create_artist_intent(_intent({"type": "positive_point", "x": 0.5, "y": 0.5}))

    def tearDown(self) -> None:
        self.executor.shutdown(wait=True)
        self._tmp.cleanup()

    def test_operation_created_before_execution_and_runs(self) -> None:
        slow = MockOperationExecutor(step_delay_seconds=0.05)
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=MockCoreInferenceEngine(),
            extraction=MockPrecisionExtractionEngine(),
            executor=slow,
        )
        service.create_project("running")
        source = Path(self._tmp.name) / "run.png"
        source.write_bytes(_png_bytes(32, 32))
        service.load_source(source)
        service.create_artist_intent(_intent({"type": "positive_point", "x": 0.4, "y": 0.4}))

        operation_id = service.start_generate_hypothesis()
        record = next(item for item in service.list_operations() if item.id == operation_id)
        self.assertEqual(OperationStatus.RUNNING, record.status)
        self.assertTrue(service.has_running_operation())
        snapshot = service.query_operation(operation_id)
        assert snapshot is not None
        self.assertEqual("running", snapshot.status)

        finished = service.wait_operation(operation_id)
        self.assertEqual("succeeded", finished.status)
        self.assertEqual(WorkflowState.CANDIDATE_SET_READY, service.project.workflow_state)
        slow.shutdown(wait=True)

    def test_successful_completion_activates_candidate_set(self) -> None:
        operation_id = self.service.start_generate_hypothesis()
        snapshot = self.service.wait_operation(operation_id)
        self.assertEqual("succeeded", snapshot.status)
        project = self.service.project
        assert project is not None
        self.assertIsNotNone(project.active_candidate_set_id)
        self.assertIsNone(project.active_hypothesis_id)
        self.assertEqual(WorkflowState.CANDIDATE_SET_READY, project.workflow_state)
        record = next(item for item in project.operations if item.id == operation_id)
        self.assertEqual(OperationStatus.SUCCEEDED, record.status)
        candidate_set = next(
            item for item in project.candidate_sets if item.id == project.active_candidate_set_id
        )
        self.assertEqual(3, len(candidate_set.candidates))
        hypothesis = self.service.select_candidate(candidate_set.candidates[0].id)
        self.assertEqual(WorkflowState.HYPOTHESIS_READY, project.workflow_state)
        self.assertEqual(hypothesis.id, project.active_hypothesis_id)

    def test_same_id_intent_mutation_cancels_stale_candidate_commit(self) -> None:
        blocking = BlockingInference()
        executor = MockOperationExecutor(step_delay_seconds=0.0)
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=blocking,
            extraction=MockPrecisionExtractionEngine(),
            executor=executor,
        )
        try:
            service.create_project("stale-live-intent")
            source = Path(self._tmp.name) / "stale-live-intent.png"
            source.write_bytes(_png_bytes(32, 32))
            service.load_source(source)
            intent = service.create_artist_intent(
                _intent({"type": "positive_point", "x": 0.3, "y": 0.3})
            )

            operation_id = service.start_generate_hypothesis()
            self.assertTrue(blocking.entered.wait(timeout=5.0))
            intent.instruction.payload.signals[0]["x"] = 0.8
            blocking.release.set()
            service.wait_operation(operation_id)

            project = service.project
            assert project is not None
            operation = next(item for item in project.operations if item.id == operation_id)
            self.assertEqual(OperationStatus.CANCELLED, operation.status)
            self.assertIn("ArtistIntent changed", operation.error_message or "")
            self.assertIsNone(project.active_candidate_set_id)
            self.assertEqual([], project.candidate_sets)
        finally:
            blocking.release.set()
            service.shutdown()

    def test_same_id_source_mutation_cancels_stale_candidate_commit(self) -> None:
        blocking = BlockingInference()
        executor = MockOperationExecutor(step_delay_seconds=0.0)
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=blocking,
            extraction=MockPrecisionExtractionEngine(),
            executor=executor,
        )
        try:
            service.create_project("stale-live-source")
            source_path = Path(self._tmp.name) / "stale-live-source.png"
            source_path.write_bytes(_png_bytes(32, 32))
            source = service.load_source(source_path)
            service.create_artist_intent(_intent({"type": "positive_point", "x": 0.3, "y": 0.3}))

            operation_id = service.start_generate_hypothesis()
            self.assertTrue(blocking.entered.wait(timeout=5.0))
            source.width = 17
            blocking.release.set()
            service.wait_operation(operation_id)

            project = service.project
            assert project is not None
            operation = next(item for item in project.operations if item.id == operation_id)
            self.assertEqual(OperationStatus.CANCELLED, operation.status)
            self.assertIn("SourceImage", operation.error_message or "")
            self.assertIsNone(project.active_candidate_set_id)
            self.assertEqual([], project.candidate_sets)
        finally:
            blocking.release.set()
            service.shutdown()

    def test_mutating_inference_receives_an_isolated_intent_snapshot(self) -> None:
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=MutatingInference(),
            extraction=MockPrecisionExtractionEngine(),
        )
        try:
            service.create_project("adapter-input-snapshot")
            source = Path(self._tmp.name) / "adapter-input-snapshot.png"
            source.write_bytes(_png_bytes(32, 32))
            service.load_source(source)
            intent = service.create_artist_intent(
                _intent({"type": "positive_point", "x": 0.3, "y": 0.3})
            )

            service.generate_hypothesis()

            self.assertEqual(0.3, intent.instruction.payload.signals[0]["x"])
        finally:
            service.shutdown()

    def test_intent_update_waits_for_terminal_candidate_commit(self) -> None:
        commit_entered = threading.Event()
        release_commit = threading.Event()
        update_started = threading.Event()
        update_finished = threading.Event()
        update_errors: list[BaseException] = []
        real_write = service_module.write_binary_mask_png

        def blocking_write(path: Path, width: int, height: int, data: bytes) -> None:
            if not commit_entered.is_set():
                commit_entered.set()
                if not release_commit.wait(timeout=5.0):
                    raise TimeoutError("test did not release candidate commit")
            real_write(path, width, height, data)

        def update_intent() -> None:
            update_started.set()
            try:
                self.service.update_artist_intent(
                    _intent({"type": "positive_point", "x": 0.7, "y": 0.7})
                )
            except BaseException as exc:  # pragma: no cover - asserted below
                update_errors.append(exc)
            finally:
                update_finished.set()

        with patch.object(service_module, "write_binary_mask_png", side_effect=blocking_write):
            operation_id = self.service.start_generate_hypothesis()
            self.assertTrue(commit_entered.wait(timeout=5.0))
            updater = threading.Thread(target=update_intent, daemon=True)
            updater.start()
            self.assertTrue(update_started.wait(timeout=5.0))
            self.assertFalse(update_finished.wait(timeout=0.1))
            release_commit.set()
            self.service.wait_operation(operation_id)
            updater.join(timeout=5.0)

        self.assertFalse(updater.is_alive())
        self.assertEqual([], update_errors)
        project = self.service.project
        assert project is not None
        self.assertIsNone(project.active_candidate_set_id)
        self.assertEqual(2, len(project.intents))
        self.assertEqual(project.intents[-1].id, project.active_intent_id)

    def test_same_id_confirmed_source_mutation_cancels_stale_extraction_commit(self) -> None:
        candidate_set = self.service.generate_hypothesis()
        self.service.select_candidate(candidate_set.candidates[0].id)
        confirmed = self.service.confirm_hypothesis()
        project = self.service.project
        assert project is not None
        source = project.source_images[0]
        replacement = source.model_copy(
            update={"id": uuid4(), "original_filename": "replacement.png"}
        )
        project.source_images.append(replacement)
        blocking = BlockingExtraction()
        self.service.set_extraction_engine(blocking)

        operation_id = self.service.start_generate_extraction()
        self.assertTrue(blocking.entered.wait(timeout=5.0))
        confirmed.source_image_id = replacement.id
        blocking.release.set()
        self.service.wait_operation(operation_id)

        operation = next(item for item in project.operations if item.id == operation_id)
        self.assertEqual(OperationStatus.CANCELLED, operation.status)
        self.assertIn("binding changed", operation.error_message or "")
        self.assertEqual([], project.extraction_results)

    def test_same_id_hypothesis_lineage_mutation_cancels_stale_extraction_commit(self) -> None:
        candidate_set = self.service.generate_hypothesis()
        hypothesis = self.service.select_candidate(candidate_set.candidates[0].id)
        self.service.confirm_hypothesis()
        project = self.service.project
        assert project is not None
        blocking = BlockingExtraction()
        self.service.set_extraction_engine(blocking)

        operation_id = self.service.start_generate_extraction()
        self.assertTrue(blocking.entered.wait(timeout=5.0))
        hypothesis.candidate_id = candidate_set.candidates[1].id
        blocking.release.set()
        self.service.wait_operation(operation_id)

        operation = next(item for item in project.operations if item.id == operation_id)
        self.assertEqual(OperationStatus.CANCELLED, operation.status)
        self.assertIn("binding changed", operation.error_message or "")
        self.assertEqual([], project.extraction_results)

    def test_extraction_settings_are_deep_copied_at_operation_start(self) -> None:
        candidate_set = self.service.generate_hypothesis()
        self.service.select_candidate(candidate_set.candidates[0].id)
        self.service.confirm_hypothesis()
        settings = ExtractionSettings(feather_radius=1.0)

        def mutate_caller_owned_settings(event: object) -> None:
            if isinstance(event, OperationProgress) and event.current == 0:
                settings.feather_radius = 9.0

        self.service.add_operation_event_handler(mutate_caller_owned_settings)
        operation_id = self.service.start_generate_extraction(settings)
        self.service.wait_operation(operation_id)

        project = self.service.project
        assert project is not None
        operation = next(item for item in project.operations if item.id == operation_id)
        extraction = project.extraction_results[-1]
        assert extraction.settings is not None
        self.assertEqual(1.0, operation.request_summary["settings"]["feather_radius"])
        self.assertEqual(1.0, extraction.settings.feather_radius)
        self.assertEqual(9.0, settings.feather_radius)

    def test_mutating_extraction_receives_non_authoritative_settings(self) -> None:
        candidate_set = self.service.generate_hypothesis()
        self.service.select_candidate(candidate_set.candidates[0].id)
        self.service.confirm_hypothesis()
        mutating = MutatingExtractionSettings()
        self.service.set_extraction_engine(mutating)

        operation_id = self.service.start_generate_extraction(
            ExtractionSettings(feather_radius=1.0)
        )
        snapshot = self.service.wait_operation(operation_id, timeout_seconds=5.0)

        self.assertEqual("succeeded", snapshot.status)
        project = self.service.project
        assert project is not None
        operation = next(item for item in project.operations if item.id == operation_id)
        self.assertEqual(OperationStatus.SUCCEEDED, operation.status)
        extraction = project.extraction_results[-1]
        assert extraction.settings is not None
        self.assertEqual(1.0, extraction.settings.feather_radius)
        assert mutating.adapter_settings is not None
        self.assertEqual(999.0, mutating.adapter_settings["feather_radius"])

    def test_cancellation(self) -> None:
        slow = MockOperationExecutor(step_delay_seconds=0.08)
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=MockCoreInferenceEngine(),
            extraction=MockPrecisionExtractionEngine(),
            executor=slow,
        )
        service.create_project("cancel")
        source = Path(self._tmp.name) / "cancel.png"
        source.write_bytes(_png_bytes(32, 32))
        service.load_source(source)
        service.create_artist_intent(_intent({"type": "positive_point", "x": 0.3, "y": 0.3}))
        before = service.project.workflow_state

        operation_id = service.start_generate_hypothesis()
        self.assertTrue(service.cancel_operation(operation_id))
        snapshot = service.wait_operation(operation_id)
        self.assertEqual("cancelled", snapshot.status)
        project = service.project
        assert project is not None
        self.assertIsNone(project.active_hypothesis_id)
        self.assertEqual(before, project.workflow_state)
        record = next(item for item in project.operations if item.id == operation_id)
        self.assertEqual(OperationStatus.CANCELLED, record.status)
        slow.shutdown(wait=True)

    def test_failed_operation_preserves_workflow(self) -> None:
        failing = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=FailingInference(),  # type: ignore[arg-type]
            extraction=MockPrecisionExtractionEngine(),
            executor=MockOperationExecutor(step_delay_seconds=0.0),
        )
        failing.create_project("fail")
        source = Path(self._tmp.name) / "fail.png"
        source.write_bytes(_png_bytes(32, 32))
        failing.load_source(source)
        failing.create_artist_intent(_intent({"type": "positive_point", "x": 0.5, "y": 0.5}))
        before = failing.project.workflow_state

        with self.assertRaises(ApplicationError) as ctx:
            failing.generate_hypothesis()
        self.assertEqual("INFERENCE_FAILED", ctx.exception.code)
        project = failing.project
        assert project is not None
        self.assertEqual(before, project.workflow_state)
        self.assertIsNone(project.active_hypothesis_id)
        self.assertEqual(OperationStatus.FAILED, project.operations[-1].status)

    def test_duplicate_request_rejected(self) -> None:
        slow = MockOperationExecutor(step_delay_seconds=0.08)
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=MockCoreInferenceEngine(),
            extraction=MockPrecisionExtractionEngine(),
            executor=slow,
        )
        service.create_project("dup")
        source = Path(self._tmp.name) / "dup.png"
        source.write_bytes(_png_bytes(32, 32))
        service.load_source(source)
        service.create_artist_intent(_intent({"type": "positive_point", "x": 0.5, "y": 0.5}))

        first = service.start_generate_hypothesis()
        with self.assertRaises(ApplicationError) as ctx:
            service.start_generate_hypothesis()
        self.assertEqual("OPERATION_IN_PROGRESS", ctx.exception.code)
        service.wait_operation(first)
        slow.shutdown(wait=True)

    def test_progress_notification(self) -> None:
        events: list[object] = []
        barrier = threading.Event()

        def handler(event: object) -> None:
            events.append(event)
            if isinstance(event, OperationProgress) and event.current >= 1:
                barrier.set()

        slow = MockOperationExecutor(step_delay_seconds=0.02)
        service = ObjectWorkflowService(
            store=JsonProjectStore(),
            inference=MockCoreInferenceEngine(),
            extraction=MockPrecisionExtractionEngine(),
            executor=slow,
        )
        service.add_operation_event_handler(handler)
        service.create_project("progress")
        source = Path(self._tmp.name) / "progress.png"
        source.write_bytes(_png_bytes(32, 32))
        service.load_source(source)
        service.create_artist_intent(_intent({"type": "positive_point", "x": 0.5, "y": 0.5}))

        operation_id = service.start_generate_hypothesis()
        self.assertTrue(barrier.wait(timeout=5.0))
        service.wait_operation(operation_id)
        progress_events = [item for item in events if isinstance(item, OperationProgress)]
        terminal = [item for item in events if isinstance(item, OperationSnapshot)]
        self.assertGreaterEqual(len(progress_events), 1)
        self.assertEqual(1, len(terminal))
        self.assertEqual("succeeded", terminal[0].status)
        messages = [item.message for item in progress_events]
        self.assertEqual(messages, sorted(messages, key=messages.index))
        slow.shutdown(wait=True)

    def test_workflow_updated_after_extraction_completion(self) -> None:
        cset = self.service.generate_hypothesis()
        self.service.select_candidate(cset.candidates[0].id)
        self.service.confirm_hypothesis()
        self.assertEqual(WorkflowState.OBJECT_CONFIRMED, self.service.project.workflow_state)
        operation_id = self.service.start_generate_extraction()
        snapshot = self.service.wait_operation(operation_id)
        self.assertEqual("succeeded", snapshot.status)
        self.assertEqual(WorkflowState.EXTRACTION_READY, self.service.project.workflow_state)
        self.assertIsNotNone(self.service.project.active_extraction_result_id)
