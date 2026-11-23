from __future__ import annotations

from pathlib import Path
from threading import Lock

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from nova_layer.adapters.color.display_transform import (
    DisplayTransformProtocol,
    LegacyDisplayTransform,
)
from nova_layer.app.color_pipeline_diagnostics import ColorPipelineDiagnostics
from nova_layer.app.false_color import (
    FalseColorMode,
    get_false_color_frame_for_decoder,
)
from nova_layer.app.frame_cache_stats import FrameCacheStats, PreviewPipelineStats
from nova_layer.app.histogram_analysis import FrameHistogram, get_frame_histogram_for_decoder
from nova_layer.app.pixel_inspection import PixelInspection, inspect_pixel
from nova_layer.app.preview_pipeline import (
    DEFAULT_PREVIEW_CACHE_MAX_BYTES,
    DEFAULT_PREVIEW_CACHE_SIZE,
    PreviewPipeline,
)
from nova_layer.app.processing_frames import (
    ProcessingColorPolicy,
    SourceTransformRequest,
)
from nova_layer.app.raw_frame_cache import (
    DEFAULT_RAW_CACHE_MAX_BYTES,
    DEFAULT_RAW_FRAME_CACHE_SIZE,
)
from nova_layer.app.working_space import WorkingSpaceSettings
from nova_layer.ports.media import MediaReader
from nova_layer.ports.scene_frames import SceneFrame

_DEFAULT_PREFETCH_COUNT = 4


class DecodeWorkerSignals(QObject):
    completed = Signal(int, str, int, object)
    failed = Signal(int, str)


class DecodeWorker(QRunnable):
    def __init__(
        self,
        request_id: int,
        path: Path,
        frame_number: int,
        pipeline: PreviewPipeline,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.path = path
        self.frame_number = frame_number
        self.pipeline = pipeline
        self.signals = DecodeWorkerSignals()

    def run(self) -> None:
        try:
            frame = self.pipeline.read_frame(self.path, self.frame_number)
        except Exception as exc:
            self.signals.failed.emit(self.request_id, str(exc))
            return
        self.signals.completed.emit(
            self.request_id,
            str(self.path),
            self.frame_number,
            frame,
        )


class PrefetchWorker(QRunnable):
    """Warm upcoming raw/preview frames without evicting foreground cache entries."""

    def __init__(
        self,
        service: FrameDecodeService,
        path: Path,
        anchor_frame: int,
        generation: int,
        count: int,
    ) -> None:
        super().__init__()
        self._service = service
        self._path = path
        self._anchor_frame = anchor_frame
        self._generation = generation
        self._count = count

    def run(self) -> None:
        service = self._service
        def is_current() -> bool:
            return service._prefetch_generation_active(self._generation)
        service._pipeline.prefetch_raw(
            self._path,
            self._anchor_frame,
            self._count,
            is_current=is_current,
        )
        if not is_current():
            return
        service._pipeline.prefetch_preview(
            self._path,
            self._anchor_frame,
            self._count,
            is_current=is_current,
        )


class FrameDecodeService(QObject):
    frame_ready = Signal(int, object)
    error_occurred = Signal(str)

    def __init__(
        self,
        reader: MediaReader,
        *,
        display_transform: DisplayTransformProtocol | None = None,
        cache_size: int = DEFAULT_PREVIEW_CACHE_SIZE,
        raw_cache_size: int = DEFAULT_RAW_FRAME_CACHE_SIZE,
        preview_cache_size: int | None = None,
        raw_cache_max_bytes: int | None = None,
        preview_cache_max_bytes: int | None = None,
        prefetch_count: int = _DEFAULT_PREFETCH_COUNT,
        thread_pool: QThreadPool | None = None,
        pipeline: PreviewPipeline | None = None,
        working_space_settings: WorkingSpaceSettings | None = None,
    ) -> None:
        super().__init__()
        if prefetch_count < 0:
            raise ValueError("prefetch_count must be non-negative")
        transform = display_transform
        if transform is None:
            transform = getattr(reader, "display_transform", None)
        if transform is None:
            transform = LegacyDisplayTransform()
        entries = preview_cache_size if preview_cache_size is not None else cache_size
        self._pipeline = pipeline or PreviewPipeline(
            reader,
            transform,
            raw_cache_size=raw_cache_size,
            preview_cache_size=entries,
            raw_cache_max_bytes=raw_cache_max_bytes,
            preview_cache_max_bytes=preview_cache_max_bytes,
            working_space_settings=working_space_settings,
        )
        self._prefetch_count = prefetch_count
        self._prefetch_generation = 0
        self._thread_pool = thread_pool or QThreadPool()
        self._shutting_down = False
        self._request_id = 0
        self._lock = Lock()
        self._active_workers: set[DecodeWorker] = set()

    @property
    def thread_pool(self) -> QThreadPool:
        return self._thread_pool

    @property
    def cache_count(self) -> int:
        return self._pipeline.preview_cache_count

    @property
    def pipeline(self) -> PreviewPipeline:
        return self._pipeline

    @property
    def raw_cache_stats(self) -> FrameCacheStats:
        return self._pipeline.raw_cache_stats

    @property
    def preview_cache_stats(self) -> FrameCacheStats:
        return self._pipeline.preview_cache_stats

    @property
    def pipeline_stats(self) -> PreviewPipelineStats:
        return self._pipeline.pipeline_stats

    @property
    def reader(self) -> MediaReader:
        return self._pipeline.reader

    @reader.setter
    def reader(self, reader: MediaReader) -> None:
        """Replace the MediaReader and drop caches for the previous source."""
        with self._lock:
            self._pipeline.set_reader(reader, keep_raw_cache=False)
            self._request_id += 1
            self._prefetch_generation += 1

    def set_display_transform(self, transform: DisplayTransformProtocol | None) -> None:
        """Update color transform; keep EXR raw cache, clear preview cache."""
        with self._lock:
            self._pipeline.set_display_transform(transform)
            self._request_id += 1
            self._prefetch_generation += 1

    def set_working_space_settings(
        self,
        settings: WorkingSpaceSettings | None,
    ) -> None:
        """Opt-in working-space settings; keep raw/SOURCE, clear working+preview."""
        with self._lock:
            self._pipeline.set_working_space_settings(settings)
            self._request_id += 1
            self._prefetch_generation += 1

    def request(self, path: Path, frame_number: int) -> None:
        if self._shutting_down:
            return
        resolved = path.expanduser().resolve()
        with self._lock:
            self._prefetch_generation += 1
            self._request_id += 1
            request_id = self._request_id
            cached = self._pipeline.get_preview(resolved, frame_number)
        if cached is not None:
            self.frame_ready.emit(frame_number, cached)
            self._schedule_prefetch(resolved, frame_number)
            return

        worker = DecodeWorker(request_id, resolved, frame_number, self._pipeline)
        worker.signals.completed.connect(self._completed)
        worker.signals.failed.connect(self._failed)
        self._active_workers.add(worker)
        self._thread_pool.start(worker)

    def get_cached(self, path: Path, frame_number: int) -> NDArray[np.uint8] | None:
        """Return a copy of a cached preview frame, or None on miss (does not decode)."""
        return self._pipeline.get_preview(path, frame_number)

    def get_source_cached(self, path: Path, frame_number: int) -> NDArray[np.uint8] | None:
        """Return a copy of a cached SOURCE frame, or None on miss (does not decode)."""
        return self._pipeline.get_source(path, frame_number)

    def put_cached(
        self,
        path: Path,
        frame_number: int,
        image: NDArray[np.uint8],
        *,
        expand_to_fit: bool = False,
    ) -> None:
        """Warm the preview cache (used by Application range-decode jobs)."""
        self._pipeline.put_preview(
            path,
            frame_number,
            image,
            expand_to_fit=expand_to_fit,
            allow_eviction=True,
        )

    def get_preview_frame(
        self,
        path: Path,
        frame_number: int,
        *,
        expand_to_fit: bool = False,
        schedule_prefetch: bool = True,
    ) -> NDArray[np.uint8]:
        """Synchronous uint8 display preview via PreviewPipeline (raw + preview caches).

        ``schedule_prefetch`` should be False for bulk range decode so worker
        prefetch does not race or multiply reader calls.
        """
        resolved = path.expanduser().resolve()
        with self._lock:
            self._prefetch_generation += 1
        decoded = self._pipeline.read_frame(
            resolved,
            frame_number,
            expand_to_fit=expand_to_fit,
        )
        if schedule_prefetch:
            self._schedule_prefetch(resolved, frame_number)
        return decoded

    def read_frame(self, path: Path, frame_number: int) -> NDArray[np.uint8]:
        """Backward-compatible alias for :meth:`get_preview_frame`."""
        return self.get_preview_frame(path, frame_number)

    def get_scene_frame(self, path: Path, frame_number: int) -> SceneFrame:
        """Scene-linear EXR pixels via raw cache (no display transform / exposure)."""
        resolved = path.expanduser().resolve()
        return self._pipeline.get_scene_frame(resolved, frame_number)

    def inspect_pixel(
        self,
        path: Path,
        frame_number: int,
        x: int,
        y: int,
        *,
        allow_decode: bool = True,
    ) -> PixelInspection:
        """Read-only PREVIEW / SOURCE / SCENE sample at ``(x, y)`` (peek-first)."""
        return inspect_pixel(
            self,
            path,
            frame_number,
            x,
            y,
            allow_decode=allow_decode,
        )

    def get_frame_histogram(
        self,
        path: Path,
        frame_number: int,
        policy: ProcessingColorPolicy,
        *,
        allow_decode: bool = True,
    ) -> FrameHistogram:
        """Read-only channel histogram for ``path``/``frame``/``policy`` (peek-first)."""
        return get_frame_histogram_for_decoder(
            self,
            path,
            frame_number,
            policy,
            allow_decode=allow_decode,
        )

    def get_false_color_frame(
        self,
        path: Path,
        frame_number: int,
        *,
        mode: FalseColorMode,
        opacity: float = 1.0,
        allow_decode: bool = True,
    ) -> tuple[NDArray[np.uint8] | None, str | None]:
        """Viewer-only false-color RGB (does not mutate caches with overlay pixels)."""
        return get_false_color_frame_for_decoder(
            self,
            path,
            frame_number,
            mode=mode,
            opacity=opacity,
            allow_decode=allow_decode,
        )

    def get_processing_frame(
        self,
        path: Path,
        frame_number: int,
        *,
        policy: ProcessingColorPolicy,
        source_transform_request: SourceTransformRequest | None = None,
    ) -> NDArray[np.uint8] | SceneFrame:
        """Processing pixels by policy (PREVIEW / SOURCE / SCENE).

        ``source_transform_request`` is SOURCE-only (None → SOURCE v1).
        """
        resolved = path.expanduser().resolve()
        return self._pipeline.get_processing_frame(
            resolved,
            frame_number,
            policy=policy,
            source_transform_request=source_transform_request,
        )

    @property
    def source_cache_stats(self) -> FrameCacheStats:
        return self._pipeline.source_cache_stats

    @property
    def working_cache_stats(self) -> FrameCacheStats:
        return self._pipeline.working_cache_stats

    @property
    def color_pipeline_diagnostics(self) -> ColorPipelineDiagnostics:
        """Read-only Viewer Color Pipeline snapshot (cache + transform identity)."""
        return self._pipeline.diagnostics_snapshot()

    def shutdown(self, *, timeout_ms: int = 5000) -> bool:
        """Invalidate deliveries and drain this decoder's workers before UI teardown."""
        with self._lock:
            self._shutting_down = True
            self._request_id += 1
            self._prefetch_generation += 1
        return self._thread_pool.waitForDone(max(0, int(timeout_ms)))

    def clear(self) -> None:
        with self._lock:
            self._pipeline.clear_all()
            self._request_id += 1
            self._prefetch_generation += 1

    def clear_preview_cache(self) -> None:
        with self._lock:
            self._pipeline.clear_preview_cache()
            self._request_id += 1
            self._prefetch_generation += 1

    def _prefetch_generation_active(self, generation: int) -> bool:
        with self._lock:
            return self._prefetch_generation_active_unlocked(generation)

    def _prefetch_generation_active_unlocked(self, generation: int) -> bool:
        return not self._shutting_down and generation == self._prefetch_generation

    def _schedule_prefetch(self, path: Path, frame_number: int) -> None:
        with self._lock:
            if self._shutting_down or self._prefetch_count < 1:
                return
            self._prefetch_generation += 1
            generation = self._prefetch_generation
            count = self._prefetch_count
        worker = PrefetchWorker(self, path, frame_number, generation, count)
        self._thread_pool.start(worker)

    def _completed(
        self,
        request_id: int,
        path: str,
        frame_number: int,
        frame: NDArray[np.uint8],
    ) -> None:
        with self._lock:
            is_latest = request_id == self._request_id
        self._discard_finished_worker(request_id)
        if is_latest:
            self.frame_ready.emit(frame_number, frame)
            self._schedule_prefetch(Path(path), frame_number)

    def _failed(self, request_id: int, message: str) -> None:
        with self._lock:
            is_latest = request_id == self._request_id
        self._discard_finished_worker(request_id)
        if is_latest:
            self.error_occurred.emit(message)

    def _discard_finished_worker(self, request_id: int) -> None:
        finished = next(
            (worker for worker in self._active_workers if worker.request_id == request_id),
            None,
        )
        if finished is not None:
            self._active_workers.discard(finished)


# Re-export defaults for callers / tests.
__all__ = [
    "DEFAULT_PREVIEW_CACHE_MAX_BYTES",
    "DEFAULT_PREVIEW_CACHE_SIZE",
    "DEFAULT_RAW_CACHE_MAX_BYTES",
    "DEFAULT_RAW_FRAME_CACHE_SIZE",
    "FrameDecodeService",
]
