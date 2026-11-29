from __future__ import annotations

import logging
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from hashlib import file_digest
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Literal, Protocol, cast
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, QTimer, Signal

from nova_layer.adapters.capabilities.mock import (
    MockPropagationCapability,
    MockSegmentationCapability,
    MockSkeletonDetectionCapability,
    MockSkeletonTrackingCapability,
)
from nova_layer.adapters.color.display_transform import (
    DisplayTransformDiagnostics,
    DisplayTransformProtocol,
    LegacyDisplayTransform,
)
from nova_layer.adapters.color.settings import ResolvedColorSettings
from nova_layer.adapters.media.image_sequence_reader import (
    ImageSequenceReader,
    _load_openimageio,
    list_sequence_files,
    sequence_first_frame_number,
)
from nova_layer.adapters.media.media_reader_factory import MediaReaderFactory
from nova_layer.adapters.media.pyav_reader import PyAvMediaReader
from nova_layer.adapters.persistence.directory_lease import (
    DEFAULT_ORPHAN_GRACE_SECONDS,
    REMOVAL_TOMBSTONE_SUFFIX,
    ActiveDirectoryLease,
    collect_inactive_detached_markers,
    inspect_directory_retirement,
    remove_inactive_leased_directory,
)
from nova_layer.adapters.persistence.durability import (
    PersistenceDurabilityError,
    directory_durability_barrier,
)
from nova_layer.adapters.persistence.json_store import (
    JsonProjectStore,
    ProjectStoreError,
    RecoveryJournalPolicy,
    RecoveryPublicationState,
)
from nova_layer.adapters.persistence.mask_store import MaskStoreError, PngMaskStore
from nova_layer.adapters.persistence.preview_store import PngPreviewStore, PreviewStoreError
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageLease,
    ProjectPackageLeaseError,
)
from nova_layer.adapters.persistence.safe_paths import (
    UnsafePackagePathError,
    resolve_within_root,
)
from nova_layer.app.alpha_extraction import (
    ALPHA_EXTRACTION_MODES,
    AlphaExtractionMode,
    create_matting_engine,
    matting_availability,
    recipe_options,
)
from nova_layer.app.color_pipeline_diagnostics import (
    ColorPipelineDiagnostics,
    build_color_pipeline_diagnostics,
)
from nova_layer.app.depth_analysis import DepthAnalysisService
from nova_layer.app.depth_backend import (
    create_default_depth_capability,
    depth_backend_diagnostics,
)
from nova_layer.app.depth_frame_cache import DepthFrameCache
from nova_layer.app.depth_guidance import (
    DepthGuidanceProposal,
    build_depth_guidance_proposal,
    extend_depth_guidance,
    guidance_point_key,
    merge_depth_guidance_into_points,
)
from nova_layer.app.depth_region import (
    DEFAULT_DEPTH_TOLERANCE,
    DepthRegion,
    annotate_tolerance_cliff,
    depth_to_grayscale,
    extract_depth_region,
)
from nova_layer.app.false_color import (
    FalseColorMode,
    get_false_color_frame_for_decoder,
)
from nova_layer.app.frame_cache_stats import FrameCacheStats
from nova_layer.app.frame_decode_service import FrameDecodeService
from nova_layer.app.histogram_analysis import FrameHistogram, get_frame_histogram_for_decoder
from nova_layer.app.inference_runtime import (
    MATTING_RUNTIME_CHOICES,
    MattingRuntimeChoice,
    apply_matting_runtime,
    save_matting_runtime,
)
from nova_layer.app.job_service import (
    DEFAULT_SHUTDOWN_TIMEOUT_MS,
    JobResult,
    ProcessingJobService,
    ProgressCallback,
)
from nova_layer.app.maturity import (
    MaturityPromotionError,
    current_render_for_production,
    promote_to_production_ready,
)
from nova_layer.app.media_identity import compare_media
from nova_layer.app.pixel_inspection import PixelInspection, inspect_pixel
from nova_layer.app.preview_extraction import compose_rgba
from nova_layer.app.processing_frames import (
    SOURCE_TRANSFORM_VERSION,
    SOURCE_TRANSFORM_VERSION_V2,
    ProcessingColorPolicy,
    ProcessingInputDiagnostics,
    SamProcessingProfile,
    SamSourceComparison,
    SourceTransformRequest,
    build_processing_input_diagnostics,
    compare_uint8_rgb,
    uint8_rgb_sha256,
)
from nova_layer.app.project_assets import (
    MaterializedProjectAsset,
    discard_uncommitted_assets,
    materialize_unique_png,
)
from nova_layer.app.range_decode import RangeDecodeStats, decode_frame_range
from nova_layer.app.render_color_metadata import (
    build_render_color_metadata,
    load_render_color_metadata,
    validate_render_color_policy,
    write_render_color_metadata,
)
from nova_layer.app.render_commit_validation import validate_render_commit
from nova_layer.app.render_integrity import verify_render_assets
from nova_layer.app.render_operation import (
    PreparedRenderOperation,
    RenderOperationError,
    execute_prepared_alpha,
    layer_frame_sources,
    prepare_render_operation,
)
from nova_layer.app.render_readiness import (
    BackgroundRemovalClipReadiness,
    check_render_readiness,
    validation_anchor_problem,
)
from nova_layer.app.shot_analysis import ShotReport, analyze_shot, recommend
from nova_layer.app.shot_boundaries import validate_single_shot_range
from nova_layer.app.skeleton_fusion import create_fusion_candidate
from nova_layer.app.video_extraction_service import (
    PROVIDER_ID as BACKGROUND_REMOVAL_PROVIDER_ID,
)
from nova_layer.app.video_extraction_service import (
    DirectMaskExtractionService,
    FrameExtractionInput,
    FrameExtractionOutput,
    VideoExtractionError,
    VideoExtractionService,
    load_background_removal_engine,
    resolve_background_removal_engine_path,
)
from nova_layer.app.working_space import WorkingSpaceSettings
from nova_layer.benchmark_dataset import DatasetExport, export_validated_master_case
from nova_layer.depth_pose_dataset import DepthPoseDatasetExport, export_case
from nova_layer.domain.models import (
    AlphaExtractionRecipe,
    AlphaExtractionRecord,
    ArtistIntent,
    BoundingRegion,
    CapabilityProvenance,
    EvidenceRecord,
    ExtractionPreview,
    FrameResult,
    GuidancePoint,
    LifecycleState,
    MaskCorrection,
    MaturityState,
    MediaLinkState,
    MediaReference,
    Project,
    ProjectColorSettings,
    Sequence,
    Shot,
    SkeletonCorrection,
    SkeletonFusionCandidate,
    SkeletonGuidance,
    SmartLayer,
    SmartLayerRender,
    TemporalIdentityObservation,
    TemporalSkeletonObservation,
    ValidationState,
)
from nova_layer.domain.state_transitions import (
    apply_frame_correction_transition,
    apply_interior_mask_correction_transition,
    complete_validation,
    confirm_hypothesis,
    invalidate_for_master_change,
    invalidate_for_media_change,
    invalidate_for_range_change,
    mark_hypothesis_candidate,
    record_validation_decision,
    refresh_temporal_lifecycle,
    reject_hypothesis,
    remove_interior_mask_correction_transition,
    set_identity_lifecycle_from_observations,
    update_frame_confidence_state,
)
from nova_layer.export.smart_layer import (
    ExportFormat,
    SmartLayerExportError,
    export_smart_layer_assets,
)
from nova_layer.object_workflow.ports.extraction_provider import ExtractionRuntimeConfig
from nova_layer.ports.capabilities import (
    CorrectionAwareTemporalPropagationCapability,
    InteractiveSegmentationCapability,
    PropagationResult,
    SegmentationResult,
    SkeletonDetectionCapability,
    SkeletonDetectionResult,
    SkeletonTrackingCapability,
    SkeletonTrackingResult,
    TemporalPropagationCapability,
    VideoFrame,
)
from nova_layer.ports.depth import (
    DepthAnalysisCancelled,
    DepthAnalysisCapability,
    DepthAnalysisError,
    DepthFrame,
)
from nova_layer.ports.media import MediaReader, MediaReadError

logger = logging.getLogger(__name__)


class _DisplayTransformAwareReader(Protocol):
    display_transform: DisplayTransformProtocol | None


@dataclass(frozen=True, slots=True)
class HypothesisJobOutput:
    shot_id: UUID
    master_frame: int
    result: SegmentationResult


@dataclass(frozen=True, slots=True)
class DepthAnalysisJobOutput:
    shot_id: UUID
    frame_number: int
    media_fingerprint: str
    depth_frame: DepthFrame


@dataclass(frozen=True, slots=True)
class OneClickProposalRequest:
    """Snapshot of a D3.10 one-click object proposal (frame + seed are frozen)."""

    frame_number: int
    seed_x: int
    seed_y: int
    started_at: float
    used_depth_cache: bool = False


ONE_CLICK_STATUS_READY = "Ready"
ONE_CLICK_STATUS_ANALYZING_DEPTH = "Analyzing depth…"
ONE_CLICK_STATUS_BUILDING_REGION = "Building region…"
ONE_CLICK_STATUS_PREPARING_GUIDANCE = "Preparing guidance…"
ONE_CLICK_STATUS_GENERATING_HYPOTHESIS = "Generating hypothesis…"
ONE_CLICK_STATUS_READY_FOR_REVIEW = "Ready for review"
ONE_CLICK_STATUS_CANCELLED = "Cancelled"
ONE_CLICK_STATUS_FAILED = "Failed — use manual guidance"
ONE_CLICK_STATUS_IN_PROGRESS = "Object proposal already in progress"
ONE_CLICK_STATUS_INVALID = "Invalid click — use manual guidance"

ONE_CLICK_STAGE_IDLE = "IDLE"
ONE_CLICK_STAGE_CLICK_RECEIVED = "CLICK_RECEIVED"
ONE_CLICK_STAGE_ANALYZING_DEPTH = "ANALYZING_DEPTH"
ONE_CLICK_STAGE_BUILDING_REGION = "BUILDING_REGION"
ONE_CLICK_STAGE_PREPARING_GUIDANCE = "PREPARING_GUIDANCE"
ONE_CLICK_STAGE_GENERATING_HYPOTHESIS = "GENERATING_HYPOTHESIS"
ONE_CLICK_STAGE_READY = "READY"
ONE_CLICK_STAGE_FAILED = "FAILED"
ONE_CLICK_STAGE_CANCELLED = "CANCELLED"

_RETIRED_DECODER_REAP_INTERVAL_MS = 100
_RENDER_STAGING_BASE_PATTERN = r"\.staging_(?:bg_)?v[0-9]{4,}_[0-9a-f]{32}"
_RENDER_STAGING_NAME_PATTERN = re.compile(
    rf"(?:{_RENDER_STAGING_BASE_PATTERN})"
    rf"(?:\.[0-9a-f]{{32}}{re.escape(REMOVAL_TOMBSTONE_SUFFIX)})?"
)
_RENDER_PUBLISH_LEASE_PURPOSE = "render_publish"
_RENDER_DELETION_LEASE_PURPOSE = "render_deletion"
_RENDER_RETIREMENT_LEASE_PURPOSES = frozenset(
    {_RENDER_PUBLISH_LEASE_PURPOSE, _RENDER_DELETION_LEASE_PURPOSE}
)

_STATUS_TO_ONE_CLICK_STAGE = {
    ONE_CLICK_STATUS_READY: ONE_CLICK_STAGE_IDLE,
    ONE_CLICK_STATUS_ANALYZING_DEPTH: ONE_CLICK_STAGE_ANALYZING_DEPTH,
    ONE_CLICK_STATUS_BUILDING_REGION: ONE_CLICK_STAGE_BUILDING_REGION,
    ONE_CLICK_STATUS_PREPARING_GUIDANCE: ONE_CLICK_STAGE_PREPARING_GUIDANCE,
    ONE_CLICK_STATUS_GENERATING_HYPOTHESIS: ONE_CLICK_STAGE_GENERATING_HYPOTHESIS,
    ONE_CLICK_STATUS_READY_FOR_REVIEW: ONE_CLICK_STAGE_READY,
    ONE_CLICK_STATUS_CANCELLED: ONE_CLICK_STAGE_CANCELLED,
    ONE_CLICK_STATUS_FAILED: ONE_CLICK_STAGE_FAILED,
    ONE_CLICK_STATUS_IN_PROGRESS: ONE_CLICK_STAGE_CLICK_RECEIVED,
    ONE_CLICK_STATUS_INVALID: ONE_CLICK_STAGE_FAILED,
}


def sanitize_one_click_failure(message: str) -> str:
    """Short viewer-safe reason; full detail belongs in application logs."""
    text = " ".join(str(message).split())
    lower = text.casefold()
    if "already running" in lower:
        return "Another job is already running"
    if "sam" in lower and any(
        token in lower for token in ("unavail", "not found", "missing", "backend")
    ):
        return "SAM backend unavailable"
    if any(
        token in lower
        for token in (
            "at least one point",
            "no usable guidance",
            "artist guidance",
            "no valid guidance",
        )
    ):
        return "No valid guidance generated"
    if any(
        token in lower
        for token in (
            "interactive segmentation",
            "segmentation request",
            "segmentation failed",
        )
    ):
        return "Segmentation request failed"
    first_line = str(message).split("\n", 1)[0].strip()
    if len(first_line) > 96:
        return first_line[:93] + "…"
    return first_line or "Unknown error"


@dataclass(frozen=True, slots=True)
class SmartLayerExportSnapshot:
    project: Project
    shot: Shot
    package_path: Path
    scene_kwargs: dict[str, object]


@dataclass(frozen=True, slots=True)
class ProjectSaveOutcome:
    committed: bool
    recovery_publication_state: RecoveryPublicationState = RecoveryPublicationState.NONE
    error_message: str | None = None
    preexisting_recovery_detected: bool = False

    def __bool__(self) -> bool:
        return self.committed

    @property
    def recovery_committed(self) -> bool:
        """Whether this save attempt published a journal that owns the mutation."""
        return self.recovery_publication_state is not RecoveryPublicationState.NONE

    @property
    def recovery_notice_required(self) -> bool:
        """Whether the UI should prompt the artist to resolve a recovery journal."""
        return self.recovery_committed or self.preexisting_recovery_detected


@dataclass(frozen=True, slots=True)
class SmartLayerRenderJobOutput:
    shot_id: UUID
    layer_id: UUID
    layer_version: int
    render_version: int
    staging_path: Path
    frames: tuple[ExtractionPreview, ...]
    color_policy_metadata: dict[str, object] | None = None
    alpha_extraction: AlphaExtractionRecord | None = None
    requested_recipe: AlphaExtractionRecipe | None = None
    staging_lease: ActiveDirectoryLease | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    frame_range: tuple[int, int] | None = None
    prepared_operation: PreparedRenderOperation | None = None


@dataclass(frozen=True, slots=True)
class PropagationJobOutput:
    mask_results: tuple[PropagationResult, ...]
    skeleton_results: tuple[SkeletonTrackingResult, ...]
    requested_frames: tuple[int, ...] = ()
    duplicate_frames: tuple[int, ...] = ()
    duration_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class SkeletonRetrackingJobOutput:
    shot_id: UUID
    layer_id: UUID
    layer_version: int
    results: tuple[SkeletonTrackingResult, ...]


@dataclass(frozen=True, slots=True)
class SkeletonFusionDetectionJobOutput:
    shot_id: UUID
    layer_id: UUID
    layer_version: int
    frame_number: int
    result: SkeletonDetectionResult


@dataclass(frozen=True, slots=True)
class PropagationDiagnostics:
    """Diagnostics for full-range Object Identity propagation."""

    requested_frames: tuple[int, ...]
    produced_frames: tuple[int, ...]
    duplicate_frames: tuple[int, ...]
    missing_frames: tuple[int, ...]
    materialized_file_count: int
    duration_seconds: float
    mode: Literal["mock", "real"]
    complete: bool


@dataclass(frozen=True, slots=True)
class ClipDecodeDiagnostics:
    """Diagnostics for Background Removal / Smart Layer range decode."""

    range_size: int
    cache_hits: int
    decoder_opens: int
    decoded_frames: int
    decode_seconds: float
    extraction_seconds: float
    total_seconds: float
    frame_order: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RenderIntegrityReport:
    version: int
    valid: bool
    checked_files: int
    issues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RenderComparisonReport:
    base_version: int
    target_version: int
    identical: bool
    shared_frames: int
    added_frames: tuple[int, ...]
    removed_frames: tuple[int, ...]
    changed_frames: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RenderAuditReport:
    version: int
    source_layer_version: int
    frame_start: int
    frame_end: int
    frame_count: int
    storage_bytes: int
    protected: bool
    integrity_valid: bool
    issues: tuple[str, ...]
    created_at: str


class ProjectController(QObject):
    identity_confidence_threshold = 0.60
    project_changed = Signal(object)
    project_recovered = Signal(object)
    shot_changed = Signal(object)
    guidance_changed = Signal(object)
    hypothesis_ready = Signal(int, object, float)
    hypothesis_state_changed = Signal(str)
    validation_ready = Signal(object)
    validation_state_changed = Signal(object)
    correction_applied = Signal(int, object, float)
    mask_correction_removed = Signal(int, object, float)
    processing_started = Signal(str)
    processing_progress = Signal(str, int, int, str)
    processing_finished = Signal(str)
    processing_cancelled = Signal(str)
    processing_failed = Signal(str, str)
    extraction_preview_ready = Signal(int, object, str)
    smart_layer_render_ready = Signal(object)
    background_removal_preview_ready = Signal(int, object)
    smart_layer_export_ready = Signal(str)
    render_integrity_ready = Signal(object)
    render_protection_changed = Signal(int, bool)
    render_comparison_ready = Signal(object)
    render_deleted = Signal(int)
    benchmark_case_exported = Signal(str, str)
    depth_pose_case_exported = Signal(str, str, str)
    skeleton_tracking_ready = Signal(object)
    skeleton_correction_applied = Signal(int, object)
    skeleton_correction_removed = Signal(int, object)
    skeleton_retracking_ready = Signal(object)
    skeleton_fusion_candidate_ready = Signal(object)
    skeleton_fusion_reviewed = Signal(object)
    production_ready_changed = Signal(object)
    media_link_state_changed = Signal(str, str)
    recovery_available = Signal(str)
    recovery_resolved = Signal(str)
    project_migrated = Signal(object)
    frame_ready = Signal(int, object)
    error_occurred = Signal(str)
    depth_analysis_started = Signal(int)
    depth_analysis_ready = Signal(object)
    depth_analysis_failed = Signal(str)
    depth_analysis_cancelled = Signal()
    depth_region_ready = Signal(object)
    depth_region_cleared = Signal()
    depth_guidance_applied = Signal(object)
    depth_guidance_cleared = Signal()
    one_click_status_changed = Signal(str)

    def __init__(
        self,
        store: JsonProjectStore | None = None,
        media_reader: MediaReader | None = None,
        segmentation: InteractiveSegmentationCapability | None = None,
        propagation: TemporalPropagationCapability | None = None,
        skeleton_tracking: SkeletonTrackingCapability | None = None,
        skeleton_detection: SkeletonDetectionCapability | None = None,
        mask_store: PngMaskStore | None = None,
        preview_store: PngPreviewStore | None = None,
        display_transform: DisplayTransformProtocol | None = None,
        depth_analysis: DepthAnalysisCapability | None = None,
    ) -> None:
        super().__init__()
        self._store = store or JsonProjectStore()
        self._display_transform = display_transform
        self._preview_frame_number: int | None = None
        self._media_reader_injected = media_reader is not None
        self._media_reader = media_reader or PyAvMediaReader()
        self._retired_decoders: list[FrameDecodeService] = []
        self._retired_decoder_reap_timer = QTimer(self)
        self._retired_decoder_reap_timer.setInterval(_RETIRED_DECODER_REAP_INTERVAL_MS)
        self._retired_decoder_reap_timer.timeout.connect(self._reap_retired_decoders)
        self._frame_decoder = FrameDecodeService(
            self._media_reader,
            display_transform=self._display_transform,
        )
        self._frame_decoder.frame_ready.connect(self.frame_ready)
        self._frame_decoder.error_occurred.connect(self.error_occurred)
        self._segmentation = segmentation or MockSegmentationCapability()
        self._propagation = propagation or MockPropagationCapability()
        self._skeleton_tracking = skeleton_tracking or MockSkeletonTrackingCapability()
        self._skeleton_detection = skeleton_detection or MockSkeletonDetectionCapability()
        self._mask_store = mask_store or PngMaskStore()
        self._preview_store = preview_store or PngPreviewStore()
        self._jobs = ProcessingJobService()
        self._processing_snapshot: tuple[int, Path | None, str] | None = None
        self._jobs.started.connect(self._job_started)
        self._jobs.progress.connect(self.processing_progress)
        self._jobs.completed.connect(self._job_completed)
        self._jobs.cancelled.connect(self._job_cancelled)
        self._jobs.discarded.connect(self._job_discarded)
        self._jobs.failed.connect(self._job_failed)
        self._project: Project | None = None
        self._package_path: Path | None = None
        self._package_lease: ProjectPackageLease | None = None
        # A newly created/restored package has already crossed the store's full
        # durability boundary. An opened external package must earn that baseline
        # with one full source sync before incremental receipts are trusted.
        self._package_source_durability_confirmed = False
        self._pending_alpha_recipe = AlphaExtractionRecipe()
        self._alpha_engine_mode: AlphaExtractionMode | None = None
        self._alpha_extraction_engine: object | None = None
        self._background_removal_service: VideoExtractionService | None = None
        self.last_propagation_diagnostics: PropagationDiagnostics | None = None
        self.last_clip_decode_diagnostics: ClipDecodeDiagnostics | None = None
        self._last_resolved_color_settings: ResolvedColorSettings | None = None
        self._last_render_color_policy: str | None = None
        self._sam_processing_profile = SamProcessingProfile()
        self._last_sam_input_diagnostics: ProcessingInputDiagnostics | None = None
        self._depth_capability: DepthAnalysisCapability | None = (
            depth_analysis if depth_analysis is not None else create_default_depth_capability()
        )
        self._depth_cache = DepthFrameCache()
        self._depth_service: DepthAnalysisService | None = (
            DepthAnalysisService(
                frame_decoder=self._frame_decoder,
                capability=self._depth_capability,
                cache=self._depth_cache,
            )
            if self._depth_capability is not None
            else None
        )
        self._last_depth_frame: DepthFrame | None = None
        self._last_depth_region: DepthRegion | None = None
        self._depth_region_tolerance = DEFAULT_DEPTH_TOLERANCE
        # Session-only provenance for Depth Assist guidance (no schema field).
        self._depth_guidance_keys: set[tuple[float, float, str]] = set()
        self._depth_bbox_owned = False
        self._last_depth_guidance: DepthGuidanceProposal | None = None
        self._one_click_pending: OneClickProposalRequest | None = None
        self._one_click_display_frame: int | None = None
        self._last_one_click_status: str = ONE_CLICK_STATUS_READY
        self._last_one_click_stage: str = ONE_CLICK_STAGE_IDLE
        self._last_one_click_failure_reason: str | None = None
        self._last_hypothesis_start_error: str | None = None
        self._selection_extend_active = False
        self._recovery_notice_path: Path | None = None
        self._auxiliary_jobs: list[ProcessingJobService] = []

    def create_auxiliary_jobs(self) -> ProcessingJobService:
        """Keep dialog-owned network workers alive until app shutdown has drained them."""
        service = ProcessingJobService()
        self._auxiliary_jobs.append(service)
        return service

    def release_auxiliary_jobs(self, service: ProcessingJobService) -> bool:
        if not service.shutdown(timeout_ms=0):
            return False
        if service in self._auxiliary_jobs:
            self._auxiliary_jobs.remove(service)
        return True

    def shutdown(self, *, timeout_ms: int = DEFAULT_SHUTDOWN_TIMEOUT_MS) -> bool:
        """Cancel active processing and wait briefly for the worker pool to drain.

        Returns True when no job remains active. Returns False on timeout
        (caller should keep the UI open / retry). Idempotent.
        """
        for service in tuple(self._auxiliary_jobs):
            if not service.shutdown(timeout_ms=timeout_ms):
                return False
        self._auxiliary_jobs.clear()
        finished = self._jobs.shutdown(timeout_ms=timeout_ms)
        if not finished:
            return False
        decoders = [self._frame_decoder, *self._retired_decoders]
        results = [decoder.shutdown(timeout_ms=timeout_ms) for decoder in decoders]
        if not all(results):
            if self._retired_decoders:
                self._retired_decoder_reap_timer.start()
            return False
        self._retired_decoder_reap_timer.stop()
        for decoder in decoders:
            decoder.clear()
        self._retired_decoders.clear()
        self._release_alpha_engine()
        closer = getattr(self._skeleton_detection, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001 - shutdown must reach package release
                logger.warning(
                    "Skeleton detection cleanup failed during shutdown.",
                    exc_info=True,
                )
        if self._package_lease is not None:
            if not self._package_lease.release():
                return False
            self._package_lease = None
        return True

    @property
    def project(self) -> Project | None:
        return self._project

    @property
    def package_path(self) -> Path | None:
        return self._package_path

    @property
    def is_shutting_down(self) -> bool:
        return self._jobs.is_shutting_down

    @property
    def recovery_journal_path(self) -> Path | None:
        """Return the unresolved journal for the active package, if present."""
        if self._package_path is None or not self._store.has_recovery(self._package_path):
            return None
        return self._store.recovery_path(self._package_path)

    @property
    def last_resolved_color_settings(self) -> ResolvedColorSettings | None:
        return self._last_resolved_color_settings

    @property
    def last_render_color_policy(self) -> str | None:
        return self._last_render_color_policy

    def record_resolved_color_settings(
        self,
        resolved: ResolvedColorSettings | None,
    ) -> None:
        """Remember the last Color Settings resolve result (no schema mutation)."""
        self._last_resolved_color_settings = resolved

    @property
    def color_pipeline_diagnostics(self) -> ColorPipelineDiagnostics:
        """Safe Viewer Color Pipeline snapshot (ok with no project / shot)."""
        try:
            shot = self.active_shot
        except Exception:
            shot = None
        media_path: str | None = None
        shot_name: str | None = None
        active_frame: int | None = None
        if shot is not None:
            shot_name = getattr(shot, "name", None)
            media = getattr(shot, "media", None)
            source = getattr(media, "source_path", None) if media is not None else None
            if source is not None:
                media_path = str(source)
            if self._preview_frame_number is not None:
                active_frame = int(self._preview_frame_number)
            else:
                master = getattr(shot, "master_frame", None)
                if master is not None:
                    active_frame = int(master)
        policy = self._last_render_color_policy
        if policy is None and shot is not None and self._package_path is not None:
            policy = self._peek_last_render_color_policy(shot)
        try:
            pipeline = self._frame_decoder.pipeline
        except Exception:
            pipeline = None
        return build_color_pipeline_diagnostics(
            pipeline=pipeline,
            transform_diagnostics=self.display_transform_diagnostics,
            transform_identity=(None if pipeline is None else pipeline.transform_identity),
            resolved=self._last_resolved_color_settings,
            media_path=media_path,
            shot_name=shot_name,
            active_frame=active_frame,
            last_render_color_policy=policy,
            active_policy="preview",
            working_settings=(None if pipeline is None else pipeline.working_space_settings),
            working_cache_stats=(None if pipeline is None else pipeline.working_cache_stats),
        )

    def inspect_pixel(
        self,
        path: Path,
        frame_number: int,
        x: int,
        y: int,
        *,
        allow_decode: bool = True,
    ) -> PixelInspection:
        """Thin wrapper: PREVIEW / SOURCE / SCENE sample at image coordinates."""
        return inspect_pixel(
            self._frame_decoder,
            path,
            frame_number,
            x,
            y,
            allow_decode=allow_decode,
        )

    def get_frame_histogram(
        self,
        *,
        policy: ProcessingColorPolicy,
        allow_decode: bool = True,
    ) -> FrameHistogram | None:
        """Read-only histogram for the active shot / current preview frame."""
        shot = self.active_shot
        if shot is None or shot.media is None or shot.media.source_path is None:
            return None
        frame_number = (
            int(self._preview_frame_number)
            if self._preview_frame_number is not None
            else int(shot.master_frame)
        )
        return get_frame_histogram_for_decoder(
            self._frame_decoder,
            Path(shot.media.source_path),
            frame_number,
            policy,
            allow_decode=allow_decode,
        )

    def get_false_color_frame(
        self,
        *,
        mode: FalseColorMode,
        opacity: float = 1.0,
        allow_decode: bool = True,
    ) -> tuple[NDArray[np.uint8] | None, str | None]:
        """Viewer-only false-color RGB for the active shot / preview frame."""
        shot = self.active_shot
        if shot is None or shot.media is None or shot.media.source_path is None:
            return None, "No media"
        frame_number = (
            int(self._preview_frame_number)
            if self._preview_frame_number is not None
            else int(shot.master_frame)
        )
        return get_false_color_frame_for_decoder(
            self._frame_decoder,
            Path(shot.media.source_path),
            frame_number,
            mode=mode,
            opacity=opacity,
            allow_decode=allow_decode,
        )

    def _peek_last_render_color_policy(self, shot: Shot) -> str | None:
        if not shot.smart_layers or self._package_path is None:
            return None
        renders = shot.smart_layers[0].renders
        if not renders:
            return None
        try:
            meta = load_render_color_metadata(self._package_path, renders[-1])
        except Exception:
            return None
        if not meta:
            return None
        value = meta.get("color_policy")
        return str(value) if value is not None else None

    @property
    def display_transform_diagnostics(self) -> DisplayTransformDiagnostics | None:
        """Effective display-transform diagnostics for the active override.

        Policy:
        - Injected transform with a ``diagnostics`` attribute → that value.
        - Injected transform without diagnostics → None.
        - No override (``None``) → LegacyDisplayTransform defaults (sequence default).
        """
        transform = self._display_transform
        if transform is None:
            return LegacyDisplayTransform().diagnostics
        return getattr(transform, "diagnostics", None)

    def set_display_transform(
        self,
        display_transform: DisplayTransformProtocol | None,
    ) -> None:
        """Update color transform; keep EXR raw cache, invalidate previews, re-request."""
        if self._jobs.is_running:
            self.error_occurred.emit(
                "Wait for processing to finish before changing the display transform."
            )
            return
        self._display_transform = display_transform
        reader = self._media_reader
        if hasattr(reader, "display_transform"):
            try:
                cast(_DisplayTransformAwareReader, reader).display_transform = display_transform
            except Exception:
                pass
        self._frame_decoder.set_display_transform(display_transform)

        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            return

        if shot.media.link_state != MediaLinkState.LINKED:
            return

        frames: list[int] = []
        if self._preview_frame_number is not None:
            frames.append(self._preview_frame_number)
        if shot.master_frame not in frames:
            frames.append(shot.master_frame)
        for frame_number in frames:
            self.request_frame(frame_number, clear_depth_region=False)

    def set_working_space_settings(
        self,
        settings: WorkingSpaceSettings | None,
    ) -> None:
        """Runtime opt-in working space; keep raw/SOURCE; clear working+preview."""
        if self._jobs.is_running:
            self.error_occurred.emit(
                "Wait for processing to finish before changing the working space."
            )
            return
        self._frame_decoder.set_working_space_settings(settings)

        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            return
        if shot.media.link_state != MediaLinkState.LINKED:
            return

        frames: list[int] = []
        if self._preview_frame_number is not None:
            frames.append(self._preview_frame_number)
        if shot.master_frame not in frames:
            frames.append(shot.master_frame)
        for frame_number in frames:
            self.request_frame(frame_number, clear_depth_region=False)

    def set_sam_processing_profile(
        self,
        profile: SamProcessingProfile | None,
    ) -> None:
        """Runtime-only SAM SOURCE profile (default v1). Not saved to project.

        Does not clear frame caches — v1/v2 SOURCE identities remain separate.
        Safe with no active shot / project.
        """
        self._sam_processing_profile = profile or SamProcessingProfile()

    @property
    def sam_processing_profile(self) -> SamProcessingProfile:
        return self._sam_processing_profile

    @property
    def last_sam_input_diagnostics(self) -> ProcessingInputDiagnostics | None:
        return self._last_sam_input_diagnostics

    @property
    def last_depth_frame(self) -> DepthFrame | None:
        return self._last_depth_frame

    @property
    def one_click_request(self) -> OneClickProposalRequest | None:
        return self._one_click_pending

    @property
    def one_click_in_progress(self) -> bool:
        return self._one_click_pending is not None

    @property
    def last_one_click_status(self) -> str:
        return self._last_one_click_status

    @property
    def last_one_click_stage(self) -> str:
        return self._last_one_click_stage

    @property
    def last_one_click_failure_reason(self) -> str | None:
        return self._last_one_click_failure_reason

    @property
    def selection_extend_active(self) -> bool:
        return self._selection_extend_active

    @property
    def depth_capability(self) -> DepthAnalysisCapability | None:
        return self._depth_capability

    def depth_backend_diagnostics(self) -> object:
        """Session diagnostics for Depth Assist (no schema mutation)."""
        return depth_backend_diagnostics(self._depth_capability)

    def is_depth_backend_available(self) -> bool:
        return self._depth_capability is not None

    @property
    def last_depth_region(self) -> DepthRegion | None:
        return self._last_depth_region

    @property
    def depth_region_tolerance(self) -> float:
        return float(self._depth_region_tolerance)

    def set_depth_region_tolerance(self, tolerance: float) -> None:
        """Session-only UI tolerance in [0, 1] (not raw depth units)."""
        self._depth_region_tolerance = float(np.clip(tolerance, 0.0, 1.0))

    def depth_visualization_grayscale(
        self,
        *,
        near_white: bool = True,
    ) -> NDArray[np.uint8] | None:
        """Viewer-only remap of ``last_depth_frame``; None when unavailable."""
        frame = self._last_depth_frame
        if frame is None:
            return None
        return depth_to_grayscale(frame, near_white=near_white)

    def select_depth_region(
        self,
        *,
        x: int,
        y: int,
        tolerance: float | None = None,
    ) -> DepthRegion | None:
        """Create a Depth Region candidate from a click seed (no SAM)."""
        frame = self._last_depth_frame
        if frame is None:
            self.error_occurred.emit("Analyze Scene before picking a Depth Region.")
            return None
        tol = (
            float(self._depth_region_tolerance)
            if tolerance is None
            else float(np.clip(tolerance, 0.0, 1.0))
        )
        if tolerance is not None:
            self._depth_region_tolerance = tol
        previous = self._last_depth_region
        region = extract_depth_region(
            frame,
            seed_x=int(x),
            seed_y=int(y),
            tolerance=tol,
        )
        # Compare only when retuning the same seed (typical tolerance scrub).
        region = annotate_tolerance_cliff(region, previous)
        self._last_depth_region = region
        self.depth_region_ready.emit(region)
        return region

    def clear_depth_region(self) -> None:
        if self._last_depth_region is None:
            self.depth_region_cleared.emit()
            return
        self._last_depth_region = None
        self.depth_region_cleared.emit()

    def _clear_depth_region_silent(self) -> None:
        had = self._last_depth_region is not None
        self._last_depth_region = None
        if had:
            self.depth_region_cleared.emit()

    @property
    def last_depth_guidance(self) -> DepthGuidanceProposal | None:
        return self._last_depth_guidance

    @property
    def depth_guidance_point_keys(self) -> frozenset[tuple[float, float, str]]:
        return frozenset(self._depth_guidance_keys)

    @property
    def depth_bbox_owned(self) -> bool:
        return bool(self._depth_bbox_owned)

    def build_depth_guidance(self) -> DepthGuidanceProposal | None:
        """Build a Depth→guidance proposal without mutating ArtistIntent."""
        shot = self.active_shot
        region = self._last_depth_region
        if shot is None or shot.media.source_path is None:
            self.error_occurred.emit("Import media before Assist with Depth.")
            return None
        if self._last_depth_frame is None:
            self.error_occurred.emit("Analyze Scene before Assist with Depth.")
            return None
        if region is None or region.pixel_count <= 0:
            self.error_occurred.emit("Pick a Depth Region before Assist with Depth.")
            return None
        if int(region.frame_number) != int(shot.master_frame):
            self.error_occurred.emit(
                "Depth Region is from a different frame than the Master Frame."
            )
            return None
        if self._last_depth_frame.frame_number != region.frame_number:
            self.error_occurred.emit("Depth Region is stale relative to the Depth Frame.")
            return None
        return build_depth_guidance_proposal(
            region,
            image_width=int(shot.media.width),
            image_height=int(shot.media.height),
            include_negative_points=True,
        )

    def apply_depth_region_as_guidance(self) -> bool:
        """Merge DepthRegion proposal into Artist Guidance (does not run SAM)."""
        proposal = self.build_depth_guidance()
        if proposal is None:
            return False
        if not proposal.positive_points and proposal.bounding_region is None:
            message = proposal.warning or "Depth Assist produced no usable guidance."
            self.error_occurred.emit(message)
            return False

        shot = self.active_shot
        if shot is None:
            return False
        if shot.smart_layers:
            intent = shot.smart_layers[0].artist_intent
            existing_points = list(intent.points)
            existing_bbox = intent.bounding_region
            skeleton = intent.skeleton_guidance
        else:
            existing_points = []
            existing_bbox = None
            skeleton = None

        merged_points, new_keys = merge_depth_guidance_into_points(
            existing_points,
            proposal,
            previous_depth_keys=self._depth_guidance_keys,
        )
        merged_bbox: BoundingRegion | None
        if existing_bbox is not None and not self._depth_bbox_owned:
            merged_bbox = existing_bbox
            owns_bbox = False
        elif proposal.bounding_region is not None:
            merged_bbox = proposal.bounding_region
            owns_bbox = True
        else:
            merged_bbox = None if self._depth_bbox_owned else existing_bbox
            owns_bbox = False

        layer = self.update_artist_guidance(
            merged_points,
            merged_bbox,
            skeleton,
            sync_depth_provenance=False,
        )
        if layer is None:
            retained_shot = self.active_shot
            if retained_shot is not None and retained_shot.smart_layers:
                retained_intent = retained_shot.smart_layers[0].artist_intent
                if (
                    retained_intent.points == merged_points
                    and retained_intent.bounding_region == merged_bbox
                ):
                    # A recovery journal can own this mutation even when the
                    # package swap failed. Keep session provenance aligned
                    # with the retained in-memory recovery state.
                    self._depth_guidance_keys = new_keys
                    self._depth_bbox_owned = owns_bbox
                    self._last_depth_guidance = proposal
            return False
        self._depth_guidance_keys = new_keys
        self._depth_bbox_owned = owns_bbox
        self._last_depth_guidance = proposal
        self.depth_guidance_applied.emit(proposal)
        return True

    def clear_depth_assist_guidance(self) -> bool:
        """Remove Depth-generated guidance only; preserve manual points/bbox."""
        shot = self.active_shot
        if shot is None:
            self.error_occurred.emit("No active shot.")
            return False
        if shot.smart_layers:
            intent = shot.smart_layers[0].artist_intent
            remaining = [
                point
                for point in intent.points
                if guidance_point_key(point) not in self._depth_guidance_keys
            ]
            bbox = None if self._depth_bbox_owned else intent.bounding_region
            skeleton = intent.skeleton_guidance
        else:
            remaining = []
            bbox = None
            skeleton = None

        if shot.smart_layers or remaining or bbox is not None:
            layer = self.update_artist_guidance(
                remaining,
                bbox,
                skeleton,
                sync_depth_provenance=False,
            )
            if layer is None and shot.smart_layers:
                retained_shot = self.active_shot
                if retained_shot is not None and retained_shot.smart_layers:
                    retained_intent = retained_shot.smart_layers[0].artist_intent
                    if (
                        retained_intent.points == remaining
                        and retained_intent.bounding_region == bbox
                    ):
                        self._depth_guidance_keys = set()
                        self._depth_bbox_owned = False
                        self._last_depth_guidance = None
                return False
        self._depth_guidance_keys = set()
        self._depth_bbox_owned = False
        self._last_depth_guidance = None
        self.depth_guidance_cleared.emit()
        return True

    def _sync_depth_guidance_ownership(
        self,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> None:
        """Prune session provenance and its UI proposal after manual edits."""
        surviving = {
            guidance_point_key(point)
            for point in points
            if guidance_point_key(point) in self._depth_guidance_keys
        }
        self._depth_guidance_keys = surviving
        shot = self.active_shot
        previous_bbox = (
            shot.smart_layers[0].artist_intent.bounding_region
            if shot is not None and shot.smart_layers
            else None
        )
        if self._depth_bbox_owned and bounding_region != previous_bbox:
            self._depth_bbox_owned = False

        self._refresh_depth_guidance_proposal(points, bounding_region)

    def _refresh_depth_guidance_proposal(
        self,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> None:
        """Align the session-only Depth Assist summary with owned guidance."""
        owned_points = tuple(
            point for point in points if guidance_point_key(point) in self._depth_guidance_keys
        )
        if not owned_points and not self._depth_bbox_owned:
            self._last_depth_guidance = None
        elif self._last_depth_guidance is not None:
            self._last_depth_guidance = replace(
                self._last_depth_guidance,
                positive_points=tuple(
                    point for point in owned_points if point.polarity == "positive"
                ),
                negative_points=tuple(
                    point for point in owned_points if point.polarity == "negative"
                ),
                bounding_region=bounding_region if self._depth_bbox_owned else None,
            )

    @property
    def depth_cache_stats(self) -> FrameCacheStats | None:
        if self._depth_service is None and self._depth_capability is None:
            return None
        return self._depth_cache.stats()

    def start_depth_analysis(self, frame_number: int | None = None) -> bool:
        """Analyze one SOURCE frame into a DepthFrame (async). Depth is not a matte."""
        if self._depth_service is None or self._depth_capability is None:
            diagnostics = depth_backend_diagnostics(None)
            message = diagnostics.last_error or "Depth analysis is unavailable."
            self.error_occurred.emit(message)
            self.depth_analysis_failed.emit(message)
            return False
        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            message = "Import media before analyzing depth."
            self.error_occurred.emit(message)
            self.depth_analysis_failed.emit(message)
            return False
        if shot.media.link_state != MediaLinkState.LINKED:
            message = "Relink source media before analyzing depth."
            self.error_occurred.emit(message)
            self.depth_analysis_failed.emit(message)
            return False

        # Snapshot analyze target immediately so scrubbing cannot retarget the job.
        if frame_number is None:
            if self._preview_frame_number is not None:
                target_frame = int(self._preview_frame_number)
            else:
                target_frame = int(shot.master_frame)
        else:
            target_frame = int(frame_number)

        if target_frame < shot.range_start or target_frame > shot.range_end:
            message = "Depth analysis frame is outside the Shot Range."
            self.error_occurred.emit(message)
            self.depth_analysis_failed.emit(message)
            return False

        media_path = Path(shot.media.source_path)
        media_fingerprint = str(shot.media.fingerprint)
        shot_id = shot.id
        service = self._depth_service

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            report(0, 3, f"Analyzing depth · frame {target_frame}")
            try:
                depth_frame = service.analyze(
                    media_path=media_path,
                    media_fingerprint=media_fingerprint,
                    frame_number=target_frame,
                    should_cancel=cancel_event.is_set,
                )
            except DepthAnalysisCancelled:
                cancel_event.set()
                return None
            except DepthAnalysisError:
                if cancel_event.is_set():
                    return None
                raise
            report(3, 3, "Depth analysis ready")
            if cancel_event.is_set():
                return None
            return DepthAnalysisJobOutput(
                shot_id=shot_id,
                frame_number=target_frame,
                media_fingerprint=media_fingerprint,
                depth_frame=depth_frame,
            )

        if not self._jobs.start("depth_analysis", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        self.depth_analysis_started.emit(target_frame)
        return True

    def cancel_depth_analysis(self) -> bool:
        """Cancel a running depth analysis job (or the active processing job)."""
        return self._jobs.cancel()

    def lookup_cached_depth_frame(self, frame_number: int) -> DepthFrame | None:
        """Return a cached DepthFrame for ``frame_number`` without running inference."""
        shot = self.active_shot
        if shot is None:
            return None
        fingerprint = str(shot.media.fingerprint)
        target = int(frame_number)
        last = self._last_depth_frame
        if (
            last is not None
            and int(last.frame_number) == target
            and str(last.media_fingerprint) == fingerprint
        ):
            return last
        if self._depth_service is None:
            return None
        key = self._depth_service.cache_key(
            media_fingerprint=fingerprint,
            frame_number=target,
        )
        return self._depth_cache.get(key)

    def consume_one_click_display_frame(self) -> int | None:
        """Return (and clear) the snapshot frame for one-click hypothesis display."""
        frame = self._one_click_display_frame
        self._one_click_display_frame = None
        return frame

    def start_one_click_proposal(self, seed_x: int, seed_y: int) -> bool:
        """Snapshot click frame/seed and orchestrate depth → region → guidance → SAM."""
        if (
            self._one_click_pending is not None
            or self._selection_extend_active
            or self._jobs.is_running
        ):
            self._set_one_click_status(ONE_CLICK_STATUS_IN_PROGRESS)
            return False
        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            self._fail_one_click("No valid guidance generated", force=True)
            return False
        if self._preview_frame_number is not None:
            frame_number = int(self._preview_frame_number)
        else:
            frame_number = int(shot.master_frame)
        width = int(shot.media.width)
        height = int(shot.media.height)
        x = int(seed_x)
        y = int(seed_y)
        if x < 0 or y < 0 or x >= width or y >= height:
            self._set_one_click_status(ONE_CLICK_STATUS_INVALID)
            return False
        if frame_number != int(shot.master_frame):
            self._set_one_click_status(
                "One-Click Object Proposal uses the Master Frame — use manual guidance."
            )
            return False

        request = OneClickProposalRequest(
            frame_number=frame_number,
            seed_x=x,
            seed_y=y,
            started_at=perf_counter(),
            used_depth_cache=False,
        )
        self._one_click_pending = request
        self._one_click_display_frame = None
        self._last_one_click_failure_reason = None
        self._last_one_click_stage = ONE_CLICK_STAGE_CLICK_RECEIVED
        logger.info("Object Select click received at (%s, %s) frame=%s", x, y, frame_number)
        cached = self.lookup_cached_depth_frame(frame_number)
        if cached is not None:
            self._one_click_pending = replace(request, used_depth_cache=True)
            self._set_one_click_status(ONE_CLICK_STATUS_BUILDING_REGION)
            return self._run_one_click_after_depth(cached)

        if self._depth_service is None or self._depth_capability is None:
            self._fail_one_click("Depth analysis failed")
            return False
        self._set_one_click_status(ONE_CLICK_STATUS_ANALYZING_DEPTH)
        started = self.start_depth_analysis(frame_number)
        if not started:
            self._fail_one_click(
                self._last_hypothesis_start_error or "Another job is already running"
            )
            return False
        return True

    def extend_one_click_selection(self, seed_x: int, seed_y: int) -> bool:
        """Add a positive Include point and regenerate SAM. Does not rebuild DepthRegion."""
        if (
            self._one_click_pending is not None
            or self._selection_extend_active
            or self._jobs.is_running
        ):
            self._set_one_click_status(ONE_CLICK_STATUS_IN_PROGRESS)
            return False
        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            self._fail_one_click("No valid guidance generated", force=True)
            return False
        if self._preview_frame_number not in (None, shot.master_frame):
            self._fail_one_click(
                "Go to the Master Frame before extending the object selection", force=True
            )
            return False
        width = int(shot.media.width)
        height = int(shot.media.height)
        x = int(seed_x)
        y = int(seed_y)
        if x < 0 or y < 0 or x >= width or y >= height:
            self._fail_one_click("No valid guidance generated", force=True)
            return False
        extra = GuidancePoint(
            x=(x + 0.5) / float(width),
            y=(y + 0.5) / float(height),
            polarity="positive",
        )
        if shot.smart_layers:
            intent = shot.smart_layers[0].artist_intent
            points, bbox = extend_depth_guidance(
                list(intent.points),
                intent.bounding_region,
                extra,
                depth_keys=self._depth_guidance_keys,
                depth_bbox_owned=self._depth_bbox_owned,
            )
            skeleton = intent.skeleton_guidance
        else:
            points = [extra]
            bbox = None
            skeleton = None
        layer = self.update_artist_guidance(points, bbox, skeleton, sync_depth_provenance=False)
        if layer is None:
            self._fail_one_click("No valid guidance generated", force=True)
            return False
        depth_provenance_before = (
            set(self._depth_guidance_keys),
            self._depth_bbox_owned,
            self._last_depth_guidance,
        )
        self._depth_guidance_keys.intersection_update(guidance_point_key(p) for p in points)
        self._refresh_depth_guidance_proposal(points, bbox)
        depth_provenance_after = (
            set(self._depth_guidance_keys),
            self._depth_bbox_owned,
            self._last_depth_guidance,
        )
        if depth_provenance_after != depth_provenance_before:
            if self._last_depth_guidance is None:
                self.depth_guidance_cleared.emit()
            else:
                self.depth_guidance_applied.emit(self._last_depth_guidance)
        self._selection_extend_active = True
        self._last_one_click_failure_reason = None
        self._last_one_click_stage = ONE_CLICK_STAGE_GENERATING_HYPOTHESIS
        logger.info(
            "Object Select shift-click added positive point at (%s, %s); points=%s",
            x,
            y,
            len(points),
        )
        self._set_one_click_status(ONE_CLICK_STATUS_GENERATING_HYPOTHESIS)
        if not self._start_one_click_hypothesis():
            return False
        return True

    def cancel_one_click_proposal(self) -> bool:
        """Cancel in-flight one-click (reuses the active job cancel when possible)."""
        if self._one_click_pending is None and not self._selection_extend_active:
            return False
        if self._jobs.is_running:
            return self._jobs.cancel()
        self._clear_one_click_pending(status=ONE_CLICK_STATUS_CANCELLED)
        return True

    def _set_one_click_status(self, status: str) -> None:
        self._last_one_click_status = str(status)
        stage = _STATUS_TO_ONE_CLICK_STAGE.get(self._last_one_click_status)
        if stage is not None:
            self._last_one_click_stage = stage
        self.one_click_status_changed.emit(self._last_one_click_status)

    def _clear_one_click_pending(self, *, status: str | None = None) -> None:
        self._one_click_pending = None
        self._selection_extend_active = False
        if status is not None:
            self._set_one_click_status(status)

    def _fail_one_click(self, reason: str | None = None, *, force: bool = False) -> None:
        if reason:
            logger.error(
                "Object proposal failed (stage=%s): %s",
                self._last_one_click_stage,
                reason,
            )
            self._last_one_click_failure_reason = sanitize_one_click_failure(reason)
        elif self._last_one_click_failure_reason is None:
            self._last_one_click_failure_reason = "Unknown error"
        in_flight = self._one_click_pending is not None or self._selection_extend_active or force
        if not in_flight and self._last_one_click_status == ONE_CLICK_STATUS_FAILED:
            return
        if not in_flight and not force:
            return
        self._one_click_pending = None
        self._selection_extend_active = False
        self._last_one_click_stage = ONE_CLICK_STAGE_FAILED
        self._set_one_click_status(ONE_CLICK_STATUS_FAILED)

    def _start_one_click_hypothesis(self) -> bool:
        if self._jobs.is_running:
            logger.warning(
                "SAM hypothesis start deferred because another job is still marked running"
            )
            QTimer.singleShot(0, self._deferred_start_one_click_hypothesis)
            return True
        started = self.start_hypothesis()
        if started:
            return True
        reason = self._last_hypothesis_start_error or "Segmentation request failed"
        if "already running" in reason.casefold():
            logger.warning("SAM hypothesis start retry scheduled: %s", reason)
            QTimer.singleShot(0, self._deferred_start_one_click_hypothesis)
            return True
        self._fail_one_click(reason)
        return False

    def _deferred_start_one_click_hypothesis(self) -> None:
        if self._one_click_pending is None and not self._selection_extend_active:
            return
        if self._jobs.is_running:
            logger.error("SAM hypothesis could not start; processing job still running")
            self._fail_one_click("Another job is already running")
            return
        if self.start_hypothesis():
            return
        self._fail_one_click(self._last_hypothesis_start_error or "Segmentation request failed")

    def _run_one_click_after_depth(self, depth_frame: DepthFrame) -> bool:
        request = self._one_click_pending
        if request is None:
            return False
        if int(depth_frame.frame_number) != int(request.frame_number):
            self._fail_one_click("No valid guidance generated")
            return False
        preview = self._preview_frame_number
        if preview is not None and int(preview) != int(request.frame_number):
            self._clear_one_click_pending(
                status=f"Proposal completed for frame {request.frame_number}"
            )
            return False
        self._last_depth_frame = depth_frame
        self._set_one_click_status(ONE_CLICK_STATUS_BUILDING_REGION)
        region = self.select_depth_region(x=request.seed_x, y=request.seed_y)
        if region is None or region.pixel_count <= 0:
            self._fail_one_click("No valid guidance generated")
            return False
        self._set_one_click_status(ONE_CLICK_STATUS_PREPARING_GUIDANCE)
        if not self.apply_depth_region_as_guidance():
            self._fail_one_click("No valid guidance generated")
            return False
        proposal = self._last_depth_guidance
        shot = self.active_shot
        intent = shot.smart_layers[0].artist_intent if shot and shot.smart_layers else None
        positives = 0
        if intent is not None:
            positives = sum(point.polarity == "positive" for point in intent.points)
        logger.info(
            "One-click guidance ready: region_pixels=%s positive_points=%s bbox=%s sam=%s",
            region.pixel_count,
            positives if intent is not None else None,
            None if proposal is None else proposal.bounding_region is not None,
            type(self._segmentation).__name__,
        )
        if intent is not None and not intent.points and intent.bounding_region is None:
            self._fail_one_click("No valid guidance generated")
            return False
        self._set_one_click_status(ONE_CLICK_STATUS_GENERATING_HYPOTHESIS)
        return self._start_one_click_hypothesis()

    def _depth_service_for_decoder(
        self,
        decoder: FrameDecodeService,
    ) -> DepthAnalysisService | None:
        if self._depth_capability is None:
            return None
        return DepthAnalysisService(
            frame_decoder=decoder,
            capability=self._depth_capability,
            cache=self._depth_cache,
        )

    def _rebind_depth_service(self) -> None:
        self._depth_service = self._depth_service_for_decoder(self._frame_decoder)

    def _reset_depth_ephemeral(self) -> None:
        self._depth_cache.clear()
        self._last_depth_frame = None
        self._clear_depth_region_silent()
        self._one_click_pending = None
        self._one_click_display_frame = None
        self._selection_extend_active = False
        # These values describe ownership for the current runtime session only.
        # Resetting them while switching media/projects must never trigger a
        # nested project save or mutate persisted Artist Guidance.
        self._depth_guidance_keys.clear()
        self._depth_bbox_owned = False
        self._last_depth_guidance = None

    def _reset_depth_ephemeral_after_master_change(
        self,
        *,
        had_depth_guidance: bool,
    ) -> None:
        """Make preserved guidance manual after its source master frame changes."""
        self._reset_depth_ephemeral()
        if had_depth_guidance:
            self.depth_guidance_cleared.emit()

    def _remove_depth_owned_guidance_from_model(self) -> None:
        """Stage removal of session-owned Depth guidance without saving."""
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return
        layer = shot.smart_layers[0]
        intent = layer.artist_intent
        remaining = [
            point
            for point in intent.points
            if guidance_point_key(point) not in self._depth_guidance_keys
        ]
        bounding_region = None if self._depth_bbox_owned else intent.bounding_region
        if remaining == intent.points and bounding_region == intent.bounding_region:
            return
        updated_intent = ArtistIntent(
            master_frame=intent.master_frame,
            points=remaining,
            bounding_region=bounding_region,
            skeleton_guidance=intent.skeleton_guidance.model_copy(deep=True),
        )
        updated_layer = layer.model_copy(update={"artist_intent": updated_intent}, deep=True)
        shot.smart_layers[0] = SmartLayer.model_validate(updated_layer.model_dump())

    def _reject_state_switch_while_processing(self, action: str) -> bool:
        if not self._jobs.is_running:
            return False
        self.error_occurred.emit(
            f"Wait for the active processing job to finish or cancel it before {action}."
        )
        return True

    def create_project(self, name: str, parent_directory: Path) -> Project | None:
        if self._reject_state_switch_while_processing("creating a project"):
            return None
        clean_name = name.strip()
        if not clean_name:
            self.error_occurred.emit("Project name is required.")
            return None

        project = Project(name=clean_name)
        package_path = (parent_directory / project.package_name).resolve()
        if package_path.exists():
            self.error_occurred.emit(f"A project already exists at {package_path}.")
            return None

        candidate_lease: ProjectPackageLease | None = None
        acquired_candidate = False
        try:
            candidate_lease, acquired_candidate = self._lease_for_package(package_path)
            # Re-check after acquiring the stable sibling lock so two creators
            # cannot both pass the optimistic existence check.
            if package_path.exists():
                raise ProjectStoreError(f"A project already exists at {package_path}.")
            self._store.save(
                project,
                package_path,
                lease=candidate_lease,
                recovery_policy=RecoveryJournalPolicy.REQUIRE_ABSENT,
            )
        except (ProjectPackageLeaseError, ProjectStoreError) as exc:
            if acquired_candidate and candidate_lease is not None:
                candidate_lease.release()
            self.error_occurred.emit(str(exc))
            return None

        previous_lease = self._package_lease
        if (
            previous_lease is not None
            and previous_lease is not candidate_lease
            and not previous_lease.release()
        ):
            if candidate_lease is not None:
                candidate_lease.release()
            self.error_occurred.emit("Could not release the previously open project package.")
            return None
        self._project = project
        self._package_path = package_path
        self._pending_alpha_recipe = AlphaExtractionRecipe()
        self._release_alpha_engine()
        self._package_lease = candidate_lease
        self._package_source_durability_confirmed = True
        self._recovery_notice_path = None
        self._preview_frame_number = None
        self._last_render_color_policy = None
        self._frame_decoder.clear()
        self._reset_depth_ephemeral()
        self.project_changed.emit(project)
        return project

    @property
    def active_shot(self) -> Shot | None:
        if self._project and self._project.sequences and self._project.sequences[0].shots:
            return self._project.sequences[0].shots[0]
        return None

    def _activate_media_reader(self, reader: MediaReader) -> None:
        if self._display_transform is not None and hasattr(reader, "display_transform"):
            cast(_DisplayTransformAwareReader, reader).display_transform = self._display_transform
        new_decoder = FrameDecodeService(
            reader,
            display_transform=self._display_transform,
        )
        try:
            new_decoder.frame_ready.connect(self.frame_ready)
            new_decoder.error_occurred.connect(self.error_occurred)
            new_depth_service = self._depth_service_for_decoder(new_decoder)
        except Exception:
            new_decoder.shutdown(timeout_ms=0)
            raise

        previous_decoder = self._frame_decoder
        self._media_reader = reader
        self._frame_decoder = new_decoder
        self._depth_service = new_depth_service
        try:
            previous_decoder.frame_ready.disconnect(self.frame_ready)
            previous_decoder.error_occurred.disconnect(self.error_occurred)
        except RuntimeError:
            logger.warning("Previous frame decoder signals were already disconnected.")
        self._retire_frame_decoder(previous_decoder)

    def _retire_frame_decoder(self, decoder: FrameDecodeService) -> None:
        """Release a drained decoder or retain it until its workers finish."""
        if decoder.shutdown(timeout_ms=0):
            decoder.clear()
            return
        if decoder not in self._retired_decoders:
            self._retired_decoders.append(decoder)
        if not self._retired_decoder_reap_timer.isActive():
            self._retired_decoder_reap_timer.start()

    def _reap_retired_decoders(self) -> None:
        """Poll terminal decoder shutdown without blocking the UI thread."""
        retained: list[FrameDecodeService] = []
        for decoder in self._retired_decoders:
            if decoder.shutdown(timeout_ms=0):
                decoder.clear()
            else:
                retained.append(decoder)
        self._retired_decoders[:] = retained
        if not retained:
            self._retired_decoder_reap_timer.stop()

    def _set_media_reader(self, path: Path) -> None:
        reader = self._media_reader
        if not self._media_reader_injected:
            reader = MediaReaderFactory.create(
                path,
                display_transform=self._display_transform,
            )
        self._activate_media_reader(reader)

    def _restore_media_reader(self, reader: MediaReader) -> None:
        """Rebind runtime decoding after a media transaction rolls back."""
        if self._media_reader is not reader:
            self._activate_media_reader(reader)

    def import_media(self, media_path: Path) -> Shot | None:
        if self._reject_state_switch_while_processing("importing media"):
            return None
        if self._project is None or self._package_path is None:
            self.error_occurred.emit("Create or open a project before importing media.")
            return None
        project_before_import = self._project.model_copy(deep=True)
        media_reader_before_import = self._media_reader
        render_color_policy_before_import = self._last_render_color_policy
        try:
            self._set_media_reader(media_path)
            info = self._media_reader.inspect(media_path)
        except (MediaReadError, OSError, ValueError, RuntimeError) as exc:
            self._restore_media_reader(media_reader_before_import)
            self.error_occurred.emit(str(exc))
            return None

        media = MediaReference(
            relative_path=f"media/{info.path.name}",
            source_path=str(info.path),
            fingerprint=info.fingerprint,
            frame_count=info.frame_count,
            frame_rate=info.frame_rate,
            width=info.width,
            height=info.height,
            time_base=info.time_base,
            pixel_format=info.pixel_format,
        )
        end = info.frame_count - 1
        shot = Shot(
            name=info.path.stem,
            media=media,
            range_start=0,
            range_end=end,
            master_frame=end // 2,
        )
        self._project.sequences = [Sequence(name="Sequence 1", shots=[shot])]
        self._last_render_color_policy = None
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_import)
            if save_outcome.recovery_committed:
                self._reset_depth_ephemeral()
            else:
                self._last_render_color_policy = render_color_policy_before_import
                self._restore_media_reader(media_reader_before_import)
            self._publish_save_failure(save_outcome)
            return None
        self._reset_depth_ephemeral()
        self.shot_changed.emit(shot)
        self.request_frame(shot.master_frame)
        return shot

    def validate_media_link(self) -> MediaLinkState | None:
        if self._reject_state_switch_while_processing("validating media"):
            return None
        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            return None
        source = Path(shot.media.source_path)
        if not source.exists():
            return self._set_media_link_state(
                MediaLinkState.MISSING,
                "Source media is missing. Relink is required.",
            )

        try:
            self._set_media_reader(source)
            info = self._media_reader.inspect(source)
        except (MediaReadError, OSError, ValueError, RuntimeError) as exc:
            return self._set_media_link_state(MediaLinkState.MISSING, str(exc))
        if compare_media(shot.media, info).requires_review:
            return self._set_media_link_state(
                MediaLinkState.CHANGED,
                "Source media content or interpretation has changed. "
                "Confirm a replacement before processing.",
            )
        return self._set_media_link_state(MediaLinkState.LINKED, "Source media linked.")

    def relink_media(self, media_path: Path, *, accept_changed: bool = False) -> bool:
        if self._reject_state_switch_while_processing("relinking media"):
            return False
        shot = self.active_shot
        if shot is None:
            self.error_occurred.emit("No Shot is available for relinking.")
            return False
        assert self._project is not None
        project_before_relink = self._project.model_copy(deep=True)
        media_reader_before_relink = self._media_reader
        try:
            self._set_media_reader(media_path)
            info = self._media_reader.inspect(media_path)
        except (MediaReadError, OSError, ValueError, RuntimeError) as exc:
            self._restore_media_reader(media_reader_before_relink)
            self.error_occurred.emit(str(exc))
            return False
        change = compare_media(shot.media, info)
        if change.requires_review and not accept_changed:
            self._set_media_link_state(
                MediaLinkState.CHANGED,
                "Replacement content or interpretation differs from the original. "
                "Explicit confirmation is required.",
            )
            self._restore_media_reader(media_reader_before_relink)
            return False
        if shot.range_end >= info.frame_count:
            self._restore_media_reader(media_reader_before_relink)
            self.error_occurred.emit(
                "Replacement media is shorter than the saved Shot Range and cannot be linked."
            )
            return False

        shot.media.source_path = str(info.path)
        shot.media.relative_path = f"media/{info.path.name}"
        shot.media.fingerprint = info.fingerprint
        shot.media.frame_count = info.frame_count
        shot.media.frame_rate = info.frame_rate
        shot.media.width = info.width
        shot.media.height = info.height
        shot.media.time_base = info.time_base
        shot.media.pixel_format = info.pixel_format
        shot.media.link_state = MediaLinkState.LINKED
        self._remove_depth_owned_guidance_from_model()
        if change.requires_review:
            for layer in shot.smart_layers:
                invalidate_for_media_change(layer)
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_relink)
            if save_outcome.recovery_committed:
                self._reset_depth_ephemeral()
            else:
                self._restore_media_reader(media_reader_before_relink)
            self._publish_save_failure(save_outcome)
            return False
        self._reset_depth_ephemeral()
        if change.requires_review:
            self.last_propagation_diagnostics = None
        message = (
            "Source media changed. Reconfirm the object and validate the new shot."
            if change.requires_review else "Source media relinked."
        )
        self.media_link_state_changed.emit(MediaLinkState.LINKED.value, message)
        self.shot_changed.emit(shot)
        self.request_frame(shot.master_frame)
        return True

    def _set_media_link_state(self, state: MediaLinkState, message: str) -> MediaLinkState:
        shot = self.active_shot
        if shot is not None:
            shot.media.link_state = state
        self.media_link_state_changed.emit(state.value, message)
        return state

    def update_shot_selection(self, range_start: int, range_end: int, master_frame: int) -> bool:
        if self._reject_state_switch_while_processing("updating the Shot Range"):
            return False
        shot = self.active_shot
        if shot is None:
            self.error_occurred.emit("Import media before setting the Shot Range.")
            return False
        assert self._project is not None
        project_before_selection = self._project.model_copy(deep=True)
        diagnostics_before_selection = self.last_propagation_diagnostics
        had_depth_guidance = bool(
            self._depth_guidance_keys
            or self._depth_bbox_owned
            or self._last_depth_guidance is not None
        )
        try:
            updated = shot.model_copy(
                update={
                    "range_start": range_start,
                    "range_end": range_end,
                    "master_frame": master_frame,
                },
                deep=True,
            )
            updated = Shot.model_validate(updated.model_dump())
        except ValueError as exc:
            self.error_occurred.emit(str(exc))
            return False
        master_changed = updated.master_frame != shot.master_frame
        range_changed = (updated.range_start, updated.range_end) != (
            shot.range_start,
            shot.range_end,
        )
        if master_changed:
            for layer in updated.smart_layers:
                invalidate_for_master_change(layer, master_frame=updated.master_frame)
        elif range_changed:
            for layer in updated.smart_layers:
                invalidate_for_range_change(layer, master_frame=updated.master_frame)
        if (updated.range_start, updated.range_end, updated.master_frame) != (
            shot.range_start,
            shot.range_end,
            shot.master_frame,
        ):
            self.last_propagation_diagnostics = None
        self._project.sequences[0].shots[0] = updated
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_selection)
            if save_outcome.recovery_committed:
                if master_changed:
                    self._reset_depth_ephemeral_after_master_change(
                        had_depth_guidance=had_depth_guidance
                    )
            else:
                self.last_propagation_diagnostics = diagnostics_before_selection
            self._publish_save_failure(save_outcome)
            return False
        if master_changed:
            self._reset_depth_ephemeral_after_master_change(had_depth_guidance=had_depth_guidance)
        self.shot_changed.emit(updated)
        return True

    def request_frame(
        self,
        frame_number: int,
        *,
        clear_depth_region: bool = True,
    ) -> bool:
        shot = self.active_shot
        if shot is None or shot.media.source_path is None:
            return False
        if shot.media.link_state != MediaLinkState.LINKED:
            self.error_occurred.emit("Relink source media before requesting frames.")
            return False
        try:
            self._frame_decoder.request(Path(shot.media.source_path), frame_number)
        except (OSError, ValueError) as exc:
            self.error_occurred.emit(str(exc))
            return False
        self._preview_frame_number = frame_number
        if (
            clear_depth_region
            and self._last_depth_region is not None
            and self._last_depth_region.frame_number != int(frame_number)
        ):
            self._clear_depth_region_silent()
        return True

    def update_artist_guidance(
        self,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
        skeleton_guidance: SkeletonGuidance | None = None,
        *,
        sync_depth_provenance: bool = True,
    ) -> SmartLayer | None:
        if self._reject_state_switch_while_processing("updating Artist Guidance"):
            return None
        shot = self.active_shot
        if shot is None:
            self.error_occurred.emit("Import media before adding Artist Guidance.")
            return None
        assert self._project is not None
        project_before_guidance = self._project.model_copy(deep=True)
        depth_provenance_before = (
            set(self._depth_guidance_keys),
            self._depth_bbox_owned,
            self._last_depth_guidance,
        )

        if sync_depth_provenance:
            self._sync_depth_guidance_ownership(points, bounding_region)

        intent = ArtistIntent(
            master_frame=shot.master_frame,
            points=points,
            bounding_region=bounding_region,
            skeleton_guidance=skeleton_guidance or SkeletonGuidance(),
        )
        if shot.smart_layers:
            layer = shot.smart_layers[0].model_copy(update={"artist_intent": intent})
            layer = SmartLayer.model_validate(layer.model_dump())
            shot.smart_layers[0] = layer
        else:
            layer = SmartLayer(
                artist_intent=intent, alpha_extraction_recipe=self._pending_alpha_recipe,
            )
            shot.smart_layers.append(layer)

        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_guidance)
            if not save_outcome.recovery_committed:
                (
                    self._depth_guidance_keys,
                    self._depth_bbox_owned,
                    self._last_depth_guidance,
                ) = depth_provenance_before
            self._publish_save_failure(save_outcome)
            return None
        self.guidance_changed.emit(layer.artist_intent)
        if sync_depth_provenance:
            depth_provenance_after = (
                set(self._depth_guidance_keys),
                self._depth_bbox_owned,
                self._last_depth_guidance,
            )
            if depth_provenance_after != depth_provenance_before:
                if self._last_depth_guidance is None:
                    self.depth_guidance_cleared.emit()
                else:
                    self.depth_guidance_applied.emit(self._last_depth_guidance)
        return layer

    def generate_hypothesis(self) -> FrameResult | None:
        if self._reject_state_switch_while_processing("generating a hypothesis"):
            return None
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self.error_occurred.emit("Add Artist Guidance before generating a hypothesis.")
            return None
        layer = shot.smart_layers[0]
        intent = layer.artist_intent
        if (
            not intent.points
            and not intent.skeleton_guidance.joints
            and intent.bounding_region is None
        ):
            self.error_occurred.emit(
                "At least one point, bone joint, or Bounding Region is required."
            )
            return None

        try:
            result = self._predict_hypothesis(shot, intent)
        except Exception as exc:
            logger.exception("Interactive segmentation failed")
            self.error_occurred.emit(f"Interactive segmentation failed: {exc}")
            return None
        return self._commit_hypothesis(result)

    def start_hypothesis(self) -> bool:
        self._last_hypothesis_start_error = None
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self._last_hypothesis_start_error = (
                "Add Artist Guidance before generating a hypothesis."
            )
            self.error_occurred.emit(self._last_hypothesis_start_error)
            return False
        intent = shot.smart_layers[0].artist_intent.model_copy(deep=True)
        if (
            not intent.points
            and not intent.skeleton_guidance.joints
            and intent.bounding_region is None
        ):
            self._last_hypothesis_start_error = (
                "At least one point, bone joint, or Bounding Region is required."
            )
            self.error_occurred.emit(self._last_hypothesis_start_error)
            return False
        shot_snapshot = shot.model_copy(deep=True)
        logger.info(
            "Starting SAM hypothesis: capability=%s points=%s bbox=%s source=RGB",
            type(self._segmentation).__name__,
            len(intent.points),
            intent.bounding_region is not None,
        )

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            report(0, 2, "Decoding Master Frame")
            if cancel_event.is_set():
                return None
            try:
                result = self._predict_hypothesis(shot_snapshot, intent)
            except Exception:
                logger.exception("SAM hypothesis generation failed")
                raise
            report(1, 2, "SAM 2 hypothesis generated")
            if cancel_event.is_set():
                return None
            report(2, 2, "Preparing hypothesis for artist review")
            return HypothesisJobOutput(shot_snapshot.id, shot_snapshot.master_frame, result)

        if not self._jobs.start("interactive_hypothesis", operation):
            self._last_hypothesis_start_error = "Another processing job is already running."
            if self._one_click_pending is None and not self._selection_extend_active:
                self.error_occurred.emit(self._last_hypothesis_start_error)
            return False
        return True

    def _get_source_processing_frame(
        self,
        path: Path,
        frame_number: int,
    ) -> NDArray[np.uint8]:
        """Stable uint8 RGB for skeleton / propagation (SOURCE v1; no viewer look)."""
        frame = self._frame_decoder.get_processing_frame(
            path,
            frame_number,
            policy=ProcessingColorPolicy.SOURCE,
        )
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            raise TypeError(
                "SOURCE processing frame must be an uint8 ndarray; "
                f"got {type(frame).__name__} dtype={getattr(frame, 'dtype', None)}"
            )
        return frame

    def _get_sam_processing_frame(
        self,
        path: Path,
        frame_number: int,
    ) -> NDArray[np.uint8]:
        """SAM hypothesis/correction input via runtime :class:`SamProcessingProfile`.

        Default profile → SOURCE v1. Opt-in v2 uses ``source_transform_request``.
        Updates :attr:`last_sam_input_diagnostics` (hash/summary only).
        """
        profile = self._sam_processing_profile
        request = profile.to_source_transform_request()
        frame = self._frame_decoder.get_processing_frame(
            path,
            frame_number,
            policy=ProcessingColorPolicy.SOURCE,
            source_transform_request=request,
        )
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            raise TypeError(
                "SAM SOURCE processing frame must be an uint8 ndarray; "
                f"got {type(frame).__name__} dtype={getattr(frame, 'dtype', None)}"
            )

        # Prefer pipeline-reported active version (reflects loud v1 fallback).
        pipeline = getattr(self._frame_decoder, "pipeline", None)
        active_version = profile.source_transform_version
        output_cs = profile.output_color_space
        if pipeline is not None:
            try:
                active_version = pipeline.active_source_transform_version
                output_cs = pipeline.source_output_color_space
            except Exception:
                pass

        self._last_sam_input_diagnostics = build_processing_input_diagnostics(
            consumer="sam",
            image=frame,
            source_transform_version=active_version,
            output_color_space=output_cs,
        )
        return frame

    def compare_sam_source_versions(
        self,
        path: Path,
        frame_number: int,
    ) -> SamSourceComparison:
        """Dev/test helper: fetch SOURCE v1 and v2 inputs and compare SHA/diffs.

        Does not change the active :class:`SamProcessingProfile`. Requires working
        path enabled for v2 (hard error unless resolved).
        """
        resolved = path.expanduser().resolve()
        pipeline = self._frame_decoder.pipeline

        v1_hits_before = pipeline.source_cache_stats.hits
        v1 = self._frame_decoder.get_processing_frame(
            resolved,
            frame_number,
            policy=ProcessingColorPolicy.SOURCE,
            source_transform_request=SourceTransformRequest(
                version=SOURCE_TRANSFORM_VERSION,
            ),
        )
        v1_hits_after = pipeline.source_cache_stats.hits
        if not isinstance(v1, np.ndarray):
            raise TypeError("SOURCE v1 comparison expects uint8 ndarray")

        v2_hits_before = pipeline.source_cache_stats.hits
        v2 = self._frame_decoder.get_processing_frame(
            resolved,
            frame_number,
            policy=ProcessingColorPolicy.SOURCE,
            source_transform_request=SourceTransformRequest(
                version=SOURCE_TRANSFORM_VERSION_V2,
                output_color_space=self._sam_processing_profile.output_color_space,
                allow_fallback_to_v1=False,
            ),
        )
        v2_hits_after = pipeline.source_cache_stats.hits
        if not isinstance(v2, np.ndarray):
            raise TypeError("SOURCE v2 comparison expects uint8 ndarray")

        identical, mean_abs, max_diff = compare_uint8_rgb(v1, v2)
        return SamSourceComparison(
            v1_sha256=uint8_rgb_sha256(v1),
            v2_sha256=uint8_rgb_sha256(v2),
            identical=identical,
            mean_absolute_difference=mean_abs,
            max_difference=max_diff,
            v1_cache_hit=(v1_hits_after > v1_hits_before),
            v2_cache_hit=(v2_hits_after > v2_hits_before),
            v1_shape=tuple(int(x) for x in v1.shape),
            v2_shape=tuple(int(x) for x in v2.shape),
        )

    def _predict_hypothesis(self, shot: Shot, intent: ArtistIntent) -> SegmentationResult:
        if shot.media.source_path is None:
            raise ValueError("Source media is not linked.")
        # Capability implementations are outside the authoritative domain boundary.
        # Give them an isolated prompt graph so an adapter that mutates its inputs
        # cannot alter ArtistIntent, even on the synchronous generation path.
        intent_snapshot = intent.model_copy(deep=True)
        image = self._get_sam_processing_frame(Path(shot.media.source_path), shot.master_frame)
        return self._segmentation.predict(
            frame_number=shot.master_frame,
            image=image,
            width=shot.media.width,
            height=shot.media.height,
            points=[
                *intent_snapshot.points,
                *intent_snapshot.skeleton_guidance.positive_points(),
            ],
            bounding_region=intent_snapshot.bounding_region,
        )

    def _commit_hypothesis(self, result: SegmentationResult) -> FrameResult | None:
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            return None
        layer = shot.smart_layers[0]
        layer_before_hypothesis = layer.model_copy(deep=True)
        created_assets: list[MaterializedProjectAsset] = []
        try:
            asset = materialize_unique_png(
                writer=self._mask_store,
                package_path=self._package_path,
                namespace="masks",
                pixels=result.mask,
                filename_stem=f"hypothesis_{shot.master_frame:06d}",
            )
            created_assets.append(asset)
            evidence = EvidenceRecord(
                source_type="capability",
                frame_number=shot.master_frame,
                payload_reference=asset.reference,
                confidence=result.confidence,
                provenance=result.provenance,
            )
            frame_result = FrameResult(
                frame_number=shot.master_frame,
                direction="master",
                mask_reference=asset.reference,
                confidence=result.confidence,
                evidence_ids=[evidence.id],
                provenance=result.provenance,
            )
            layer.evidence_history.append(evidence)
            layer.frame_results = [
                existing for existing in layer.frame_results if existing.direction != "master"
            ]
            layer.frame_results.append(frame_result)
            mark_hypothesis_candidate(layer, confidence=result.confidence)
        except (MaskStoreError, UnsafePackagePathError, ValueError) as exc:
            shot.smart_layers[0] = layer_before_hypothesis
            discard_uncommitted_assets(created_assets)
            self.error_occurred.emit(str(exc))
            return None
        except Exception:
            shot.smart_layers[0] = layer_before_hypothesis
            discard_uncommitted_assets(created_assets)
            raise
        save_outcome = self._save_current(
            pre_recovery_sync_paths=(asset.reference for asset in created_assets)
        )
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_hypothesis
                discard_uncommitted_assets(created_assets)
            self._fail_one_click("Segmentation request failed")
            self._publish_save_failure(save_outcome)
            return None
        self.hypothesis_ready.emit(shot.master_frame, result.mask, result.confidence)
        self.hypothesis_state_changed.emit("hypothesis")
        if self._one_click_pending is not None:
            self._one_click_display_frame = int(shot.master_frame)
            self._clear_one_click_pending(status=ONE_CLICK_STATUS_READY_FOR_REVIEW)
        elif self._selection_extend_active:
            self._selection_extend_active = False
            self._set_one_click_status(ONE_CLICK_STATUS_READY_FOR_REVIEW)
        return frame_result

    def accept_hypothesis(self) -> bool:
        if self._reject_state_switch_while_processing("accepting a hypothesis"):
            return False
        layer = self._hypothesis_layer()
        if layer is None:
            return False
        shot = self.active_shot
        if shot is None:
            return False
        layer_before_acceptance = layer.model_copy(deep=True)
        frame_result = layer.frame_results[-1]
        confirm_hypothesis(layer, frame_result=frame_result)
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_acceptance
            self._publish_save_failure(save_outcome)
            return False
        self.hypothesis_state_changed.emit("confirmed")
        return True

    def reject_hypothesis(self) -> bool:
        if self._reject_state_switch_while_processing("rejecting a hypothesis"):
            return False
        layer = self._hypothesis_layer()
        if layer is None:
            return False
        shot = self.active_shot
        if shot is None:
            return False
        layer_before_rejection = layer.model_copy(deep=True)
        reject_hypothesis(layer, frame_result=layer.frame_results[-1])
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_rejection
            self._publish_save_failure(save_outcome)
            return False
        self.hypothesis_state_changed.emit("rejected")
        return True

    def propagate_confirmed_identity(self) -> list[FrameResult]:
        if self._reject_state_switch_while_processing("propagating Object Identity"):
            return []
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self.error_occurred.emit("Confirm an Object Hypothesis before propagation.")
            return []
        layer = shot.smart_layers[0]
        reference = layer.object_identity.confirmed_subject_reference
        if (
            layer.object_identity.maturity_state
            not in {MaturityState.CONFIRMED, MaturityState.VALIDATED}
            or reference is None
        ):
            self.error_occurred.emit("Object Identity is not confirmed.")
            return []
        try:
            reference_mask = self._mask_store.load(self._package_path, reference)
        except MaskStoreError as exc:
            self.error_occurred.emit(str(exc))
            return []

        targets = self._propagation_mask_targets(shot)
        self.last_propagation_diagnostics = None
        try:
            correction_masks = self._propagation_correction_masks(layer, self._package_path)
        except MaskStoreError as exc:
            self.error_occurred.emit(str(exc))
            return []
        started = perf_counter()
        frames = self._decode_shot_frames(shot)
        try:
            validate_single_shot_range(frames)
        except ValueError as exc:
            self.error_occurred.emit(str(exc))
            return []
        raw_results = self._propagate_masks(
            master_frame=shot.master_frame,
            target_frames=targets,
            reference_mask=reference,
            reference_mask_data=reference_mask,
            frames=frames,
            correction_masks=correction_masks,
        )
        results, duplicates = self._normalize_propagation_results(shot, raw_results)
        skeleton_results = self._track_skeleton(layer.artist_intent.skeleton_guidance, shot, frames)
        committed = self._commit_propagation(
            results,
            skeleton_results,
            requested_frames=targets,
            duplicate_frames=duplicates,
            duration_seconds=perf_counter() - started,
        )
        return committed if committed is not None else []

    def start_propagation(self) -> bool:
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self.error_occurred.emit("Confirm an Object Hypothesis before propagation.")
            return False
        layer = shot.smart_layers[0]
        reference = layer.object_identity.confirmed_subject_reference
        if (
            layer.object_identity.maturity_state
            not in {MaturityState.CONFIRMED, MaturityState.VALIDATED}
            or reference is None
        ):
            self.error_occurred.emit("Object Identity is not confirmed.")
            return False
        try:
            reference_mask = self._mask_store.load(self._package_path, reference)
        except MaskStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False
        # The worker must never read the live authoritative models. UI actions may
        # replace or mutate them while decoding/model inference is in progress.
        # Completion still uses the controller-wide processing snapshot as the
        # commit guard, while this copy guarantees internally consistent inputs.
        shot_snapshot = shot.model_copy(deep=True)
        layer_snapshot = shot_snapshot.smart_layers[0]
        targets = self._propagation_mask_targets(shot_snapshot)
        self.last_propagation_diagnostics = None
        try:
            correction_masks = self._propagation_correction_masks(
                layer_snapshot, self._package_path
            )
        except MaskStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False

        def operation(
            cancel_event: Event,
            report: ProgressCallback,
        ) -> object:
            if shot_snapshot.media.source_path is None:
                raise ValueError("Source media is not linked.")
            media_path = Path(shot_snapshot.media.source_path)
            frame_numbers = list(range(shot_snapshot.range_start, shot_snapshot.range_end + 1))
            total = len(frame_numbers) + 1
            report(0, total, "Decoding Shot Range")
            started = perf_counter()
            decoded, _stats = decode_frame_range(
                self._frame_decoder,
                self._media_reader,
                media_path,
                shot_snapshot.range_start,
                shot_snapshot.range_end,
                policy=ProcessingColorPolicy.SOURCE,
                should_cancel=cancel_event.is_set,
                report_progress=lambda current, _expected, message: report(current, total, message),
            )
            if cancel_event.is_set():
                return None
            frames = [
                VideoFrame(frame_number=frame_number, image=decoded[frame_number])
                for frame_number in frame_numbers
            ]
            validate_single_shot_range(frames, should_cancel=cancel_event.is_set)
            if cancel_event.is_set():
                return None
            report(len(frame_numbers), total, "Propagating Object Identity in both directions")
            raw_results = self._propagate_masks(
                master_frame=shot_snapshot.master_frame,
                target_frames=targets,
                reference_mask=reference,
                reference_mask_data=reference_mask,
                frames=frames,
                correction_masks=correction_masks,
            )
            results, duplicates = self._normalize_propagation_results(shot_snapshot, raw_results)
            skeleton_results = self._track_skeleton(
                layer_snapshot.artist_intent.skeleton_guidance,
                shot_snapshot,
                frames,
            )
            report(total, total, "Completed bidirectional propagation")
            return PropagationJobOutput(
                tuple(results),
                tuple(skeleton_results),
                requested_frames=tuple(targets),
                duplicate_frames=tuple(duplicates),
                duration_seconds=perf_counter() - started,
            )

        if not self._jobs.start("bidirectional_propagation", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def cancel_processing(self) -> bool:
        return self._jobs.cancel()

    def start_skeleton_retracking(self) -> bool:
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            self.error_occurred.emit("No Smart Layer is available for skeleton retracking.")
            return False
        layer = shot.smart_layers[0]
        if not layer.artist_intent.skeleton_guidance.joints:
            self.error_occurred.emit("Draw a reference skeleton before retracking.")
            return False
        if not layer.skeleton_corrections:
            self.error_occurred.emit("Save at least one pose correction before retracking.")
            return False
        shot_snapshot = shot.model_copy(deep=True)
        layer_snapshot = shot_snapshot.smart_layers[0]

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            frames: list[VideoFrame] = []
            frame_numbers = list(range(shot_snapshot.range_start, shot_snapshot.range_end + 1))
            total = len(frame_numbers) + 1
            if shot_snapshot.media.source_path is None:
                raise ValueError("Source media is not linked.")
            media_path = Path(shot_snapshot.media.source_path)
            for index, frame_number in enumerate(frame_numbers, start=1):
                if cancel_event.is_set():
                    return None
                report(index - 1, total, f"Decoding pose frame {frame_number}")
                frames.append(
                    VideoFrame(
                        frame_number=frame_number,
                        image=self._get_source_processing_frame(media_path, frame_number),
                    )
                )
            report(len(frame_numbers), total, "Retracking from artist pose anchors")
            results = self._track_skeleton(
                layer_snapshot.artist_intent.skeleton_guidance,
                shot_snapshot,
                frames,
            )
            report(total, total, "Completed skeleton-only retracking")
            return SkeletonRetrackingJobOutput(
                shot_id=shot_snapshot.id,
                layer_id=layer_snapshot.id,
                layer_version=layer_snapshot.version,
                results=tuple(results),
            )

        if not self._jobs.start("skeleton_retracking", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def start_skeleton_fusion_detection(self, frame_number: int) -> bool:
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            self.error_occurred.emit("Create Artist Skeleton Guidance before automatic fusion.")
            return False
        layer = shot.smart_layers[0]
        artist_skeleton = layer.artist_intent.skeleton_guidance
        if not artist_skeleton.joints or not artist_skeleton.semantic_joint_map():
            self.error_occurred.emit(
                "Label at least one artist skeleton joint before automatic fusion."
            )
            return False
        if not shot.range_start <= frame_number <= shot.range_end:
            self.error_occurred.emit("Automatic fusion frame is outside the Shot Range.")
            return False
        if shot.media.source_path is None:
            self.error_occurred.emit("Source media is not linked.")
            return False
        shot_id = shot.id
        layer_id = layer.id
        layer_version = layer.version
        media_path = Path(shot.media.source_path)
        artist_snapshot = artist_skeleton.model_copy(deep=True)

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            report(0, 2, f"Decoding fusion frame {frame_number}")
            image = self._get_source_processing_frame(media_path, frame_number)
            if cancel_event.is_set():
                return None
            report(1, 2, "Detecting automatic depth pose")
            result = self._skeleton_detection.detect(
                frame_number=frame_number,
                image=image,
                artist_skeleton=artist_snapshot,
            )
            report(2, 2, "Automatic pose ready for fusion review")
            return SkeletonFusionDetectionJobOutput(
                shot_id=shot_id,
                layer_id=layer_id,
                layer_version=layer_version,
                frame_number=frame_number,
                result=result,
            )

        if not self._jobs.start("skeleton_fusion_detection", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def _decode_shot_frames(
        self,
        shot: Shot,
        *,
        policy: ProcessingColorPolicy = ProcessingColorPolicy.SOURCE,
    ) -> list[VideoFrame]:
        """Decode the shot range for processing (default SOURCE for propagation)."""
        if shot.media.source_path is None:
            raise ValueError("Source media is not linked.")
        media_path = Path(shot.media.source_path)
        decoded, _stats = decode_frame_range(
            self._frame_decoder,
            self._media_reader,
            media_path,
            shot.range_start,
            shot.range_end,
            policy=policy,
        )
        return [
            VideoFrame(frame_number=frame_number, image=decoded[frame_number])
            for frame_number in range(shot.range_start, shot.range_end + 1)
        ]

    @staticmethod
    def _propagation_mask_targets(shot: Shot) -> list[int]:
        """Every frame in the shot range except the accepted master (preserved separately)."""
        return [
            frame_number
            for frame_number in range(shot.range_start, shot.range_end + 1)
            if frame_number != shot.master_frame
        ]

    def _propagation_correction_masks(
        self, layer: SmartLayer, package_path: Path
    ) -> dict[int, NDArray[np.uint8]]:
        if not isinstance(self._propagation, CorrectionAwareTemporalPropagationCapability):
            return {}
        correction_ids = set(layer.artist_intent.correction_ids)
        masks = {
            item.frame_number: self._mask_store.load(package_path, item.mask_reference)
            for item in layer.frame_results
            if item.direction != "master" and correction_ids.intersection(item.evidence_ids)
        }
        masks.update(
            {
                item.frame_number: self._mask_store.load(package_path, item.mask_reference)
                for item in layer.mask_corrections
            }
        )
        return masks

    def _propagate_masks(
        self,
        *,
        master_frame: int,
        target_frames: list[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: list[VideoFrame],
        correction_masks: dict[int, NDArray[np.uint8]],
    ) -> list[PropagationResult]:
        if isinstance(self._propagation, CorrectionAwareTemporalPropagationCapability):
            return self._propagation.propagate_with_corrections(
                master_frame=master_frame,
                target_frames=target_frames,
                reference_mask=reference_mask,
                reference_mask_data=reference_mask_data,
                frames=frames,
                correction_masks=correction_masks,
            )
        return self._propagation.propagate(
            master_frame=master_frame,
            target_frames=target_frames,
            reference_mask=reference_mask,
            reference_mask_data=reference_mask_data,
            frames=frames,
        )

    @staticmethod
    def _validation_endpoint_frames(shot: Shot) -> set[int]:
        return {shot.range_start, shot.range_end} - {shot.master_frame}

    @staticmethod
    def _propagation_mode(results: list[PropagationResult]) -> Literal["mock", "real"]:
        for result in results:
            adapter = (result.provenance.adapter or "").lower()
            settings = result.provenance.settings or {}
            quality = str(settings.get("quality", "")).lower()
            mode = str(settings.get("mode", "")).lower()
            if "mock" in adapter or mode == "mock" or "mock" in quality:
                return "mock"
        return "real"

    def _normalize_propagation_results(
        self,
        shot: Shot,
        results: list[PropagationResult],
    ) -> tuple[list[PropagationResult], tuple[int, ...]]:
        """Collapse duplicates deterministically; mark only Start/End as validation cards."""
        endpoints = self._validation_endpoint_frames(shot)
        by_frame: dict[int, PropagationResult] = {}
        duplicate_hits: list[int] = []
        for result in results:
            frame_number = int(result.frame_number)
            if frame_number == shot.master_frame:
                # Master mask is the accepted confirmed identity — never overwrite it.
                continue
            if frame_number < shot.range_start or frame_number > shot.range_end:
                continue
            existing = by_frame.get(frame_number)
            if existing is not None:
                duplicate_hits.append(frame_number)
                if result.confidence < existing.confidence:
                    continue
                if result.confidence == existing.confidence and result.mask_reference >= (
                    existing.mask_reference
                ):
                    continue
            by_frame[frame_number] = result
        normalized = [
            replace(
                by_frame[frame_number],
                is_validation_target=frame_number in endpoints,
            )
            for frame_number in sorted(by_frame)
        ]
        return normalized, tuple(sorted(set(duplicate_hits)))

    def _track_skeleton(
        self,
        reference: SkeletonGuidance,
        shot: Shot,
        frames: list[VideoFrame],
    ) -> list[SkeletonTrackingResult]:
        if not reference.joints:
            return []
        layer = shot.smart_layers[0] if shot.smart_layers else None
        corrections = layer.skeleton_corrections if layer is not None else []
        if not corrections:
            return self._skeleton_tracking.track(
                master_frame=shot.master_frame,
                reference_skeleton=reference,
                frames=frames,
            )
        anchors = {
            shot.master_frame: reference,
            **{correction.frame_number: correction.skeleton for correction in corrections},
        }
        frames_by_anchor: dict[int, list[VideoFrame]] = {
            frame_number: [] for frame_number in anchors
        }
        for frame in frames:
            anchor_frame = min(
                anchors,
                key=lambda candidate: (abs(frame.frame_number - candidate), candidate),
            )
            frames_by_anchor[anchor_frame].append(frame)
        results: list[SkeletonTrackingResult] = []
        for anchor_frame, anchor_skeleton in sorted(anchors.items()):
            assigned = frames_by_anchor[anchor_frame]
            if not assigned:
                continue
            tracked = self._skeleton_tracking.track(
                master_frame=anchor_frame,
                reference_skeleton=anchor_skeleton,
                frames=assigned,
            )
            anchor_source = "master" if anchor_frame == shot.master_frame else "artist_correction"
            results.extend(
                replace(
                    result,
                    provenance=result.provenance.model_copy(
                        update={
                            "settings": {
                                **result.provenance.settings,
                                "skeleton_anchor_frame": anchor_frame,
                                "skeleton_anchor_source": anchor_source,
                            }
                        }
                    ),
                )
                for result in tracked
            )
        return sorted(results, key=lambda item: item.frame_number)

    def apply_skeleton_correction(
        self,
        frame_number: int,
        skeleton: SkeletonGuidance,
        *,
        _defer_save: bool = False,
    ) -> SkeletonCorrection | None:
        if self._reject_state_switch_while_processing("applying a skeleton correction"):
            return None
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            self.error_occurred.emit("Create a Smart Layer before correcting a skeleton.")
            return None
        if frame_number < shot.range_start or frame_number > shot.range_end:
            self.error_occurred.emit("Skeleton correction frame is outside the Shot Range.")
            return None
        assert self._project is not None
        project_before_correction = self._project.model_copy(deep=True)
        layer = shot.smart_layers[0]
        reference = layer.artist_intent.skeleton_guidance
        if not skeleton.joints or not self._same_skeleton_topology(reference, skeleton):
            self.error_occurred.emit(
                "Skeleton correction must preserve the artist's joint identities and bone topology."
            )
            return None
        provenance = self._artist_skeleton_provenance()
        evidence = EvidenceRecord(
            source_type="artist",
            frame_number=frame_number,
            payload_reference=f"skeleton-correction:{frame_number}",
            confidence=1.0,
            provenance=provenance,
        )
        existing_correction = next(
            (item for item in layer.skeleton_corrections if item.frame_number == frame_number),
            None,
        )
        current_observation = next(
            (
                item
                for item in layer.temporal_skeleton_observations
                if item.frame_number == frame_number
            ),
            None,
        )
        correction = SkeletonCorrection(
            frame_number=frame_number,
            skeleton=skeleton.model_copy(deep=True),
            evidence_id=evidence.id,
            replaced_observation=(
                existing_correction.replaced_observation
                if existing_correction is not None
                else current_observation.model_copy(deep=True)
                if current_observation is not None
                else None
            ),
        )
        layer.skeleton_corrections = [
            item for item in layer.skeleton_corrections if item.frame_number != frame_number
        ]
        layer.skeleton_corrections.append(correction)
        layer.skeleton_corrections.sort(key=lambda item: item.frame_number)
        layer.temporal_skeleton_observations = [
            item
            for item in layer.temporal_skeleton_observations
            if item.frame_number != frame_number
        ]
        layer.temporal_skeleton_observations.append(
            TemporalSkeletonObservation(
                frame_number=frame_number,
                skeleton=skeleton.model_copy(deep=True),
                confidence=1.0,
                provenance=provenance,
            )
        )
        layer.temporal_skeleton_observations.sort(key=lambda item: item.frame_number)
        identity_observation = next(
            (item for item in layer.temporal_observations if item.frame_number == frame_number),
            None,
        )
        if identity_observation is not None:
            identity_observation.skeleton_confidence = 1.0
            identity_observation.skeleton_provenance = provenance
            if identity_observation.mask_confidence is not None:
                identity_observation.confidence = self._fused_identity_confidence(
                    identity_observation.mask_confidence,
                    1.0,
                )
        layer.evidence_history.append(evidence)
        layer.version += 1
        if _defer_save:
            return correction
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_correction)
            self._publish_save_failure(save_outcome)
            return None
        self.skeleton_correction_applied.emit(frame_number, correction.skeleton)
        return correction

    def propose_skeleton_fusion(
        self,
        *,
        frame_number: int,
        detected_skeleton: SkeletonGuidance,
        joint_confidences: dict[str, float],
        depth_confidences: dict[str, float] | None,
        provenance: CapabilityProvenance,
        joint_depths: dict[str, float] | None = None,
    ) -> SkeletonFusionCandidate | None:
        if self._reject_state_switch_while_processing("proposing skeleton fusion"):
            return None
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            self.error_occurred.emit("Create Artist Skeleton Guidance before fusion.")
            return None
        if not shot.range_start <= frame_number <= shot.range_end:
            self.error_occurred.emit("Skeleton fusion frame is outside the Shot Range.")
            return None
        assert self._project is not None
        project_before_proposal = self._project.model_copy(deep=True)
        layer = shot.smart_layers[0]
        if frame_number == shot.master_frame:
            artist_skeleton = layer.artist_intent.skeleton_guidance
        else:
            observation = next(
                (
                    item
                    for item in layer.temporal_skeleton_observations
                    if item.frame_number == frame_number
                ),
                None,
            )
            artist_skeleton = (
                observation.skeleton
                if observation is not None
                else layer.artist_intent.skeleton_guidance
            )
        try:
            candidate = create_fusion_candidate(
                frame_number=frame_number,
                artist_skeleton=artist_skeleton,
                detected_skeleton=detected_skeleton,
                joint_confidences=joint_confidences,
                depth_confidences=depth_confidences,
                joint_depths=joint_depths,
                provenance=provenance,
            )
        except ValueError as exc:
            self.error_occurred.emit(f"Skeleton fusion failed: {exc}")
            return None
        layer.skeleton_fusion_candidates = [
            item
            for item in layer.skeleton_fusion_candidates
            if not (item.frame_number == frame_number and item.status == "pending")
        ]
        layer.skeleton_fusion_candidates.append(candidate)
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_proposal)
            self._publish_save_failure(save_outcome)
            return None
        self.skeleton_fusion_candidate_ready.emit(candidate)
        return candidate

    def review_skeleton_fusion(self, candidate_id: UUID, *, accept: bool) -> bool:
        if self._reject_state_switch_while_processing("reviewing skeleton fusion"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return False
        layer = shot.smart_layers[0]
        candidate = next(
            (item for item in layer.skeleton_fusion_candidates if item.id == candidate_id),
            None,
        )
        if candidate is None or candidate.status != "pending":
            self.error_occurred.emit("Pending skeleton fusion candidate was not found.")
            return False
        assert self._project is not None
        project_before_review = self._project.model_copy(deep=True)
        accepted_correction: SkeletonCorrection | None = None
        if accept:
            if candidate.frame_number == shot.master_frame:
                layer.artist_intent.skeleton_guidance = candidate.fused_skeleton.model_copy(
                    deep=True
                )
            else:
                accepted_correction = self.apply_skeleton_correction(
                    candidate.frame_number,
                    candidate.fused_skeleton,
                    _defer_save=True,
                )
                if accepted_correction is None:
                    return False
            candidate.status = "accepted"
            decision = "accepted"
        else:
            candidate.status = "rejected"
            decision = "rejected"
        evidence = EvidenceRecord(
            source_type="artist",
            frame_number=candidate.frame_number,
            payload_reference=f"skeleton-fusion:{candidate.id}:{decision}",
            confidence=1.0,
            provenance=candidate.provenance,
        )
        layer.evidence_history.append(evidence)
        layer.version += 1
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_review)
            self._publish_save_failure(save_outcome)
            return False
        if accepted_correction is not None:
            self.skeleton_correction_applied.emit(
                candidate.frame_number,
                accepted_correction.skeleton,
            )
        self.skeleton_fusion_reviewed.emit(candidate)
        return True

    def remove_skeleton_correction(self, frame_number: int) -> bool:
        if self._reject_state_switch_while_processing("removing a skeleton correction"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return False
        layer = shot.smart_layers[0]
        correction = next(
            (item for item in layer.skeleton_corrections if item.frame_number == frame_number),
            None,
        )
        if correction is None:
            self.error_occurred.emit("No artist skeleton correction exists on this frame.")
            return False
        assert self._project is not None
        project_before_removal = self._project.model_copy(deep=True)
        layer.skeleton_corrections = [
            item for item in layer.skeleton_corrections if item.frame_number != frame_number
        ]
        layer.temporal_skeleton_observations = [
            item
            for item in layer.temporal_skeleton_observations
            if item.frame_number != frame_number
        ]
        restored = correction.replaced_observation
        if restored is not None:
            layer.temporal_skeleton_observations.append(restored.model_copy(deep=True))
            layer.temporal_skeleton_observations.sort(key=lambda item: item.frame_number)
        identity_observation = next(
            (item for item in layer.temporal_observations if item.frame_number == frame_number),
            None,
        )
        if identity_observation is not None:
            identity_observation.skeleton_confidence = (
                restored.confidence if restored is not None else None
            )
            identity_observation.skeleton_provenance = (
                restored.provenance if restored is not None else None
            )
            if identity_observation.mask_confidence is not None:
                identity_observation.confidence = self._fused_identity_confidence(
                    identity_observation.mask_confidence,
                    restored.confidence if restored is not None else None,
                )
        evidence = EvidenceRecord(
            source_type="artist",
            frame_number=frame_number,
            payload_reference=f"skeleton-correction-removed:{frame_number}",
            confidence=1.0,
        )
        layer.evidence_history.append(evidence)
        layer.version += 1
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_removal)
            self._publish_save_failure(save_outcome)
            return False
        self.skeleton_correction_removed.emit(
            frame_number,
            restored.skeleton if restored is not None else None,
        )
        return True

    @staticmethod
    def _same_skeleton_topology(
        reference: SkeletonGuidance,
        candidate: SkeletonGuidance,
    ) -> bool:
        if {joint.id for joint in reference.joints} != {joint.id for joint in candidate.joints}:
            return False
        reference_bones = {
            frozenset((bone.start_joint_id, bone.end_joint_id)) for bone in reference.bones
        }
        candidate_bones = {
            frozenset((bone.start_joint_id, bone.end_joint_id)) for bone in candidate.bones
        }
        return reference_bones == candidate_bones

    @staticmethod
    def _artist_skeleton_provenance() -> CapabilityProvenance:
        return CapabilityProvenance(
            capability="skeleton_tracking",
            adapter="artist_skeleton_correction",
            adapter_version="1.0",
            device="artist",
        )

    def _commit_propagation(
        self,
        results: list[PropagationResult],
        skeleton_results: list[SkeletonTrackingResult] | None = None,
        *,
        requested_frames: list[int] | tuple[int, ...] | None = None,
        duplicate_frames: tuple[int, ...] = (),
        duration_seconds: float = 0.0,
    ) -> list[FrameResult] | None:
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            return None
        layer = shot.smart_layers[0]
        layer_before_propagation = layer.model_copy(deep=True)
        requested = tuple(
            requested_frames
            if requested_frames is not None
            else self._propagation_mask_targets(shot)
        )
        produced = tuple(sorted({item.frame_number for item in results}))
        missing = tuple(frame for frame in requested if frame not in set(produced))
        mode = self._propagation_mode(results)
        frame_results: list[FrameResult] = []
        pending_evidence: list[EvidenceRecord] = []
        materialized_results: list[PropagationResult] = []
        created_assets: list[MaterializedProjectAsset] = []
        skeleton_results = skeleton_results or []
        correction_frames = {item.frame_number for item in layer.skeleton_corrections}
        skeleton_results = [
            item for item in skeleton_results if item.frame_number not in correction_frames
        ]
        skeleton_results.extend(
            SkeletonTrackingResult(
                frame_number=correction.frame_number,
                skeleton=correction.skeleton.model_copy(deep=True),
                confidence=1.0,
                provenance=self._artist_skeleton_provenance(),
            )
            for correction in layer.skeleton_corrections
        )
        skeleton_results.sort(key=lambda item: item.frame_number)
        skeleton_by_frame = {item.frame_number: item for item in skeleton_results}
        materialized = 0
        correction_ids = set(layer.artist_intent.correction_ids)
        corrected_results = {
            item.frame_number: item
            for item in layer.frame_results
            if item.direction != "master" and correction_ids.intersection(item.evidence_ids)
        }
        interior_corrections = {item.frame_number: item for item in layer.mask_corrections}
        observations_by_frame = {item.frame_number: item for item in layer.temporal_observations}
        master_mask_area: int | None = None

        def fail_materialization(message: str) -> None:
            discard_uncommitted_assets(created_assets)
            self.error_occurred.emit(message)
            self.last_propagation_diagnostics = PropagationDiagnostics(
                requested_frames=requested,
                produced_frames=produced,
                duplicate_frames=duplicate_frames,
                missing_frames=missing,
                materialized_file_count=materialized,
                duration_seconds=duration_seconds,
                mode=mode,
                complete=False,
            )

        for provider_result in results:
            try:
                corrected = corrected_results.get(provider_result.frame_number)
                interior = interior_corrections.get(provider_result.frame_number)
                if corrected is not None or interior is not None:
                    # A rerun may refresh neighboring frames, but must not replace
                    # the active artist correction with the model's new estimate.
                    if corrected is not None:
                        correction_reference = corrected.mask_reference
                        correction_provenance = corrected.provenance
                        observation = observations_by_frame.get(provider_result.frame_number)
                        mask_confidence = (
                            observation.mask_confidence
                            if observation is not None and observation.mask_confidence is not None
                            else corrected.confidence
                        )
                    else:
                        assert interior is not None
                        correction_reference = interior.mask_reference
                        correction_provenance = interior.provenance
                        mask_confidence = interior.confidence
                    mask = self._mask_store.load(self._package_path, correction_reference)
                    if mask.shape != provider_result.mask.shape:
                        raise ValueError("Artist correction dimensions do not match propagation.")
                    if master_mask_area is None:
                        master_reference = layer.object_identity.confirmed_subject_reference
                        if master_reference is None:
                            raise ValueError("Confirmed master mask is missing.")
                        master_mask_area = max(
                            1,
                            int(
                                np.count_nonzero(
                                    self._mask_store.load(self._package_path, master_reference)
                                )
                            ),
                        )
                    result = replace(
                        provider_result,
                        mask_reference=correction_reference,
                        mask=mask,
                        confidence=mask_confidence,
                        provenance=correction_provenance,
                        visible=bool(np.any(mask)),
                        area_ratio=float(np.count_nonzero(mask) / master_mask_area),
                    )
                else:
                    asset = materialize_unique_png(
                        writer=self._mask_store,
                        package_path=self._package_path,
                        namespace="masks",
                        pixels=provider_result.mask,
                        filename_stem=f"frame_{provider_result.frame_number:06d}",
                    )
                    created_assets.append(asset)
                    result = replace(provider_result, mask_reference=asset.reference)
            except (MaskStoreError, UnsafePackagePathError, ValueError) as exc:
                fail_materialization(str(exc))
                return None
            except Exception as exc:
                fail_materialization(str(exc))
                raise
            materialized_results.append(result)
            if corrected is None and interior is None and not asset.path.is_file():
                fail_materialization(
                    f"Propagated mask was not materialized on disk: {asset.reference}"
                )
                return None
            materialized += 1
            if not result.is_validation_target:
                continue
            if corrected is not None:
                frame_results.append(
                    corrected.model_copy(
                        deep=True,
                        update={"validation_state": ValidationState.PENDING},
                    )
                )
                continue
            try:
                skeleton_result = skeleton_by_frame.get(result.frame_number)
                fused_confidence = self._fused_identity_confidence(
                    result.confidence,
                    skeleton_result.confidence if skeleton_result is not None else None,
                )
                evidence = EvidenceRecord(
                    source_type="temporal",
                    frame_number=result.frame_number,
                    payload_reference=result.mask_reference,
                    confidence=fused_confidence,
                    provenance=result.provenance,
                )
                direction: Literal["backward", "forward"] = (
                    "backward" if result.frame_number < shot.master_frame else "forward"
                )
                frame_result = FrameResult(
                    frame_number=result.frame_number,
                    direction=direction,
                    mask_reference=result.mask_reference,
                    confidence=fused_confidence,
                    evidence_ids=[evidence.id],
                    provenance=result.provenance,
                )
                update_frame_confidence_state(
                    frame_result,
                    confidence=fused_confidence,
                    correction_threshold=self.identity_confidence_threshold,
                )
            except ValueError as exc:
                fail_materialization(str(exc))
                return None
            except Exception as exc:
                fail_materialization(str(exc))
                raise
            pending_evidence.append(evidence)
            frame_results.append(frame_result)

        results = materialized_results
        try:
            observations = self._build_temporal_observations(shot, results, skeleton_results)
        except ValueError as exc:
            fail_materialization(str(exc))
            return None
        except Exception as exc:
            fail_materialization(str(exc))
            raise
        complete = (
            len(missing) == 0 and materialized == len(results) and len(results) == len(requested)
        )
        # Master confirmed mask must remain present on disk.
        master_ref = layer.object_identity.confirmed_subject_reference
        master_missing = master_ref is None
        if master_ref is None:
            complete = False
        else:
            try:
                resolve_within_root(self._package_path, master_ref, must_exist=True, expect="file")
            except UnsafePackagePathError:
                complete = False
                master_missing = True
        if master_missing:
            self.error_occurred.emit(
                "Accepted master-frame mask is missing after propagation. "
                "Re-accept the hypothesis, then propagate again."
            )

        self.last_propagation_diagnostics = PropagationDiagnostics(
            requested_frames=requested,
            produced_frames=produced,
            duplicate_frames=duplicate_frames,
            missing_frames=missing,
            materialized_file_count=materialized,
            duration_seconds=duration_seconds,
            mode=mode,
            complete=complete,
        )
        if not complete:
            discard_uncommitted_assets(created_assets)
            preview = ", ".join(str(frame) for frame in missing[:8])
            more = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
            self.error_occurred.emit(
                "Propagation did not cover the full selected range "
                f"{shot.range_start}–{shot.range_end}. Missing frame(s): {preview}{more}. "
                "Validation cannot complete until one mask exists per frame "
                f"(mode={mode})."
            )
            return None

        try:
            layer.evidence_history.extend(pending_evidence)
            layer.frame_results = [
                item for item in layer.frame_results if item.direction == "master"
            ]
            layer.frame_results.extend(frame_results)
            layer.temporal_observations = observations
            if layer.object_identity.maturity_state is MaturityState.VALIDATED:
                # A new tracking pass invalidates the old range-wide approval.
                layer.object_identity.maturity_state = MaturityState.CONFIRMED
                layer.extraction_previews.clear()
            layer.temporal_skeleton_observations = [
                TemporalSkeletonObservation(
                    frame_number=result.frame_number,
                    skeleton=result.skeleton,
                    confidence=result.confidence,
                    provenance=result.provenance,
                )
                for result in skeleton_results
            ]
            set_identity_lifecycle_from_observations(
                layer,
                observations=observations,
                master_frame=shot.master_frame,
            )
        except ValueError as exc:
            shot.smart_layers[0] = layer_before_propagation
            fail_materialization(str(exc))
            return None
        except Exception as exc:
            shot.smart_layers[0] = layer_before_propagation
            fail_materialization(str(exc))
            raise
        save_outcome = self._save_current(
            pre_recovery_sync_paths=(asset.reference for asset in created_assets)
        )
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_propagation
                discard_uncommitted_assets(created_assets)
                self.last_propagation_diagnostics = PropagationDiagnostics(
                    requested_frames=requested,
                    produced_frames=produced,
                    duplicate_frames=duplicate_frames,
                    missing_frames=missing,
                    materialized_file_count=0,
                    duration_seconds=duration_seconds,
                    mode=mode,
                    complete=False,
                )
            self._publish_save_failure(save_outcome)
            return None
        if layer.temporal_skeleton_observations:
            self.skeleton_tracking_ready.emit(layer.temporal_skeleton_observations)
        self.validation_ready.emit(layer.frame_results)
        return frame_results

    def _build_temporal_observations(
        self,
        shot: Shot,
        results: list[PropagationResult],
        skeleton_results: list[SkeletonTrackingResult] | None = None,
    ) -> list[TemporalIdentityObservation]:
        observations: list[TemporalIdentityObservation] = []
        skeleton_by_frame = {item.frame_number: item for item in (skeleton_results or [])}
        directions = (
            sorted(
                (item for item in results if item.frame_number < shot.master_frame),
                key=lambda item: item.frame_number,
                reverse=True,
            ),
            sorted(
                (item for item in results if item.frame_number > shot.master_frame),
                key=lambda item: item.frame_number,
            ),
        )
        for direction in directions:
            was_lost = False
            for result in direction:
                skeleton_result = skeleton_by_frame.get(result.frame_number)
                skeleton_confidence = (
                    skeleton_result.confidence if skeleton_result is not None else None
                )
                fused_confidence = self._fused_identity_confidence(
                    result.confidence,
                    skeleton_confidence,
                )
                trusted_visible = (
                    result.visible and fused_confidence >= self.identity_confidence_threshold
                )
                if not trusted_visible:
                    state = LifecycleState.TEMPORARILY_LOST
                    was_lost = True
                elif was_lost:
                    state = LifecycleState.RECOVERED
                else:
                    state = LifecycleState.TRACKED
                observations.append(
                    TemporalIdentityObservation(
                        frame_number=result.frame_number,
                        lifecycle_state=state,
                        confidence=fused_confidence,
                        mask_confidence=result.confidence,
                        skeleton_confidence=skeleton_confidence,
                        skeleton_provenance=(
                            skeleton_result.provenance if skeleton_result is not None else None
                        ),
                        visible=result.visible,
                        area_ratio=result.area_ratio,
                        mask_reference=result.mask_reference,
                        provenance=result.provenance,
                    )
                )
        return sorted(observations, key=lambda item: item.frame_number)

    @staticmethod
    def _fused_identity_confidence(
        mask_confidence: float,
        skeleton_confidence: float | None,
    ) -> float:
        if skeleton_confidence is None:
            return mask_confidence
        return min(1.0, max(0.0, mask_confidence * 0.7 + skeleton_confidence * 0.3))

    def smart_layer_frame_sources(self) -> list[tuple[int, str]]:
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return []
        return list(layer_frame_sources(shot.smart_layers[0]))

    def confirmed_mask_reference_for_frame(self, frame_number: int) -> str | None:
        """Resolve a confirmed mask reference for a frame (propagation or master)."""
        references = [
            reference for number, reference in self.smart_layer_frame_sources()
            if number == frame_number
        ]
        if len(references) > 1:
            return None
        if references:
            return references[0]
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return None
        layer = shot.smart_layers[0]
        master = next(
            (item for item in layer.frame_results if item.direction == "master"),
            None,
        )
        if master is not None and master.frame_number == frame_number:
            return master.mask_reference
        return None

    @property
    def alpha_extraction_mode(self) -> AlphaExtractionMode:
        return self.alpha_extraction_recipe.mode

    @property
    def alpha_extraction_recipe(self) -> AlphaExtractionRecipe:
        shot = self.active_shot
        if shot is not None and shot.smart_layers:
            return shot.smart_layers[0].alpha_extraction_recipe
        return self._pending_alpha_recipe

    def _release_alpha_engine(self) -> None:
        closer = getattr(self._alpha_extraction_engine, "shutdown", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001 - cleanup is best-effort
                logger.warning("Alpha engine cleanup failed.", exc_info=True)
        self._alpha_extraction_engine = None
        self._alpha_engine_mode = None
        self._background_removal_service = None

    def set_alpha_extraction_mode(self, mode: str) -> bool:
        if mode not in ALPHA_EXTRACTION_MODES:
            self.error_occurred.emit(f"Unknown alpha extraction mode: {mode}")
            return False
        values = self.alpha_extraction_recipe.model_dump()
        values["mode"] = mode
        return self.set_alpha_extraction_recipe(AlphaExtractionRecipe.model_validate(values))

    def ai_background_context(self) -> str:
        """Bind asynchronous candidates to the exact project and shot state."""
        import hashlib

        shot = self.active_shot
        if self.project is None or shot is None:
            return ""
        state = str(self.project.id) + str(self.package_path) + shot.model_dump_json()
        return hashlib.sha256(state.encode()).hexdigest()

    def save_ai_background_candidate(
        self, *, context: str, frame_number: int, foreground: NDArray[np.uint8],
        result: object, prompt: str,
    ) -> bool:
        from PIL import Image

        from nova_layer.app.ai_background import BackgroundResult, composite_background
        from nova_layer.domain.models import AIBackgroundVariant

        shot = self.active_shot
        if (not context or context != self.ai_background_context() or self._jobs.is_running
                or shot is None or not shot.smart_layers or self.package_path is None):
            self.error_occurred.emit(
                "Project changed or is busy. Reopen AI Background before saving."
            )
            return False
        if not isinstance(result, BackgroundResult):
            return False
        if not shot.range_start <= frame_number <= shot.range_end:
            self.error_occurred.emit("The candidate frame is outside the shot range.")
            return False
        layer = shot.smart_layers[0]
        try:
            if foreground.shape[:2] != (shot.media.height, shot.media.width):
                raise ValueError("Candidate dimensions do not match the source media.")
            composite = composite_background(foreground, result.rgb)
            relative = Path("ai_backgrounds") / str(uuid4())
            directory = resolve_within_root(self.package_path, relative)
            directory.mkdir(parents=True, exist_ok=False)
            for name, array in (("foreground", foreground), ("background", result.rgb),
                                ("composite", composite)):
                Image.fromarray(array).save(directory / f"{name}.png")
            record = AIBackgroundVariant(
                frame_number=frame_number,
                foreground_reference=(relative / "foreground.png").as_posix(),
                background_reference=(relative / "background.png").as_posix(),
                composite_reference=(relative / "composite.png").as_posix(),
                prompt=prompt, provider=result.provider, model=result.model,
                request_id=result.request_id,
            )
            layer.ai_backgrounds.append(record)
            outcome = self._save_current()
            if not outcome:
                if not outcome.recovery_committed:
                    layer.ai_backgrounds.pop()
                self._publish_save_failure(outcome)
                return False
        except (OSError, ValueError) as exc:
            self.error_occurred.emit(str(exc))
            return False
        self.shot_changed.emit(shot)
        return True

    def import_relight_passes(self, frame_number: int, paths: tuple[Path, Path, Path]) -> bool:
        """Copy validated passes into a new package directory, preserving render history."""
        from PIL import Image

        from nova_layer.app.relighting import load_passes
        from nova_layer.domain.models import RelightPassSet

        shot = self.active_shot
        if (self._jobs.is_running or shot is None or not shot.smart_layers
                or self._package_path is None):
            self.error_occurred.emit("Open a layer and finish processing before importing passes.")
            return False
        if not shot.range_start <= frame_number <= shot.range_end:
            self.error_occurred.emit("Choose a frame inside the current shot range.")
            return False
        layer = shot.smart_layers[0]
        try:
            arrays = load_passes(*paths)
            if arrays[0].shape[:2] != (shot.media.height, shot.media.width):
                raise ValueError("Pass dimensions must match the source; resize explicitly first.")
            relative = Path("relight") / str(uuid4())
            destination = resolve_within_root(self._package_path, relative.as_posix())
            destination.mkdir(parents=True, exist_ok=False)
            names = ("base_color.png", "normal.png", "alpha.png")
            for name, array in zip(names, arrays, strict=True):
                Image.fromarray(array).save(destination / name)
            record = RelightPassSet(
                frame_number=frame_number,
                base_color=(relative / names[0]).as_posix(),
                normal=(relative / names[1]).as_posix(),
                alpha=(relative / names[2]).as_posix(),
            )
            layer.relight_passes.append(record)
            outcome = self._save_current()
            if not outcome:
                if not outcome.recovery_committed:
                    layer.relight_passes.pop()
                self._publish_save_failure(outcome)
                return False
        except (OSError, ValueError) as exc:
            self.error_occurred.emit(str(exc))
            return False
        self.shot_changed.emit(shot)
        return True

    def shot_analysis_samples(
        self, max_pairs: int = 3
    ) -> list[tuple[int, NDArray[np.uint8], NDArray[np.bool_]]]:
        """(frame number, RGB, subject mask) for pairs of consecutive confirmed frames spread
        over the shot, for ``app.shot_analysis`` (pairs let it measure motion and shape)."""
        shot = self.active_shot
        if shot is None or self._package_path is None or shot.media.source_path is None:
            return []
        numbers = sorted({number for number, _ in self.smart_layer_frame_sources()})
        if not numbers:
            return []
        step = max(1, len(numbers) // max(1, max_pairs))
        chosen: list[int] = []
        for start in range(0, len(numbers), step)[:max_pairs]:
            chosen.append(numbers[start])
            if start + 1 < len(numbers) and numbers[start + 1] == numbers[start] + 1:
                chosen.append(numbers[start + 1])
        media_path = Path(shot.media.source_path)
        samples: list[tuple[int, NDArray[np.uint8], NDArray[np.bool_]]] = []
        for number in chosen:
            reference = self.confirmed_mask_reference_for_frame(number)
            if reference is None:
                continue
            frame = self._frame_decoder.get_preview_frame(
                media_path, number, schedule_prefetch=False
            )
            mask = self._mask_store.load(self._package_path, reference)
            if frame.shape[:2] == mask.shape[:2]:
                samples.append((number, np.ascontiguousarray(frame[..., :3]), mask > 127))
        return samples

    def analyze_shot_for_matting(self) -> ShotReport:
        """Measure the active shot and recommend Matte Edge Settings (nothing is applied)."""
        samples = self.shot_analysis_samples()
        if not samples:
            raise ValueError("Accept or propagate a subject mask first: analysis needs one.")
        return recommend(analyze_shot(
            [(rgb, mask) for _, rgb, mask in samples],
            frame_numbers=[number for number, _, _ in samples],
        ))

    def set_matting_runtime(self, choice: MattingRuntimeChoice) -> bool:
        """Switch where BiRefNet inference runs on this computer (saved, not in the project)."""
        if choice not in MATTING_RUNTIME_CHOICES:
            raise ValueError(f"unknown matting runtime {choice!r}")
        if self._jobs.is_running:
            self.error_occurred.emit("Wait for processing to finish before changing inference.")
            return False
        apply_matting_runtime(choice)
        try:
            save_matting_runtime(choice)
        except OSError as exc:
            self.error_occurred.emit(f"Inference setting applied but not saved: {exc}")
        self._release_alpha_engine()  # the next preview/render builds a backend for it
        return True

    def set_alpha_extraction_recipe(self, recipe: AlphaExtractionRecipe) -> bool:
        recipe = AlphaExtractionRecipe.model_validate(recipe.model_dump())
        if self._jobs.is_running:
            self.error_occurred.emit(
                "Wait for processing to finish before changing alpha extraction."
            )
            return False
        shot = self.active_shot
        if shot is not None and shot.smart_layers:
            layer = shot.smart_layers[0]
            previous = layer.alpha_extraction_recipe
            if previous == recipe:
                return True
            previous_maturity = layer.object_identity.maturity_state
            previous_version = layer.version
            layer.alpha_extraction_recipe = recipe
            if previous_maturity is MaturityState.PRODUCTION_READY:
                layer.object_identity.maturity_state = MaturityState.VALIDATED
                layer.version += 1
            outcome = self._save_current(pre_recovery_sync_paths=())
            if not outcome:
                if not outcome.recovery_committed:
                    layer.alpha_extraction_recipe = previous
                    layer.object_identity.maturity_state = previous_maturity
                    layer.version = previous_version
                self._release_alpha_engine()
                self._publish_save_failure(outcome)
                return False
        self._release_alpha_engine()
        self._pending_alpha_recipe = recipe
        return True

    def _background_removal(
        self, recipe: AlphaExtractionRecipe | None = None,
    ) -> VideoExtractionService:
        mode = (recipe or self.alpha_extraction_recipe).mode
        if self._alpha_engine_mode != mode:
            self._release_alpha_engine()
        if self._background_removal_service is None:
            try:
                engine = (
                    load_background_removal_engine()
                    if mode == "mask_refine"
                    else create_matting_engine(mode)
                )
            except ValueError as exc:
                raise VideoExtractionError("MATTING_UNAVAILABLE", str(exc)) from exc
            self._alpha_extraction_engine = engine
            self._alpha_engine_mode = mode
            self._background_removal_service = VideoExtractionService(engine)
        return self._background_removal_service

    def start_background_removal_preview(self, frame_number: int) -> bool:
        """Single-frame Background Removal → preview RGBA (Application orchestration)."""
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self.error_occurred.emit(
                "Generate and accept a confirmed object mask before Background Removal."
            )
            return False
        if shot.media.source_path is None:
            self.error_occurred.emit("Source media is not linked.")
            return False
        mask_reference = self.confirmed_mask_reference_for_frame(frame_number)
        if mask_reference is None:
            self.error_occurred.emit(
                f"No unique confirmed mask for frame {frame_number}. "
                "Accept the hypothesis or propagate again so each frame has one mask."
            )
            return False
        package_path = self._package_path
        media_path = Path(shot.media.source_path)
        target_frame = int(frame_number)
        recipe = self.alpha_extraction_recipe

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            report(0, 1, f"Background Removal preview frame {target_frame}")
            if cancel_event.is_set():
                return None
            try:
                service = self._background_removal(recipe)
            except VideoExtractionError as exc:
                raise RuntimeError(f"{exc.code}: {exc.message}") from exc
            frame = self._frame_decoder.get_preview_frame(media_path, target_frame)
            mask = self._mask_store.load(package_path, mask_reference)
            output = service.extract_frame(
                FrameExtractionInput(
                    frame_number=target_frame,
                    rgb=frame,
                    mask=mask,
                ),
                should_cancel=cancel_event.is_set,
                provider_options=recipe_options(recipe),
            )
            report(1, 1, f"Background Removal preview frame {target_frame} done")
            return ("background_removal_preview", target_frame, output.rgba)

        if not self._jobs.start("background_removal_preview", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def background_removal_provider_available(self) -> tuple[bool, str]:
        """Probe Background Removal plugin availability without starting extraction."""
        if self.alpha_extraction_mode != "mask_refine":
            return matting_availability(self.alpha_extraction_mode)
        try:
            engine_path = resolve_background_removal_engine_path()
        except VideoExtractionError as exc:
            return False, (
                "Background Removal provider is not available: "
                f"{exc.message}. Install or locate the nova.background_removal plugin."
            )
        try:
            import importlib.util

            module_name = f"nova_bg_removal_probe_{abs(hash(str(engine_path))) & 0xFFFFFFFF:x}"
            if module_name in sys.modules:
                module = sys.modules[module_name]
            else:
                spec = importlib.util.spec_from_file_location(module_name, engine_path)
                if spec is None or spec.loader is None:
                    return False, "Background Removal provider could not be loaded."
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
            probe = getattr(module, "probe_availability", None)
            if probe is None:
                return False, "Background Removal provider is missing probe_availability()."
            status, message = probe(
                ExtractionRuntimeConfig(selected_provider_id=BACKGROUND_REMOVAL_PROVIDER_ID)
            )
            if status != "available":
                return False, (
                    "Background Removal provider is unavailable: "
                    f"{message}. Fix the model/dependency, then retry."
                )
            return True, str(message)
        except Exception as exc:  # noqa: BLE001
            return False, f"Background Removal provider probe failed: {exc}"

    def background_removal_clip_readiness(self) -> BackgroundRemovalClipReadiness:
        return self._render_readiness(check_provider=True)

    def _render_mask_exists(self, reference: str) -> bool:
        if self._package_path is None:
            return False
        try:
            resolve_within_root(self._package_path, reference, must_exist=True, expect="file")
        except UnsafePackagePathError:
            return False
        return True

    def _render_session_key(self) -> tuple[int, str]:
        return (id(self._project), str(self._package_path) if self._package_path else "")

    def _current_render_context(self) -> tuple[Project, tuple[int, str]]:
        if self._project is None:
            raise RenderOperationError("No active project for render execution.")
        return self._project, self._render_session_key()

    def _prepare_render_operation(self, *, check_provider: bool) -> PreparedRenderOperation | None:
        shot = self.active_shot
        if self._project is None or shot is None or not shot.smart_layers:
            self.error_occurred.emit("No Smart Layer is available for rendering.")
            return None
        try:
            return prepare_render_operation(
                self._project, shot_id=shot.id, layer_id=shot.smart_layers[0].id,
                session_key=self._render_session_key(), mask_exists=self._render_mask_exists,
                provider_probe=(self.background_removal_provider_available
                                if check_provider else lambda: (True, "")),
            )
        except RenderOperationError as exc:
            self.error_occurred.emit(str(exc))
            return None

    def _render_readiness(self, *, check_provider: bool) -> BackgroundRemovalClipReadiness:
        shot = self.active_shot
        package_path = self._package_path

        return check_render_readiness(
            project_available=self._project is not None,
            package_available=package_path is not None,
            shot=shot,
            layer=shot.smart_layers[0] if shot is not None and shot.smart_layers else None,
            sources=self.smart_layer_frame_sources(),
            mask_exists=self._render_mask_exists,
            provider_probe=(
                self.background_removal_provider_available
                if check_provider else lambda: (True, "")
            ),
        )

    @staticmethod
    def _project_value_references_directory(
        value: object,
        *,
        package_path: Path,
        directory: Path,
    ) -> bool:
        if isinstance(value, dict):
            return any(
                ProjectController._project_value_references_directory(
                    item,
                    package_path=package_path,
                    directory=directory,
                )
                for pair in value.items()
                for item in pair
            )
        if isinstance(value, (list, tuple)):
            return any(
                ProjectController._project_value_references_directory(
                    item,
                    package_path=package_path,
                    directory=directory,
                )
                for item in value
            )
        if not isinstance(value, str) or not value:
            return False
        try:
            candidate = Path(value.replace("\\", "/"))
            referenced = (
                candidate.resolve(strict=False)
                if candidate.is_absolute()
                else (package_path / candidate).resolve(strict=False)
            )
            return referenced == directory or referenced.is_relative_to(directory)
        except (OSError, RuntimeError, ValueError):
            return False

    def _cleanup_orphaned_render_staging(
        self,
        package_path: Path,
        project: Project,
        *,
        minimum_age_seconds: float = DEFAULT_ORPHAN_GRACE_SECONDS,
    ) -> None:
        """Remove only inactive, unreferenced staging owned by a crashed process."""
        package_path = package_path.resolve()
        # A recovery manifest may describe newer assets. Defer every deletion
        # until the artist has restored or discarded that journal.
        if self._store.has_recovery(package_path):
            return
        lexical_root = package_path / "renders"
        if lexical_root.is_symlink():
            return
        try:
            renders_root = resolve_within_root(
                package_path,
                "renders",
                must_exist=True,
                expect="dir",
            )
            candidates = list(renders_root.iterdir())
        except (OSError, UnsafePackagePathError):
            return
        if renders_root != lexical_root:
            return
        project_payload = project.model_dump(mode="json")
        for candidate in candidates:
            if _RENDER_STAGING_NAME_PATTERN.fullmatch(candidate.name) is None:
                continue
            if self._project_value_references_directory(
                project_payload,
                package_path=package_path,
                directory=candidate,
            ):
                continue
            if remove_inactive_leased_directory(
                candidate,
                minimum_age_seconds=minimum_age_seconds,
            ):
                logger.info("Removed orphaned render staging directory: %s", candidate)
                try:
                    directory_durability_barrier(renders_root)
                except (OSError, PersistenceDurabilityError):
                    # Cleanup is best effort. Stop after an uncertain namespace
                    # boundary instead of deleting more entries without a
                    # confirmed ordering point.
                    logger.warning(
                        "Orphaned render staging was removed but its directory "
                        "durability could not be confirmed: %s",
                        candidate,
                        exc_info=True,
                    )
                    return
                continue
            inspection = inspect_directory_retirement(candidate)
            if inspection is not None and not inspection.automatic_cleanup_allowed:
                logger.warning(
                    "Preserved render staging directory: %s (state=%s, action=%s): %s",
                    candidate,
                    inspection.state,
                    inspection.action,
                    inspection.message,
                )
        if not self._cleanup_unreferenced_render_versions(
            package_path,
            project,
            renders_root=renders_root,
            candidates=candidates,
            minimum_age_seconds=minimum_age_seconds,
        ):
            return
        self._cleanup_detached_render_markers(
            package_path,
            project,
            renders_root=renders_root,
            minimum_age_seconds=minimum_age_seconds,
        )

    @classmethod
    def _cleanup_unreferenced_render_versions(
        cls,
        package_path: Path,
        project: Project,
        *,
        renders_root: Path,
        candidates: Iterable[Path],
        minimum_age_seconds: float,
    ) -> bool:
        """Collect only exact version directories carrying deletion authority."""
        project_payload = project.model_dump(mode="json")
        for candidate in candidates:
            match = re.fullmatch(r"v([0-9]+)", candidate.name)
            if match is None:
                continue
            version = int(match.group(1))
            if candidate.name != f"v{version:04d}" or candidate.is_symlink():
                continue
            if cls._project_value_references_directory(
                project_payload,
                package_path=package_path,
                directory=candidate,
            ):
                continue
            try:
                resolved = resolve_within_root(
                    package_path,
                    (Path("renders") / candidate.name).as_posix(),
                    must_exist=True,
                    expect="dir",
                )
            except UnsafePackagePathError:
                continue
            if resolved != candidate or resolved.parent != renders_root:
                continue
            if not remove_inactive_leased_directory(
                resolved,
                minimum_age_seconds=minimum_age_seconds,
                required_purposes=_RENDER_RETIREMENT_LEASE_PURPOSES,
            ):
                continue
            logger.info("Removed unreferenced render version: %s", resolved)
            try:
                directory_durability_barrier(renders_root)
            except (OSError, PersistenceDurabilityError):
                logger.warning(
                    "Unreferenced render was removed but its directory durability "
                    "could not be confirmed: %s",
                    resolved,
                    exc_info=True,
                )
                return False
        return True

    @staticmethod
    def _cleanup_detached_render_markers(
        package_path: Path,
        project: Project,
        *,
        renders_root: Path,
        minimum_age_seconds: float,
    ) -> None:
        """Collect only validated inactive lease artifacts in committed renders."""
        versions = {
            render.version
            for sequence in project.sequences
            for shot in sequence.shots
            for layer in shot.smart_layers
            for render in layer.renders
        }
        for version in sorted(versions):
            relative = Path("renders") / f"v{version:04d}"
            lexical = package_path / relative
            if lexical.is_symlink():
                continue
            try:
                render_directory = resolve_within_root(
                    package_path,
                    relative.as_posix(),
                    must_exist=True,
                    expect="dir",
                )
            except UnsafePackagePathError:
                continue
            if render_directory != lexical or render_directory.parent != renders_root:
                continue
            stale_commit_lease = ActiveDirectoryLease.try_claim_existing(render_directory)
            if stale_commit_lease is not None:
                stale_commit_lease.release(marker_directory=render_directory)
            report = collect_inactive_detached_markers(
                render_directory,
                minimum_age_seconds=minimum_age_seconds,
            )
            if report.removed:
                logger.info(
                    "Removed %d inactive render lease marker(s): %s",
                    report.removed,
                    render_directory,
                )
            if report.invalid or report.failed:
                logger.warning(
                    "Preserved render lease marker candidates: %s (invalid=%d, failed=%d)",
                    render_directory,
                    report.invalid,
                    report.failed,
                )

    def _next_render_version(self, layer: SmartLayer) -> int:
        """Allocate after both manifest versions and retained on-disk assets.

        A render preserved for crash recovery can legitimately outlive a later
        journal discard. Treat that directory as reserved so a subsequent
        render never collides with or overwrites it.
        """
        highest = max(
            layer.render_version_counter,
            max((item.version for item in layer.renders), default=0),
        )
        if self._package_path is None:
            return highest + 1
        renders_root = resolve_within_root(
            self._package_path,
            "renders",
            must_exist=True,
            expect="dir",
        )
        for child in renders_root.iterdir():
            match = re.fullmatch(r"v([0-9]+)", child.name)
            if match is not None:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    def start_background_removal_clip(
        self,
        *,
        color_policy: ProcessingColorPolicy = ProcessingColorPolicy.PREVIEW,
    ) -> bool:
        """Clip-range Background Removal → Smart Layer render commit → existing Export.

        ``color_policy`` defaults to PREVIEW (viewer-look bake). Pass SOURCE for
        look-independent final/host RGB.
        """
        try:
            color_policy = validate_render_color_policy(color_policy)
        except MediaReadError as exc:
            self.error_occurred.emit(str(exc))
            return False
        prepared = self._prepare_render_operation(check_provider=True)
        if prepared is None:
            return False

        shot = self.active_shot
        assert shot is not None and shot.smart_layers and self._package_path is not None
        layer = shot.smart_layers[0]
        sources = list(prepared.clip.sources)
        # Re-check coverage immediately before staging — never partially create render state.
        expected_frames = shot.range_end - shot.range_start + 1
        if len(dict(sources)) < expected_frames:
            self.error_occurred.emit(
                "Mask source collection changed and no longer covers the shot range. "
                "Propagate and validate again before Process Clip (Background Removal)."
            )
            return False
        if shot.media.source_path is None:
            self.error_occurred.emit("Source media is not linked.")
            return False

        try:
            render_version = self._next_render_version(layer)
        except (OSError, UnsafePackagePathError) as exc:
            self.error_occurred.emit(f"Could not allocate a render version: {exc}")
            return False
        package_path = self._package_path
        shot_snapshot = shot.model_copy(deep=True)
        layer_id = layer.id
        layer_version = layer.version
        media_path = Path(shot.media.source_path)
        staging_path = package_path / "renders" / f".staging_bg_v{render_version:04d}_{uuid4().hex}"
        color_meta = build_render_color_metadata(
            color_policy,
            display_transform=(
                (self._display_transform or LegacyDisplayTransform())
                if color_policy is ProcessingColorPolicy.PREVIEW
                else None
            ),
        )

        recipe = prepared.clip.recipe
        color_meta["alpha_extraction_mode"] = recipe.mode

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            generated: list[ExtractionPreview] = []
            total = len(sources)
            total_started = perf_counter()
            effective_record: AlphaExtractionRecord | None = None
            decode_stats: RangeDecodeStats | None = None
            extraction_seconds = 0.0
            staging_lease: ActiveDirectoryLease | None = None
            try:
                staging_lease = ActiveDirectoryLease.create(
                    staging_path,
                    purpose=_RENDER_PUBLISH_LEASE_PURPOSE,
                )
                try:
                    service = self._background_removal(recipe)
                except VideoExtractionError as exc:
                    raise RuntimeError(f"{exc.code}: {exc.message}") from exc
                report(0, total + 1, "Decoding selected clip range")
                decoded, decode_stats = decode_frame_range(
                    self._frame_decoder,
                    self._media_reader,
                    media_path,
                    shot_snapshot.range_start,
                    shot_snapshot.range_end,
                    policy=color_policy,
                    should_cancel=cancel_event.is_set,
                    report_progress=lambda current, expected, message: report(
                        current,
                        total + expected,
                        message,
                    ),
                )
                if cancel_event.is_set():
                    self._discard_render_staging(staging_path, staging_lease)
                    return None
                extract_started = perf_counter()
                def stage_frame(extracted: FrameExtractionOutput) -> str:
                    reference = f"frame_{extracted.frame_number:06d}.png"
                    self._preview_store.save(staging_path, reference, extracted.rgba)
                    return reference

                executed = execute_prepared_alpha(
                    prepared,
                    service,
                    current_context=self._current_render_context,
                    read_frame=decoded.__getitem__,
                    read_mask=lambda reference: self._mask_store.load(package_path, reference),
                    stage_frame=stage_frame,
                    should_cancel=cancel_event.is_set,
                    report_progress=report,
                )
                clip_result = executed.extraction
                generated = list(clip_result.frames)
                effective_record = clip_result.alpha_extraction
                color_meta["alpha_extraction"] = clip_result.diagnostics
                extraction_seconds = perf_counter() - extract_started
                if cancel_event.is_set():
                    self._discard_render_staging(staging_path, staging_lease)
                    return None
                write_render_color_metadata(staging_path, color_meta)
            except Exception:
                if staging_lease is not None:
                    self._discard_render_staging(staging_path, staging_lease)
                raise
            finally:
                if decode_stats is not None:
                    self.last_clip_decode_diagnostics = ClipDecodeDiagnostics(
                        range_size=decode_stats.range_size,
                        cache_hits=decode_stats.cache_hits,
                        decoder_opens=decode_stats.decoder_opens,
                        decoded_frames=decode_stats.decoded_frames,
                        decode_seconds=decode_stats.decode_seconds,
                        extraction_seconds=extraction_seconds,
                        total_seconds=perf_counter() - total_started,
                        frame_order=decode_stats.frame_order,
                    )
            return SmartLayerRenderJobOutput(
                shot_id=shot_snapshot.id,
                layer_id=layer_id,
                layer_version=layer_version,
                render_version=render_version,
                staging_path=staging_path,
                frames=tuple(generated),
                color_policy_metadata=dict(color_meta),
                staging_lease=staging_lease,
                alpha_extraction=effective_record,
                requested_recipe=recipe,
                frame_range=(shot_snapshot.range_start, shot_snapshot.range_end),
                prepared_operation=prepared,
            )

        if not self._jobs.start("background_removal_clip", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def start_smart_layer_render(
        self,
        *,
        color_policy: ProcessingColorPolicy = ProcessingColorPolicy.PREVIEW,
    ) -> bool:
        if self.alpha_extraction_mode != "mask_refine":
            return self.start_background_removal_clip(color_policy=color_policy)
        prepared = self._prepare_render_operation(check_provider=False)
        if prepared is None:
            return False
        try:
            color_policy = validate_render_color_policy(color_policy)
        except MediaReadError as exc:
            self.error_occurred.emit(str(exc))
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self.error_occurred.emit("No Smart Layer is available for rendering.")
            return False
        layer = shot.smart_layers[0]
        sources = list(prepared.clip.sources)
        try:
            render_version = self._next_render_version(layer)
        except (OSError, UnsafePackagePathError) as exc:
            self.error_occurred.emit(f"Could not allocate a render version: {exc}")
            return False
        package_path = self._package_path
        shot_snapshot = shot.model_copy(deep=True)
        layer_id = layer.id
        layer_version = layer.version
        staging_path = package_path / "renders" / f".staging_v{render_version:04d}_{uuid4().hex}"
        color_meta = build_render_color_metadata(
            color_policy,
            display_transform=(
                (self._display_transform or LegacyDisplayTransform())
                if color_policy is ProcessingColorPolicy.PREVIEW
                else None
            ),
        )

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            generated: list[ExtractionPreview] = []
            total = len(sources)
            staging_lease: ActiveDirectoryLease | None = None
            try:
                staging_lease = ActiveDirectoryLease.create(
                    staging_path,
                    purpose=_RENDER_PUBLISH_LEASE_PURPOSE,
                )
                if shot_snapshot.media.source_path is None:
                    raise ValueError("Source media is not linked.")
                media_path = Path(shot_snapshot.media.source_path)
                report(0, total + 1, "Decoding selected clip range")
                decoded, _stats = decode_frame_range(
                    self._frame_decoder,
                    self._media_reader,
                    media_path,
                    shot_snapshot.range_start,
                    shot_snapshot.range_end,
                    policy=color_policy,
                    should_cancel=cancel_event.is_set,
                    report_progress=lambda current, expected, message: report(
                        current,
                        total + expected,
                        message,
                    ),
                )
                if cancel_event.is_set():
                    self._discard_render_staging(staging_path, staging_lease)
                    return None
                def stage_frame(extracted: FrameExtractionOutput) -> str:
                    reference = f"frame_{extracted.frame_number:06d}.png"
                    self._preview_store.save(staging_path, reference, extracted.rgba)
                    return reference

                executed = execute_prepared_alpha(
                    prepared, DirectMaskExtractionService(),
                    current_context=self._current_render_context,
                    read_frame=decoded.__getitem__,
                    read_mask=lambda reference: self._mask_store.load(package_path, reference),
                    stage_frame=stage_frame,
                    should_cancel=cancel_event.is_set,
                    report_progress=report,
                )
                generated = list(executed.extraction.frames)
                if cancel_event.is_set():
                    self._discard_render_staging(staging_path, staging_lease)
                    return None
                write_render_color_metadata(staging_path, color_meta)
            except Exception:
                if staging_lease is not None:
                    self._discard_render_staging(staging_path, staging_lease)
                raise
            return SmartLayerRenderJobOutput(
                shot_id=shot_snapshot.id,
                layer_id=layer_id,
                layer_version=layer_version,
                render_version=render_version,
                staging_path=staging_path,
                frames=tuple(generated),
                color_policy_metadata=dict(color_meta),
                staging_lease=staging_lease,
                requested_recipe=shot_snapshot.smart_layers[0].alpha_extraction_recipe,
                frame_range=(shot_snapshot.range_start, shot_snapshot.range_end),
                prepared_operation=prepared,
                alpha_extraction=executed.extraction.alpha_extraction,
            )

        if not self._jobs.start("smart_layer_render", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def _processing_context(self) -> tuple[int, Path | None, str]:
        # Include the project instance so reopening an identical package also
        # invalidates pending work. Frame scrubbing is ephemeral and is excluded.
        return (
            id(self._project),
            self._package_path,
            self._project.model_dump_json() if self._project is not None else "",
        )

    def _job_started(self, name: str) -> None:
        if name == "bidirectional_propagation":
            self.last_propagation_diagnostics = None
        self._processing_snapshot = self._processing_context()
        self.processing_started.emit(name)

    @staticmethod
    def _discard_render_staging(
        staging_path: Path,
        lease: ActiveDirectoryLease | None,
    ) -> None:
        if lease is None:
            logger.warning(
                "Preserved unverified render staging without an ownership lease: %s",
                staging_path,
            )
            return
        if not lease.remove_directory(staging_path):
            logger.warning(
                "Could not remove leased render staging without an identity mismatch: %s",
                staging_path,
            )

    def _discard_render_output(self, output: SmartLayerRenderJobOutput) -> None:
        self._discard_render_staging(output.staging_path, output.staging_lease)

    def _job_discarded(self, raw_result: object) -> None:
        result = cast(JobResult[object], raw_result)
        if isinstance(result.value, SmartLayerRenderJobOutput):
            self._discard_render_output(result.value)

    def _job_completed(self, raw_result: object) -> None:
        result = cast(JobResult[object], raw_result)
        snapshot = self._processing_snapshot
        # Clear before dispatch: depth completion can synchronously start SAM,
        # whose new snapshot must survive the outer completion callback.
        self._processing_snapshot = None
        if snapshot is not None and snapshot != self._processing_context():
            self._job_discarded(result)
            self._job_failed(
                result.name,
                "Project state changed during processing; the result was discarded. "
                "Run the operation again with the current project and guidance.",
            )
            return
        if result.name == "bidirectional_propagation":
            propagated = cast(PropagationJobOutput | None, result.value)
            if propagated is not None:
                committed = self._commit_propagation(
                    list(propagated.mask_results),
                    list(propagated.skeleton_results),
                    requested_frames=propagated.requested_frames,
                    duplicate_frames=propagated.duplicate_frames,
                    duration_seconds=propagated.duration_seconds,
                )
                if committed is None:
                    self.processing_failed.emit(
                        result.name,
                        "Propagation results could not be committed to the project.",
                    )
                    return
        elif result.name == "interactive_hypothesis":
            hypothesis_output = cast(HypothesisJobOutput | None, result.value)
            shot = self.active_shot
            if hypothesis_output is not None and shot is not None:
                if (
                    shot.id == hypothesis_output.shot_id
                    and shot.master_frame == hypothesis_output.master_frame
                ):
                    if self._commit_hypothesis(hypothesis_output.result) is None:
                        self.processing_failed.emit(
                            result.name,
                            "Object hypothesis could not be committed to the project.",
                        )
                        return
                else:
                    self.error_occurred.emit(
                        "Shot state changed during processing; the hypothesis was discarded."
                    )
                    self.processing_failed.emit(
                        result.name,
                        "Shot state changed before the hypothesis could be committed.",
                    )
                    return
            elif hypothesis_output is not None:
                self.processing_failed.emit(
                    result.name,
                    "No active shot exists for the completed hypothesis.",
                )
                return
        elif result.name == "skeleton_retracking":
            retracking = cast(SkeletonRetrackingJobOutput | None, result.value)
            if retracking is not None and not self._commit_skeleton_retracking(retracking):
                self.processing_failed.emit(
                    result.name,
                    "Pose retracking results could not be committed to the project.",
                )
                return
        elif result.name == "skeleton_fusion_detection":
            detection = cast(SkeletonFusionDetectionJobOutput | None, result.value)
            if detection is not None and not self._commit_skeleton_fusion_detection(detection):
                self.processing_failed.emit(
                    result.name,
                    "Detected pose could not be committed for artist review.",
                )
                return
        elif result.name == "smart_layer_render":
            render_output = cast(SmartLayerRenderJobOutput | None, result.value)
            if render_output is not None and not self._commit_smart_layer_render(render_output):
                self.processing_failed.emit(
                    result.name,
                    "Rendered frames could not be committed to the project.",
                )
                return
        elif result.name == "background_removal_clip":
            render_output = cast(SmartLayerRenderJobOutput | None, result.value)
            if render_output is not None and not self._commit_smart_layer_render(render_output):
                self.processing_failed.emit(
                    result.name,
                    "Processed clip frames could not be committed to the project.",
                )
                return
        elif result.name == "background_removal_preview":
            preview = cast(tuple[str, int, NDArray[np.uint8]] | None, result.value)
            if preview is not None:
                _label, frame_number, rgba = preview
                self.background_removal_preview_ready.emit(frame_number, rgba)
        elif result.name == "smart_layer_export":
            export_path = cast(Path | str | None, result.value)
            if export_path is not None:
                self.smart_layer_export_ready.emit(str(export_path))
        elif result.name == "depth_analysis":
            depth_output = cast(DepthAnalysisJobOutput | None, result.value)
            if depth_output is not None:
                self._commit_depth_analysis(depth_output)
        self.processing_finished.emit(result.name)

    def _commit_depth_analysis(self, output: DepthAnalysisJobOutput) -> None:
        shot = self.active_shot
        if shot is None or shot.id != output.shot_id:
            self.error_occurred.emit(
                "Shot state changed during depth analysis; the result was discarded."
            )
            self._fail_one_click("Shot state changed during depth analysis")
            return
        if str(shot.media.fingerprint) != str(output.media_fingerprint):
            self.error_occurred.emit(
                "Media identity changed during depth analysis; the result was discarded."
            )
            self._fail_one_click("Shot state changed during depth analysis")
            return
        self._last_depth_frame = output.depth_frame
        self._clear_depth_region_silent()
        self.depth_analysis_ready.emit(output.depth_frame)
        if self._one_click_pending is not None:
            self._run_one_click_after_depth(output.depth_frame)

    def _job_cancelled(self, name: str) -> None:
        self._processing_snapshot = None
        self.processing_cancelled.emit(name)
        if name == "depth_analysis":
            self.depth_analysis_cancelled.emit()
        if self._one_click_pending is not None or self._selection_extend_active:
            self._clear_one_click_pending(status=ONE_CLICK_STATUS_CANCELLED)

    def _commit_skeleton_fusion_detection(
        self,
        output: SkeletonFusionDetectionJobOutput,
    ) -> bool:
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return False
        layer = shot.smart_layers[0]
        if (
            shot.id != output.shot_id
            or layer.id != output.layer_id
            or layer.version != output.layer_version
        ):
            self.error_occurred.emit(
                "Smart Layer changed during automatic pose detection; the result was discarded."
            )
            return False
        return (
            self.propose_skeleton_fusion(
                frame_number=output.frame_number,
                detected_skeleton=output.result.skeleton,
                joint_confidences=output.result.joint_confidences,
                depth_confidences=output.result.depth_confidences,
                provenance=output.result.provenance,
                joint_depths=output.result.joint_depths,
            )
            is not None
        )

    def _commit_skeleton_retracking(self, output: SkeletonRetrackingJobOutput) -> bool:
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return False
        layer = shot.smart_layers[0]
        if (
            shot.id != output.shot_id
            or layer.id != output.layer_id
            or layer.version != output.layer_version
        ):
            self.error_occurred.emit(
                "Smart Layer changed during pose retracking; the result was discarded."
            )
            return False
        assert self._project is not None
        project_before_retracking = self._project.model_copy(deep=True)
        correction_frames = {item.frame_number for item in layer.skeleton_corrections}
        results = [item for item in output.results if item.frame_number not in correction_frames]
        results.extend(
            SkeletonTrackingResult(
                frame_number=correction.frame_number,
                skeleton=correction.skeleton.model_copy(deep=True),
                confidence=1.0,
                provenance=self._artist_skeleton_provenance(),
            )
            for correction in layer.skeleton_corrections
        )
        results.sort(key=lambda item: item.frame_number)
        layer.temporal_skeleton_observations = [
            TemporalSkeletonObservation(
                frame_number=item.frame_number,
                skeleton=item.skeleton,
                confidence=item.confidence,
                provenance=item.provenance,
            )
            for item in results
        ]
        by_frame = {item.frame_number: item for item in results}
        for observation in layer.temporal_observations:
            skeleton_result = by_frame.get(observation.frame_number)
            observation.skeleton_confidence = (
                skeleton_result.confidence if skeleton_result is not None else None
            )
            observation.skeleton_provenance = (
                skeleton_result.provenance if skeleton_result is not None else None
            )
            if observation.mask_confidence is not None:
                observation.confidence = self._fused_identity_confidence(
                    observation.mask_confidence,
                    observation.skeleton_confidence,
                )
        refresh_temporal_lifecycle(
            layer,
            master_frame=shot.master_frame,
            confidence_threshold=self.identity_confidence_threshold,
        )
        for frame_result in layer.frame_results:
            frame_observation = next(
                (
                    item
                    for item in layer.temporal_observations
                    if item.frame_number == frame_result.frame_number
                ),
                None,
            )
            if frame_observation is not None:
                update_frame_confidence_state(
                    frame_result,
                    confidence=frame_observation.confidence,
                    correction_threshold=self.identity_confidence_threshold,
                )
        layer.version += 1
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_retracking)
            self._publish_save_failure(save_outcome)
            return False
        self.skeleton_retracking_ready.emit(layer.temporal_skeleton_observations)
        return True

    def _commit_smart_layer_render(self, output: SmartLayerRenderJobOutput) -> bool:
        if (
            output.staging_lease is None
            or not output.staging_lease.active
            or not output.staging_lease.owns_directory(output.staging_path)
        ):
            self._discard_render_output(output)
            self.error_occurred.emit(
                "Could not commit Smart Layer render: staging ownership could not be verified."
            )
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            self._discard_render_output(output)
            return False
        if output.prepared_operation is not None:
            try:
                if self._project is None:
                    raise RenderOperationError("No active project for render publication.")
                output.prepared_operation.validate_current(
                    self._project, self._render_session_key(),
                )
                if (
                    output.shot_id != output.prepared_operation.shot_id
                    or output.layer_id != output.prepared_operation.layer_id
                    or output.layer_version != output.prepared_operation.layer_version
                    or output.frame_range != (
                        output.prepared_operation.clip.frame_start,
                        output.prepared_operation.clip.frame_end,
                    )
                    or output.requested_recipe != output.prepared_operation.clip.recipe
                    or tuple((item.frame_number, item.mask_reference) for item in output.frames)
                    != output.prepared_operation.clip.sources
                ):
                    raise RenderOperationError("Render result does not match its prepared request.")
            except RenderOperationError as exc:
                self._discard_render_output(output)
                self.error_occurred.emit(str(exc))
                return False
        layer = shot.smart_layers[0]
        problem = validate_render_commit(
            shot=shot, layer=layer,
            shot_id=output.shot_id, layer_id=output.layer_id,
            layer_version=output.layer_version, requested_recipe=output.requested_recipe,
            frames=output.frames, frame_range=output.frame_range,
        )
        if problem is not None:
            self._discard_render_output(output)
            self.error_occurred.emit(problem.message)
            return False
        final_relative = f"renders/v{output.render_version:04d}"
        try:
            final_path = resolve_within_root(self._package_path, final_relative)
        except UnsafePackagePathError as exc:
            self._discard_render_output(output)
            self.error_occurred.emit(f"Could not commit Smart Layer render: {exc}")
            return False
        lexical_final_path = self._package_path.resolve() / final_relative
        if (
            lexical_final_path.is_symlink()
            or lexical_final_path.exists()
            or final_path != lexical_final_path
        ):
            self._discard_render_output(output)
            self.error_occurred.emit(
                f"Could not commit Smart Layer render: {final_relative} is already reserved."
            )
            return False
        try:
            final_path.parent.mkdir(parents=True, exist_ok=True)
            output.staging_path.replace(final_path)
        except OSError as exc:
            self._discard_render_output(output)
            self.error_occurred.emit(f"Could not commit Smart Layer render: {exc}")
            return False
        try:
            # Ensure color policy sidecar exists (staging write may be absent on older jobs).
            if output.color_policy_metadata:
                write_render_color_metadata(final_path, output.color_policy_metadata)
            elif not (final_path / "color_policy.json").is_file():
                write_render_color_metadata(
                    final_path,
                    build_render_color_metadata(
                        ProcessingColorPolicy.PREVIEW,
                        display_transform=self._display_transform,
                    ),
                )
            frames = [
                item.model_copy(
                    update={"image_reference": f"{final_relative}/{item.image_reference}"}
                )
                for item in output.frames
            ]
            render = SmartLayerRender(
                version=output.render_version,
                alpha_extraction=output.alpha_extraction,
                source_layer_version=output.layer_version,
                frame_start=frames[0].frame_number,
                frame_end=frames[-1].frame_number,
                frames=frames,
                checksums={
                    item.image_reference: self._sha256(
                        resolve_within_root(
                            self._package_path,
                            item.image_reference,
                            must_exist=True,
                            expect="file",
                        )
                    )
                    for item in frames
                },
            )
        except Exception as exc:
            self._discard_render_staging(final_path, output.staging_lease)
            logger.exception("Could not finalize Smart Layer render")
            self.error_occurred.emit(f"Could not commit Smart Layer render: {exc}")
            return False
        if not output.staging_lease.detach_marker(marker_directory=final_path):
            self._discard_render_staging(final_path, output.staging_lease)
            self.error_occurred.emit(
                "Could not commit Smart Layer render: staging lease marker changed."
            )
            return False
        previous_counter = layer.render_version_counter
        previous_color_policy = self._last_render_color_policy
        if output.color_policy_metadata:
            policy_value = output.color_policy_metadata.get("color_policy")
            retained_color_policy = str(policy_value) if policy_value is not None else None
        else:
            retained_color_policy = ProcessingColorPolicy.PREVIEW.value
        layer.renders.append(render)
        layer.render_version_counter = render.version
        self._last_render_color_policy = retained_color_policy
        save_outcome = self._save_current(pre_recovery_sync_paths=(final_relative,))
        if not save_outcome:
            if not save_outcome.recovery_committed:
                layer.renders.pop()
                layer.render_version_counter = previous_counter
                self._last_render_color_policy = previous_color_policy
                self._discard_render_staging(final_path, output.staging_lease)
            else:
                output.staging_lease.release(marker_directory=final_path)
            self._publish_save_failure(save_outcome)
            return False
        output.staging_lease.release(marker_directory=final_path)
        self.smart_layer_render_ready.emit(render)
        return True

    @staticmethod
    def _sha256(path: Path) -> str:
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    def verify_smart_layer_render(self, version: int | None = None) -> RenderIntegrityReport:
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            report = RenderIntegrityReport(version or 0, False, 0, ("No active Smart Layer.",))
            self.render_integrity_ready.emit(report)
            return report
        layer = shot.smart_layers[0]
        render = (
            next((item for item in layer.renders if item.version == version), None)
            if version is not None
            else (layer.renders[-1] if layer.renders else None)
        )
        if render is None:
            report = RenderIntegrityReport(
                version or 0, False, 0, ("Requested render version does not exist.",)
            )
            self.render_integrity_ready.emit(report)
            return report
        report = self._verify_render_assets(self._package_path, render)
        self.render_integrity_ready.emit(report)
        return report

    def _verify_render_assets(
        self, package_path: Path, render: SmartLayerRender
    ) -> RenderIntegrityReport:
        checked, issues = verify_render_assets(package_path, render)
        return RenderIntegrityReport(render.version, not issues, checked, issues)

    def set_render_protected(self, version: int, protected: bool) -> bool:
        if self._reject_state_switch_while_processing("changing render protection"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return False
        render = next(
            (item for item in shot.smart_layers[0].renders if item.version == version), None
        )
        if render is None:
            self.error_occurred.emit(f"Smart Layer render v{version} does not exist.")
            return False
        previous = render.protected
        render.protected = protected
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            if not save_outcome.recovery_committed:
                render.protected = previous
            self._publish_save_failure(save_outcome)
            return False
        self.render_protection_changed.emit(version, protected)
        return True

    def compare_render_versions(
        self, base_version: int, target_version: int
    ) -> RenderComparisonReport | None:
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return None
        renders = {item.version: item for item in shot.smart_layers[0].renders}
        base = renders.get(base_version)
        target = renders.get(target_version)
        if base is None or target is None:
            self.error_occurred.emit("Both Smart Layer render versions must exist for comparison.")
            return None

        def checksums_by_frame(render: SmartLayerRender) -> dict[int, str | None]:
            return {
                frame.frame_number: render.checksums.get(frame.image_reference)
                for frame in render.frames
            }

        base_checksums = checksums_by_frame(base)
        target_checksums = checksums_by_frame(target)
        base_frames = set(base_checksums)
        target_frames = set(target_checksums)
        shared = base_frames & target_frames
        changed = tuple(
            sorted(frame for frame in shared if base_checksums[frame] != target_checksums[frame])
        )
        added = tuple(sorted(target_frames - base_frames))
        removed = tuple(sorted(base_frames - target_frames))
        report = RenderComparisonReport(
            base_version=base_version,
            target_version=target_version,
            identical=not changed and not added and not removed,
            shared_frames=len(shared),
            added_frames=added,
            removed_frames=removed,
            changed_frames=changed,
        )
        self.render_comparison_ready.emit(report)
        return report

    def inspect_smart_layer_render(self, version: int) -> RenderAuditReport | None:
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            return None
        render = next(
            (item for item in shot.smart_layers[0].renders if item.version == version), None
        )
        if render is None:
            self.error_occurred.emit(f"Smart Layer render v{version} does not exist.")
            return None
        integrity = self.verify_smart_layer_render(version)
        storage_bytes = 0
        for frame in render.frames:
            try:
                path = resolve_within_root(
                    self._package_path,
                    frame.image_reference,
                    must_exist=True,
                    expect="file",
                )
            except UnsafePackagePathError:
                continue
            storage_bytes += path.stat().st_size
        return RenderAuditReport(
            version=render.version,
            source_layer_version=render.source_layer_version,
            frame_start=render.frame_start,
            frame_end=render.frame_end,
            frame_count=len(render.frames),
            storage_bytes=storage_bytes,
            protected=render.protected,
            integrity_valid=integrity.valid,
            issues=integrity.issues,
            created_at=render.created_at.isoformat(),
        )

    def delete_smart_layer_render(self, version: int) -> bool:
        if self._reject_state_switch_while_processing("deleting a Smart Layer render"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            return False
        layer = shot.smart_layers[0]
        render = next((item for item in layer.renders if item.version == version), None)
        if render is None:
            self.error_occurred.emit(f"Smart Layer render v{version} does not exist.")
            return False
        if render.protected:
            self.error_occurred.emit(
                f"Smart Layer render v{version} is protected. Unprotect it before deletion."
            )
            return False
        if not render.frames:
            self.error_occurred.emit(f"Smart Layer render v{version} has no frame assets.")
            return False

        relative_directories = {Path(frame.image_reference).parent for frame in render.frames}
        if len(relative_directories) != 1:
            self.error_occurred.emit("Render assets do not share a safe version directory.")
            return False
        relative_directory = relative_directories.pop()
        expected_directory = Path("renders") / f"v{render.version:04d}"
        if relative_directory != expected_directory:
            self.error_occurred.emit(
                "Render assets do not match the version directory recorded by the manifest."
            )
            return False
        lexical_render_path = self._package_path.resolve() / relative_directory
        if lexical_render_path.is_symlink():
            self.error_occurred.emit("Render version directory is a symbolic link and is unsafe.")
            return False
        try:
            render_path = resolve_within_root(
                self._package_path,
                relative_directory.as_posix(),
                must_exist=True,
                expect="dir",
            )
            renders_root = resolve_within_root(
                self._package_path,
                "renders",
                must_exist=True,
                expect="dir",
            )
        except UnsafePackagePathError:
            self.error_occurred.emit("Render version directory is missing or unsafe to delete.")
            return False
        if render_path != lexical_render_path or render_path.parent != renders_root:
            self.error_occurred.emit("Render version directory is missing or unsafe to delete.")
            return False

        def layer_asset_references(
            candidate_layer: SmartLayer,
        ) -> list[str]:
            references: list[str] = []
            confirmed = candidate_layer.object_identity.confirmed_subject_reference
            if confirmed is not None:
                references.append(confirmed)
            references.extend(item.payload_reference for item in candidate_layer.evidence_history)
            references.extend(item.mask_reference for item in candidate_layer.frame_results)
            references.extend(item.mask_reference for item in candidate_layer.mask_corrections)
            references.extend(
                item.replaced_observation.mask_reference
                for item in candidate_layer.mask_corrections
                if item.replaced_observation is not None
                and item.replaced_observation.mask_reference is not None
            )
            references.extend(
                item.mask_reference
                for item in candidate_layer.temporal_observations
                if item.mask_reference is not None
            )
            for preview in candidate_layer.extraction_previews:
                references.extend((preview.image_reference, preview.mask_reference))
            for candidate_render in candidate_layer.renders:
                if candidate_render is render:
                    continue
                for preview in candidate_render.frames:
                    references.extend((preview.image_reference, preview.mask_reference))
                references.extend(candidate_render.checksums)
            return references

        assert self._project is not None
        for sequence in self._project.sequences:
            for project_shot in sequence.shots:
                project_references = [project_shot.media.relative_path]
                for other_layer in project_shot.smart_layers:
                    project_references.extend(layer_asset_references(other_layer))
                for reference in project_references:
                    try:
                        other_path = resolve_within_root(
                            self._package_path,
                            reference,
                        )
                    except UnsafePackagePathError:
                        self.error_occurred.emit(
                            "Another manifest entry contains an unsafe asset reference; "
                            "deletion was refused."
                        )
                        return False
                    lexical_other_path = self._package_path.resolve() / Path(
                        reference.replace("\\", "/")
                    )
                    if (
                        lexical_other_path == lexical_render_path
                        or lexical_other_path.is_relative_to(lexical_render_path)
                        or other_path == render_path
                        or other_path.is_relative_to(render_path)
                    ):
                        self.error_occurred.emit(
                            "Render version directory contains assets referenced by "
                            "another manifest entry and cannot be deleted."
                        )
                        return False

        render_index = layer.renders.index(render)
        previous_color_policy = self._last_render_color_policy
        deletion_lease = ActiveDirectoryLease.try_claim_existing(
            render_path,
            required_purposes=_RENDER_RETIREMENT_LEASE_PURPOSES,
        )
        if deletion_lease is None:
            try:
                deletion_lease = ActiveDirectoryLease.attach_existing(
                    render_path,
                    purpose=_RENDER_DELETION_LEASE_PURPOSE,
                )
            except OSError as exc:
                self.error_occurred.emit(
                    f"Render version directory could not be reserved for deletion: {exc}"
                )
                return False
        layer.renders.pop(render_index)
        self._last_render_color_policy = self._peek_last_render_color_policy(shot)
        marker_reference = (relative_directory / ".nova-active.lock").as_posix()
        save_outcome = self._save_current(pre_recovery_sync_paths=(marker_reference,))
        if not save_outcome:
            if not save_outcome.recovery_committed:
                layer.renders.insert(render_index, render)
                self._last_render_color_policy = previous_color_policy
                deletion_lease.release(marker_directory=render_path)
            else:
                # Keep the canonical inactive marker as durable cleanup
                # authority until the artist restores or discards recovery.
                deletion_lease.release(remove_marker=False)
            self._publish_save_failure(save_outcome)
            return False
        # Saving replaces the complete package tree. The pre-save lease pins
        # the old inode, while its durable marker is copied into the new
        # canonical render directory. Drop the old descriptor and claim that
        # copied marker before removing the newly published inode.
        deletion_lease.release(remove_marker=False)
        cleanup_lease = ActiveDirectoryLease.try_claim_existing(
            render_path,
            required_purposes=_RENDER_RETIREMENT_LEASE_PURPOSES,
        )
        try:
            removed = (
                cleanup_lease.remove_directory(render_path) if cleanup_lease is not None else False
            )
        except Exception:
            logger.warning(
                "Render manifest deletion committed but asset cleanup failed: %s",
                render_path,
                exc_info=True,
            )
        else:
            if not removed:
                logger.warning(
                    "Render manifest deletion committed but leased asset cleanup "
                    "was preserved for retry: %s",
                    render_path,
                )
            else:
                try:
                    directory_durability_barrier(renders_root)
                except (OSError, PersistenceDurabilityError):
                    # The manifest deletion is already authoritative and cannot be
                    # rolled back safely. The retired cleanup lifecycle records any
                    # remaining directory for a later retry.
                    logger.warning(
                        "Render assets were removed but directory durability could "
                        "not be confirmed: %s",
                        render_path,
                        exc_info=True,
                    )
        self.render_deleted.emit(version)
        return True

    def export_benchmark_case(
        self, output_directory: Path, case_id: str, *, minimum_iou: float = 0.85
    ) -> DatasetExport | None:
        if self._package_path is None:
            self.error_occurred.emit("Save the project before exporting a benchmark case.")
            return None
        try:
            exported = export_validated_master_case(
                self._package_path,
                output_directory,
                case_id,
                minimum_iou=minimum_iou,
                lease=self._package_lease,
            )
        except (OSError, ValueError, ProjectStoreError) as exc:
            self.error_occurred.emit(f"Could not export benchmark case: {exc}")
            return None
        self.benchmark_case_exported.emit(
            exported.case_id,
            str(exported.manifest_path),
        )
        return exported

    def export_depth_pose_case(
        self, output_directory: Path, case_id: str
    ) -> DepthPoseDatasetExport | None:
        if self._package_path is None:
            self.error_occurred.emit("Save the project before exporting a Pose QA case.")
            return None
        try:
            exported = export_case(
                self._package_path,
                output_directory,
                case_id,
                lease=self._package_lease,
            )
        except (OSError, ValueError, ProjectStoreError) as exc:
            self.error_occurred.emit(f"Could not export Pose QA case: {exc}")
            return None
        self.depth_pose_case_exported.emit(
            exported.case_id,
            str(exported.manifest_path),
            exported.ground_truth_source,
        )
        return exported

    def export_smart_layer_render(
        self,
        destination_directory: Path,
        version: int | None = None,
        *,
        format: ExportFormat | str = ExportFormat.PNG_SEQUENCE,
        should_cancel: Callable[[], bool] | None = None,
        report_progress: ProgressCallback | None = None,
    ) -> Path | None:
        """Synchronous Smart Layer export (compat). Prefer :meth:`start_smart_layer_export`."""
        try:
            path = self._execute_smart_layer_export(
                destination_directory,
                version,
                format=format,
                should_cancel=should_cancel,
                report_progress=report_progress,
            )
        except (
            OSError,
            ValueError,
            SmartLayerExportError,
            FileNotFoundError,
            MediaReadError,
        ) as exc:
            self.error_occurred.emit(f"Smart Layer export failed: {exc}")
            return None
        self.smart_layer_export_ready.emit(str(path))
        return path

    def start_smart_layer_export(
        self,
        destination_directory: Path,
        version: int | None = None,
        *,
        format: ExportFormat | str = ExportFormat.PNG_SEQUENCE,
    ) -> bool:
        """Start Smart Layer export on the ProcessingJobService worker pool (non-blocking)."""
        if self._jobs.is_running:
            self.error_occurred.emit("Another processing job is already running.")
            return False
        # Pre-validate format early so the job UI does not flash for bad ids.
        try:
            ExportFormat(str(format)) if not isinstance(format, ExportFormat) else format
        except ValueError:
            self.error_occurred.emit(f"Unsupported Smart Layer export format: {format}")
            return False
        shot = self.active_shot
        if (
            shot is None
            or not shot.smart_layers
            or self._package_path is None
            or self._project is None
        ):
            self.error_occurred.emit("No Smart Layer render is available for export.")
            return False
        try:
            snapshot = self._snapshot_smart_layer_export(format)
        except SmartLayerExportError as exc:
            self.error_occurred.emit(str(exc))
            return False
        destination = Path(destination_directory)
        export_format: ExportFormat | str = format

        def operation(cancel_event: Event, report: ProgressCallback) -> object:
            try:
                return self._execute_smart_layer_export(
                    destination,
                    version,
                    format=export_format,
                    snapshot=snapshot,
                    should_cancel=cancel_event.is_set,
                    report_progress=report,
                )
            except SmartLayerExportError as exc:
                if cancel_event.is_set() or "cancelled" in str(exc).casefold():
                    # Ensure JobWorker emits cancelled (not completed(None)).
                    cancel_event.set()
                    return None
                raise

        if not self._jobs.start("smart_layer_export", operation):
            self.error_occurred.emit("Another processing job is already running.")
            return False
        return True

    def cancel_smart_layer_export(self) -> bool:
        """Cancel a running Smart Layer export (or any active processing job)."""
        return self._jobs.cancel()

    def _snapshot_smart_layer_export(self, format: ExportFormat | str) -> SmartLayerExportSnapshot:
        shot = self.active_shot
        if shot is None or self._project is None or self._package_path is None:
            raise SmartLayerExportError("No Smart Layer render is available for export.")
        export_format = format if isinstance(format, ExportFormat) else ExportFormat(str(format))
        scene_kwargs: dict[str, object] = {}
        if export_format is ExportFormat.SCENE_OPENEXR_SEQUENCE:
            self._validate_true_scene_export_ready(shot)
            assert shot.media.source_path is not None
            diagnostics = self.display_transform_diagnostics
            input_cs = diagnostics.input_color_space if diagnostics is not None else "scene_linear"
            if self._last_resolved_color_settings is not None:
                input_cs = self._last_resolved_color_settings.input_color_space
            package = self._package_path

            def _mask_loader(reference: str) -> NDArray[np.uint8]:
                assert package is not None
                return self._mask_store.load(package, reference)

            scene_kwargs = {
                "scene_media_path": Path(shot.media.source_path),
                "scene_decoder": self._frame_decoder,
                "mask_loader": _mask_loader,
                "media_fingerprint": shot.media.fingerprint,
                "input_color_space": input_cs,
                "config_path": (diagnostics.config_path if diagnostics is not None else None),
                "config_source": (diagnostics.config_source if diagnostics is not None else None),
            }
        return SmartLayerExportSnapshot(
            self._project.model_copy(deep=True),
            shot.model_copy(deep=True),
            self._package_path,
            scene_kwargs,
        )

    def _execute_smart_layer_export(
        self,
        destination_directory: Path,
        version: int | None = None,
        *,
        format: ExportFormat | str = ExportFormat.PNG_SEQUENCE,
        should_cancel: Callable[[], bool] | None = None,
        report_progress: ProgressCallback | None = None,
        snapshot: SmartLayerExportSnapshot | None = None,
    ) -> Path:
        """Run export and return the output path. Raises on failure (no UI signals)."""
        snapshot = snapshot or self._snapshot_smart_layer_export(format)
        shot, project, package = snapshot.shot, snapshot.project, snapshot.package_path
        if not shot.smart_layers:
            raise SmartLayerExportError("No Smart Layer render is available for export.")
        layer = shot.smart_layers[0]
        if not layer.renders:
            raise SmartLayerExportError("Render the Smart Layer before exporting.")
        render = (
            next((item for item in layer.renders if item.version == version), None)
            if version is not None
            else layer.renders[-1]
        )
        if render is None:
            raise SmartLayerExportError(f"Smart Layer render v{version} does not exist.")
        integrity = self._verify_render_assets(package, render)
        if not integrity.valid:
            raise SmartLayerExportError(
                "Smart Layer render failed integrity verification and cannot be exported: "
                + "; ".join(integrity.issues)
            )
        try:
            export_format = (
                format if isinstance(format, ExportFormat) else ExportFormat(str(format))
            )
        except ValueError as exc:
            raise SmartLayerExportError(f"Unsupported Smart Layer export format: {format}") from exc
        safe_layer_name = re.sub(r"[^A-Za-z0-9_-]+", "_", layer.name).strip("_")
        export_stem = (
            f"NOVA_{safe_layer_name or 'Smart_Layer'}_v{render.version:04d}_{export_format.value}"
        )
        result = export_smart_layer_assets(
            package_path=package,
            destination_directory=destination_directory,
            export_stem=export_stem,
            render=render,
            format=export_format,
            project={"id": str(project.id), "name": project.name},
            shot={
                "id": str(shot.id),
                "name": shot.name,
                "range_start": render.frame_start,
                "range_end": render.frame_end,
                "frame_rate": shot.media.frame_rate,
                "width": shot.media.width,
                "height": shot.media.height,
            },
            smart_layer={"id": str(layer.id), "name": layer.name},
            frame_rate=shot.media.frame_rate,
            color_policy=load_render_color_metadata(package, render),
            should_cancel=should_cancel,
            report_progress=report_progress,
            # Name files by the plate's own frame numbers so Nuke needs no offset.
            source_frame_offset=(
                sequence_first_frame_number(Path(shot.media.source_path))
                if shot.media.source_path else 0
            ),
            **snapshot.scene_kwargs,  # type: ignore[arg-type]
        )
        return result.path

    def _validate_true_scene_export_ready(self, shot: Shot) -> None:
        """Raise SmartLayerExportError unless EXR sequence + OIIO + OpenEXR writer ready.

        Does not fall back to look-baked OpenEXR when True Scene is unavailable.
        """
        from nova_layer.export.scene_exr import openexr_writer_available

        if shot.media.source_path is None:
            raise SmartLayerExportError(
                "True Scene export unavailable: no media source path on the active shot. "
                "Requires an OpenEXR image sequence and OpenImageIO."
            )
        media_path = Path(shot.media.source_path)
        if not isinstance(self._media_reader, ImageSequenceReader):
            raise SmartLayerExportError(
                "True Scene export unavailable: media reader is not an image sequence. "
                "Requires an OpenEXR image sequence and OpenImageIO "
                f"(reader={type(self._media_reader).__name__})."
            )
        try:
            files = list_sequence_files(media_path)
        except Exception as exc:
            raise SmartLayerExportError(
                "True Scene export unavailable: could not list image sequence files. "
                f"Requires an OpenEXR image sequence and OpenImageIO. ({exc})"
            ) from exc
        if not files:
            raise SmartLayerExportError(
                "True Scene export unavailable: empty image sequence. "
                "Requires an OpenEXR image sequence and OpenImageIO."
            )
        if files[0].suffix.lower() != ".exr":
            raise SmartLayerExportError(
                "True Scene export unavailable: sequence is not OpenEXR "
                f"(first file suffix={files[0].suffix!r}). "
                "Requires an OpenEXR image sequence and OpenImageIO."
            )
        if _load_openimageio() is None:
            raise SmartLayerExportError(
                "True Scene export unavailable: OpenImageIO is not installed. "
                "Requires an OpenEXR image sequence and OpenImageIO."
            )
        if not openexr_writer_available():
            raise SmartLayerExportError(
                "True Scene export unavailable: OpenEXR writer is not installed. "
                "Requires the optional desktop dependency `OpenEXR`."
            )
        # Probe one scene frame to reject Pillow-only environments early.
        try:
            self._frame_decoder.get_scene_frame(media_path, 0)
        except MediaReadError as exc:
            raise SmartLayerExportError(
                "True Scene export unavailable: scene decode probe failed. "
                "Requires an OpenEXR image sequence and OpenImageIO. "
                f"({exc})"
            ) from exc

    def _job_failed(self, name: str, message: str) -> None:
        self._processing_snapshot = None
        logger.error("Processing job %s failed: %s", name, message)
        if name == "depth_analysis":
            detail = f"Depth analysis failed: {message}"
            self.error_occurred.emit(detail)
            self.processing_failed.emit(name, detail)
            self.depth_analysis_failed.emit(detail)
            self._fail_one_click(detail)
            return
        if name == "skeleton_fusion_detection":
            if "no semantic labels matching" in message:
                detail = (
                    "Automatic pose detection found no joints that match the labeled artist "
                    "skeleton. Check joint labels or the Depth/Pose detector configuration."
                )
                self.error_occurred.emit(detail)
                self.processing_failed.emit(name, detail)
                self._fail_one_click(detail)
                return
            detail = f"Automatic pose detection failed: {message}"
            self.error_occurred.emit(detail)
            self.processing_failed.emit(name, detail)
            self._fail_one_click(detail)
            return
        if name == "smart_layer_export":
            detail = f"Smart Layer export failed: {message}"
            self.error_occurred.emit(detail)
            self.processing_failed.emit(name, detail)
            return
        detail = f"{name} failed: {message}"
        self.error_occurred.emit(detail)
        self.processing_failed.emit(name, detail)
        if name == "interactive_hypothesis" or self._one_click_pending is not None:
            self._fail_one_click(
                f"Interactive segmentation failed: {message}"
                if name == "interactive_hypothesis"
                else detail
            )

    def validation_previews(
        self,
    ) -> list[tuple[FrameResult, NDArray[np.uint8], NDArray[np.uint8]]]:
        shot = self.active_shot
        if (
            shot is None
            or not shot.smart_layers
            or self._package_path is None
            or shot.media.source_path is None
        ):
            return []
        previews: list[tuple[FrameResult, NDArray[np.uint8], NDArray[np.uint8]]] = []
        ordered_results = sorted(
            shot.smart_layers[0].frame_results,
            key=lambda item: item.frame_number,
        )
        for result in ordered_results:
            try:
                frame = self._frame_decoder.get_preview_frame(
                    Path(shot.media.source_path), result.frame_number
                )
                mask = self._mask_store.load(self._package_path, result.mask_reference)
            except (MediaReadError, MaskStoreError, OSError, ValueError) as exc:
                self.error_occurred.emit(str(exc))
                return []
            previews.append((result, frame, mask))
        return previews

    def correction_preview(
        self, frame_number: int
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]] | None:
        """Read a propagated frame and its active mask for artist correction."""
        shot = self.active_shot
        if (
            shot is None
            or not shot.smart_layers
            or self._package_path is None
            or shot.media.source_path is None
            or frame_number == shot.master_frame
            or not shot.range_start <= frame_number <= shot.range_end
        ):
            return None
        reference = self.confirmed_mask_reference_for_frame(frame_number)
        if reference is None:
            self.error_occurred.emit(f"No propagated mask exists for frame {frame_number}.")
            return None
        try:
            frame = self._frame_decoder.get_preview_frame(
                Path(shot.media.source_path), frame_number
            )
            mask = self._mask_store.load(self._package_path, reference)
        except (MediaReadError, MaskStoreError, OSError, ValueError) as exc:
            self.error_occurred.emit(str(exc))
            return None
        if mask.shape != frame.shape[:2]:
            self.error_occurred.emit("Correction preview mask dimensions do not match the frame.")
            return None
        return frame, mask

    def set_validation_state(self, frame_number: int, state: ValidationState) -> bool:
        if self._reject_state_switch_while_processing("changing validation state"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            return False
        layer = shot.smart_layers[0]
        result = next(
            (item for item in layer.frame_results if item.frame_number == frame_number),
            None,
        )
        if result is None:
            self.error_occurred.emit(f"No validation result exists for frame {frame_number}.")
            return False

        layer_before_validation = layer.model_copy(deep=True)
        reasoning = record_validation_decision(
            layer,
            frame_result=result,
            state=state,
        )

        all_accepted = (
            validation_anchor_problem(shot, layer) is None
            and all(
                item.validation_state == ValidationState.ACCEPTED
                for item in layer.frame_results
            )
        )
        generated_previews: list[tuple[int, NDArray[np.uint8], str]] = []
        generated_preview_assets: list[MaterializedProjectAsset] = []
        if all_accepted:
            coverage_ok, coverage_reason = self._full_range_mask_coverage(shot, layer)
            if not coverage_ok:
                self.error_occurred.emit("Cannot complete validation: " + coverage_reason)
                # Do not mark VALIDATED when full-range coverage is incomplete.
            else:
                complete_validation(layer, reasoning=reasoning)
                try:
                    created = self._create_extraction_previews(
                        shot,
                        layer,
                        created_assets_out=generated_preview_assets,
                    )
                except Exception:
                    shot.smart_layers[0] = layer_before_validation
                    raise
                if created is None:
                    shot.smart_layers[0] = layer_before_validation
                    return False
                generated_previews = created

        save_outcome = self._save_current(
            pre_recovery_sync_paths=(asset.reference for asset in generated_preview_assets)
        )
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_validation
                discard_uncommitted_assets(generated_preview_assets)
            self._publish_save_failure(save_outcome)
            return False
        for preview_frame, rgba, reference in generated_previews:
            self.extraction_preview_ready.emit(preview_frame, rgba, reference)
        self.validation_state_changed.emit(layer.frame_results)
        return True

    def _full_range_mask_coverage(self, shot: Shot, layer: SmartLayer) -> tuple[bool, str]:
        """Require one on-disk mask source for every frame in the selected range."""
        if self._package_path is None:
            return False, "Project package path is missing."
        anchor_problem = validation_anchor_problem(shot, layer)
        if anchor_problem is not None:
            return False, anchor_problem
        sources = layer_frame_sources(layer)
        expected = list(range(shot.range_start, shot.range_end + 1))
        by_frame = dict(sources)
        missing = [frame for frame in expected if frame not in by_frame]
        if missing:
            preview = ", ".join(str(frame) for frame in missing[:8])
            more = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
            return (
                False,
                "full-range mask coverage is incomplete. Missing frame(s): "
                f"{preview}{more}. Propagate again before marking validation complete.",
            )
        if [number for number, _ in sources] != expected:
            return (
                False,
                "full-range mask coverage needs exactly one mask per frame. "
                "Propagate again before marking validation complete.",
            )
        anchors = [
            item for item in layer.frame_results
            if item.direction in {"backward", "master", "forward"}
        ]
        if not any(item.direction == "master" for item in anchors):
            return (
                False,
                "Master-frame validation result is missing. "
                "Propagate again before marking validation complete.",
            )
        for anchor in anchors:
            if by_frame.get(anchor.frame_number) != anchor.mask_reference:
                return (
                    False,
                    f"Frame {anchor.frame_number} mask source differs from the accepted "
                    f"{anchor.direction} result. Propagate again before marking "
                    "validation complete.",
                )
        for frame_number in expected:
            reference = by_frame[frame_number]
            try:
                resolve_within_root(self._package_path, reference, must_exist=True, expect="file")
            except UnsafePackagePathError:
                return (
                    False,
                    f"mask file missing for frame {frame_number} ({reference}). "
                    "Propagate again before marking validation complete.",
                )
        return True, ""

    def promote_to_production_ready(self) -> bool:
        if self._reject_state_switch_while_processing("promoting a Smart Layer"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers:
            self.error_occurred.emit("No Smart Layer is available for production promotion.")
            return False
        layer = shot.smart_layers[0]
        if self._package_path is None:
            self.error_occurred.emit("Project package path is missing.")
            return False
        candidate = current_render_for_production(layer, shot=shot)
        if candidate is not None:
            integrity = self._verify_render_assets(self._package_path, candidate)
            if not integrity.valid:
                self.error_occurred.emit(
                    "Current Smart Layer render failed integrity verification: "
                    + "; ".join(integrity.issues)
                )
                return False
        assert self._project is not None
        project_before_promotion = self._project.model_copy(deep=True)
        try:
            promote_to_production_ready(layer, shot=shot)
        except MaturityPromotionError as exc:
            self.error_occurred.emit(str(exc))
            return False
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            self._restore_uncommitted_project(save_outcome, project_before_promotion)
            self._publish_save_failure(save_outcome)
            return False
        self.production_ready_changed.emit(layer)
        return True

    def _create_extraction_previews(
        self,
        shot: Shot,
        layer: SmartLayer,
        *,
        created_assets_out: list[MaterializedProjectAsset] | None = None,
    ) -> list[tuple[int, NDArray[np.uint8], str]] | None:
        if self._package_path is None or shot.media.source_path is None:
            return None
        previews: list[ExtractionPreview] = []
        generated: list[tuple[int, NDArray[np.uint8], str]] = []
        created_assets: list[MaterializedProjectAsset] = []
        try:
            for result in sorted(layer.frame_results, key=lambda item: item.frame_number):
                frame = self._frame_decoder.get_preview_frame(
                    Path(shot.media.source_path), result.frame_number
                )
                mask = self._mask_store.load(self._package_path, result.mask_reference)
                rgba = compose_rgba(frame, mask)
                asset = materialize_unique_png(
                    writer=self._preview_store,
                    package_path=self._package_path,
                    namespace="previews",
                    pixels=rgba,
                    filename_stem=f"frame_{result.frame_number:06d}",
                )
                created_assets.append(asset)
                previews.append(
                    ExtractionPreview(
                        frame_number=result.frame_number,
                        image_reference=asset.reference,
                        mask_reference=result.mask_reference,
                    )
                )
                generated.append((result.frame_number, rgba, asset.reference))
        except (MediaReadError, MaskStoreError, PreviewStoreError, OSError, ValueError) as exc:
            discard_uncommitted_assets(created_assets)
            self.error_occurred.emit(f"Preview extraction failed: {exc}")
            return None
        except Exception:
            discard_uncommitted_assets(created_assets)
            raise
        layer.extraction_previews = previews
        if created_assets_out is not None:
            created_assets_out.extend(created_assets)
        return generated

    def apply_frame_correction(
        self,
        frame_number: int,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> FrameResult | MaskCorrection | None:
        if self._reject_state_switch_while_processing("applying a frame correction"):
            return None
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            return None
        if frame_number == shot.master_frame:
            self.error_occurred.emit(
                "Master Frame correction requires refining the Object Hypothesis."
            )
            return None
        if not shot.range_start <= frame_number <= shot.range_end:
            self.error_occurred.emit("Correction frame is outside the Shot Range.")
            return None
        layer = shot.smart_layers[0]
        layer_before_correction = layer.model_copy(deep=True)
        created_assets: list[MaterializedProjectAsset] = []
        existing = next(
            (item for item in layer.frame_results if item.frame_number == frame_number),
            None,
        )
        observation = next(
            (item for item in layer.temporal_observations if item.frame_number == frame_number),
            None,
        )
        if existing is None and observation is None:
            self.error_occurred.emit(f"No propagated result exists for frame {frame_number}.")
            return None
        if not points and bounding_region is None:
            self.error_occurred.emit("Correction requires at least one point or region.")
            return None

        try:
            if shot.media.source_path is None:
                raise ValueError("Source media is not linked.")
            image = self._get_sam_processing_frame(Path(shot.media.source_path), frame_number)
            result = self._segmentation.predict(
                frame_number=frame_number,
                image=image,
                width=shot.media.width,
                height=shot.media.height,
                points=points,
                bounding_region=bounding_region,
            )
        except Exception as exc:
            self.error_occurred.emit(f"Correction segmentation failed: {exc}")
            return None
        try:
            asset = materialize_unique_png(
                writer=self._mask_store,
                package_path=self._package_path,
                namespace="masks",
                pixels=result.mask,
                filename_stem=f"correction_{frame_number:06d}",
            )
            created_assets.append(asset)
            correction_reference = asset.reference

            artist_evidence = EvidenceRecord(
                source_type="artist",
                frame_number=frame_number,
                payload_reference=correction_reference,
                confidence=1.0,
            )
            capability_evidence = EvidenceRecord(
                source_type="capability",
                frame_number=frame_number,
                payload_reference=correction_reference,
                confidence=result.confidence,
                provenance=result.provenance,
            )
            if existing is not None:
                apply_frame_correction_transition(
                    layer,
                    frame_result=existing,
                    mask_reference=correction_reference,
                    confidence=result.confidence,
                    provenance=result.provenance,
                    artist_evidence=artist_evidence,
                    capability_evidence=capability_evidence,
                )
                applied: FrameResult | MaskCorrection = existing
            else:
                assert observation is not None
                prior_correction = next(
                    (
                        item
                        for item in layer.mask_corrections
                        if item.frame_number == frame_number
                    ),
                    None,
                )
                master_reference = layer.object_identity.confirmed_subject_reference
                if master_reference is None:
                    raise ValueError("Confirmed master mask is missing.")
                master_mask = self._mask_store.load(self._package_path, master_reference)
                if master_mask.shape != result.mask.shape:
                    raise ValueError("Correction dimensions do not match the master mask.")
                if prior_correction is None:
                    replaced_observation = observation.model_copy(deep=True)
                elif prior_correction.replaced_observation is not None:
                    replaced_observation = prior_correction.replaced_observation.model_copy(
                        deep=True
                    )
                else:
                    replaced_observation = None
                applied = MaskCorrection(
                    frame_number=frame_number,
                    mask_reference=correction_reference,
                    confidence=result.confidence,
                    provenance=result.provenance,
                    evidence_ids=[artist_evidence.id, capability_evidence.id],
                    replaced_observation=replaced_observation,
                )
                apply_interior_mask_correction_transition(
                    layer,
                    correction=applied,
                    observation=observation,
                    fused_confidence=self._fused_identity_confidence(
                        result.confidence, observation.skeleton_confidence
                    ),
                    visible=bool(np.any(result.mask)),
                    area_ratio=float(
                        int(np.count_nonzero(result.mask))
                        / max(1, int(np.count_nonzero(master_mask)))
                    ),
                    artist_evidence=artist_evidence,
                    capability_evidence=capability_evidence,
                )
                refresh_temporal_lifecycle(
                    layer,
                    master_frame=shot.master_frame,
                    confidence_threshold=self.identity_confidence_threshold,
                )
        except (MaskStoreError, UnsafePackagePathError, ValueError) as exc:
            shot.smart_layers[0] = layer_before_correction
            discard_uncommitted_assets(created_assets)
            self.error_occurred.emit(str(exc))
            return None
        except Exception:
            shot.smart_layers[0] = layer_before_correction
            discard_uncommitted_assets(created_assets)
            raise
        save_outcome = self._save_current(
            pre_recovery_sync_paths=(asset.reference for asset in created_assets)
        )
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_correction
                discard_uncommitted_assets(created_assets)
            self._publish_save_failure(save_outcome)
            return None
        self.correction_applied.emit(frame_number, result.mask, result.confidence)
        self.validation_state_changed.emit(layer.frame_results)
        return applied

    def remove_interior_mask_correction(self, frame_number: int) -> bool:
        if self._reject_state_switch_while_processing("removing a frame correction"):
            return False
        shot = self.active_shot
        if shot is None or not shot.smart_layers or self._package_path is None:
            return False
        layer = shot.smart_layers[0]
        correction = next(
            (item for item in layer.mask_corrections if item.frame_number == frame_number),
            None,
        )
        observation = next(
            (item for item in layer.temporal_observations if item.frame_number == frame_number),
            None,
        )
        if correction is None or observation is None:
            self.error_occurred.emit("No active interior mask correction exists on this frame.")
            return False
        original = correction.replaced_observation
        if original is None or original.mask_reference is None:
            self.error_occurred.emit("Original tracked mask is unavailable for this correction.")
            return False
        try:
            mask = self._mask_store.load(self._package_path, original.mask_reference)
        except MaskStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False
        if mask.shape != (shot.media.height, shot.media.width):
            self.error_occurred.emit("Original tracked mask dimensions do not match the Shot.")
            return False
        layer_before_removal = layer.model_copy(deep=True)
        mask_confidence = (
            original.mask_confidence
            if original.mask_confidence is not None
            else original.confidence
        )
        evidence = EvidenceRecord(
            source_type="artist",
            frame_number=frame_number,
            payload_reference=original.mask_reference,
            confidence=1.0,
        )
        try:
            remove_interior_mask_correction_transition(
                layer,
                correction=correction,
                observation=observation,
                fused_confidence=self._fused_identity_confidence(
                    mask_confidence, observation.skeleton_confidence
                ),
                artist_evidence=evidence,
            )
            refresh_temporal_lifecycle(
                layer,
                master_frame=shot.master_frame,
                confidence_threshold=self.identity_confidence_threshold,
            )
        except ValueError as exc:
            shot.smart_layers[0] = layer_before_removal
            self.error_occurred.emit(str(exc))
            return False
        except Exception:
            shot.smart_layers[0] = layer_before_removal
            raise
        save_outcome = self._save_current(pre_recovery_sync_paths=())
        if not save_outcome:
            if not save_outcome.recovery_committed:
                shot.smart_layers[0] = layer_before_removal
            self._publish_save_failure(save_outcome)
            return False
        self.mask_correction_removed.emit(frame_number, mask, mask_confidence)
        self.validation_state_changed.emit(layer.frame_results)
        return True

    def _hypothesis_layer(self) -> SmartLayer | None:
        shot = self.active_shot
        if shot is None or not shot.smart_layers or not shot.smart_layers[0].frame_results:
            self.error_occurred.emit("Generate an Object Hypothesis first.")
            return None
        latest = shot.smart_layers[0].frame_results[-1]
        if latest.direction != "master" or latest.frame_number != shot.master_frame:
            self.error_occurred.emit(
                "Generate a new hypothesis for the current Master Frame first."
            )
            return None
        return shot.smart_layers[0]

    def _restore_uncommitted_project(
        self,
        outcome: ProjectSaveOutcome,
        snapshot: Project,
    ) -> None:
        """Restore a mutation only when no recovery journal owns that state."""
        if not outcome and not outcome.recovery_committed:
            self._project = snapshot

    def _schedule_recovery_notice(self) -> None:
        package_path = self._package_path
        if package_path is None or self._recovery_notice_path == package_path:
            return
        self._recovery_notice_path = package_path

        def publish_if_current() -> None:
            if self._recovery_notice_path != package_path:
                return
            self._recovery_notice_path = None
            if self._package_path == package_path and self._store.has_recovery(package_path):
                self.recovery_available.emit(str(self._store.recovery_path(package_path)))

        QTimer.singleShot(0, publish_if_current)

    def _publish_save_failure(self, outcome: ProjectSaveOutcome) -> None:
        """Publish only after the caller has settled rollback/retention state."""
        if outcome or outcome.error_message is None:
            return
        self.error_occurred.emit(outcome.error_message)
        if outcome.recovery_notice_required:
            self._schedule_recovery_notice()

    def save_current_project(self) -> bool:
        """Persist the project through the backward-compatible boolean API."""
        # Public callers may have changed package files out of band. Preserve
        # the conservative full-source sync instead of assuming metadata-only.
        outcome = self._save_current(pre_recovery_sync_paths=None)
        if not outcome:
            self._publish_save_failure(outcome)
        return bool(outcome)

    def update_project_color_settings(
        self,
        settings: ProjectColorSettings | None,
    ) -> ProjectSaveOutcome:
        """Own the color-setting mutation so observers see a settled state."""
        if self._jobs.is_running:
            outcome = ProjectSaveOutcome(
                False,
                error_message=(
                    "Wait for the active processing job to finish or cancel it before "
                    "updating project color settings."
                ),
            )
            self._publish_save_failure(outcome)
            return outcome
        if self._project is None:
            outcome = ProjectSaveOutcome(False, error_message="No project is open.")
            self._publish_save_failure(outcome)
            return outcome
        previous = (
            None
            if self._project.color_settings is None
            else self._project.color_settings.model_copy(deep=True)
        )
        self._project.color_settings = None if settings is None else settings.model_copy(deep=True)
        outcome = self._save_current(pre_recovery_sync_paths=())
        if not outcome:
            if not outcome.recovery_committed:
                self._project.color_settings = previous
            self._publish_save_failure(outcome)
        return outcome

    def _save_current(
        self,
        *,
        pre_recovery_sync_paths: Iterable[str] | None = None,
    ) -> ProjectSaveOutcome:
        if self._jobs.is_running:
            return ProjectSaveOutcome(
                False,
                error_message=(
                    "Wait for the active processing job to finish or cancel it before "
                    "modifying project data."
                ),
            )
        project = self._project
        package_path = self._package_path
        package_lease = self._package_lease
        if project is None or package_path is None:
            return ProjectSaveOutcome(False, error_message="No project is open for saving.")
        if package_lease is None or not package_lease.matches(package_path):
            return ProjectSaveOutcome(
                False,
                error_message="No exclusive project package lease is active for saving.",
            )
        if self._store.has_recovery(package_path):
            return ProjectSaveOutcome(
                False,
                preexisting_recovery_detected=True,
                error_message=(
                    "Resolve the pending recovery journal before saving more project changes."
                ),
            )
        previous_updated_at = project.updated_at
        project.touch()
        effective_sync_paths = (
            pre_recovery_sync_paths if self._package_source_durability_confirmed else None
        )
        try:
            self._store.save(
                project,
                package_path,
                lease=package_lease,
                pre_recovery_sync_paths=effective_sync_paths,
                recovery_policy=RecoveryJournalPolicy.REQUIRE_ABSENT,
            )
        except ProjectStoreError as exc:
            if not exc.recovery_committed:
                project.updated_at = previous_updated_at
            return ProjectSaveOutcome(
                False,
                recovery_publication_state=exc.recovery_publication_state,
                error_message=str(exc),
                preexisting_recovery_detected=(
                    not exc.recovery_committed and self._store.has_recovery(package_path)
                ),
            )
        self._package_source_durability_confirmed = True
        return ProjectSaveOutcome(True)

    def restore_recovery(self) -> bool:
        if self._reject_state_switch_while_processing("restoring recovery data"):
            return False
        if self._package_path is None:
            return False
        if self._package_lease is None:
            self.error_occurred.emit("No exclusive project package lease is active.")
            return False
        try:
            recovered = self._store.load_recovery(
                self._package_path,
                lease=self._package_lease,
            )
        except ProjectStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False
        recovered_shot = self._bind_recovery_choice(
            recovered,
            source_durability_confirmed=False,
        )
        try:
            self._store.save(
                recovered,
                self._package_path,
                lease=self._package_lease,
                recovery_policy=RecoveryJournalPolicy.REUSE_MATCHING,
            )
        except ProjectStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False
        self._package_source_durability_confirmed = True
        self._recovery_notice_path = None
        self._cleanup_orphaned_render_staging(self._package_path, recovered)
        media_state = self.validate_media_link()
        self.recovery_resolved.emit("restored")
        self.project_recovered.emit(recovered)
        if recovered_shot is not None and media_state == MediaLinkState.LINKED:
            # ``set_shot`` may leave the timeline on the same numeric value,
            # which does not emit ``valueChanged``.  Request explicitly so the
            # viewer cannot retain pixels from the pre-recovery media reader.
            self.request_frame(recovered_shot.master_frame, clear_depth_region=False)
        return True

    def discard_recovery(self) -> bool:
        if self._reject_state_switch_while_processing("discarding recovery data"):
            return False
        if self._package_path is None:
            return False
        if self._package_lease is None:
            self.error_occurred.emit("No exclusive project package lease is active.")
            return False
        try:
            committed = self._store.load(
                self._package_path,
                lease=self._package_lease,
            )
        except ProjectStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False
        committed_shot = self._bind_recovery_choice(committed)
        try:
            self._store.discard_recovery(
                self._package_path,
                lease=self._package_lease,
            )
        except ProjectStoreError as exc:
            self.error_occurred.emit(str(exc))
            return False
        self._recovery_notice_path = None
        self._cleanup_orphaned_render_staging(self._package_path, committed)
        media_state = self.validate_media_link()
        self.recovery_resolved.emit("discarded")
        self.project_recovered.emit(committed)
        if committed_shot is not None and media_state == MediaLinkState.LINKED:
            self.request_frame(committed_shot.master_frame, clear_depth_region=False)
        return True

    def _bind_recovery_choice(
        self,
        project: Project,
        *,
        source_durability_confirmed: bool | None = None,
    ) -> Shot | None:
        """Adopt the user's recovery choice before fallible namespace work."""
        self._project = project
        if source_durability_confirmed is not None:
            self._package_source_durability_confirmed = source_durability_confirmed
        self._preview_frame_number = None
        self._frame_decoder.clear()
        self._reset_depth_ephemeral()
        shot = self.active_shot
        self.last_propagation_diagnostics = None
        self._last_render_color_policy = (
            self._peek_last_render_color_policy(shot) if shot is not None else None
        )
        return shot

    def open_project(self, package_path: Path) -> Project | None:
        if self._reject_state_switch_while_processing("opening a project"):
            return None
        resolved_path = package_path.resolve()
        candidate_lease: ProjectPackageLease | None = None
        acquired_candidate = False
        try:
            candidate_lease, acquired_candidate = self._lease_for_package(resolved_path)
            project = self._store.load(resolved_path, lease=candidate_lease)
            self._cleanup_orphaned_render_staging(resolved_path, project)
        except (ProjectPackageLeaseError, ProjectStoreError) as exc:
            if acquired_candidate and candidate_lease is not None:
                candidate_lease.release()
            self.error_occurred.emit(str(exc))
            return None

        previous_lease = self._package_lease
        if (
            previous_lease is not None
            and previous_lease is not candidate_lease
            and not previous_lease.release()
        ):
            if candidate_lease is not None:
                candidate_lease.release()
            self.error_occurred.emit("Could not release the previously open project package.")
            return None
        self._project = project
        self._package_path = resolved_path
        self._pending_alpha_recipe = AlphaExtractionRecipe()
        self._release_alpha_engine()
        self._package_lease = candidate_lease
        self._package_source_durability_confirmed = False
        self._recovery_notice_path = None
        self._preview_frame_number = None
        self._frame_decoder.clear()
        self._reset_depth_ephemeral()
        opened_shot = self.active_shot
        self._last_render_color_policy = (
            self._peek_last_render_color_policy(opened_shot) if opened_shot is not None else None
        )
        self.project_changed.emit(project)
        if self._store.last_migration_steps:
            self.project_migrated.emit(list(self._store.last_migration_steps))
        if self._store.has_recovery(self._package_path):
            self.recovery_available.emit(str(self._store.recovery_path(self._package_path)))
            # A direct Qt slot may synchronously restore/discard recovery.  The
            # resolution path has already rebound, validated, and requested its
            # master frame; validating again here would replace that decoder and
            # invalidate its in-flight request.
            if self._project is not project:
                return self._project
        media_state = self.validate_media_link()
        opened_shot = self.active_shot
        if opened_shot is not None and media_state == MediaLinkState.LINKED:
            self.request_frame(opened_shot.master_frame, clear_depth_region=False)
        return self._project

    def _lease_for_package(
        self,
        package_path: Path,
    ) -> tuple[ProjectPackageLease, bool]:
        current = self._package_lease
        if current is not None and current.matches(package_path):
            return current, False
        return ProjectPackageLease.acquire(package_path), True
