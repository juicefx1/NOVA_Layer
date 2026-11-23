"""In-process render preparation contract, independent of UI and storage ownership.

An owner supplies its live session key and storage/provider probes. This does not
acquire a package lock, schedule work, or publish files. It is not a network API.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from nova_layer.app.alpha_clip_service import AlphaClipRequest, AlphaClipResult, extract_alpha_clip
from nova_layer.app.render_readiness import check_render_readiness
from nova_layer.app.video_extraction_service import (
    CancelChecker,
    FrameExtractionOutput,
    FrameExtractor,
    ProgressReporter,
    VideoExtractionError,
)
from nova_layer.domain.models import Project, SmartLayer


class RenderOperationError(ValueError):
    pass


def layer_frame_sources(layer: SmartLayer) -> tuple[tuple[int, str], ...]:
    sources = [
        (item.frame_number, item.mask_reference)
        for item in layer.temporal_observations if item.mask_reference is not None
    ]
    master = next((item for item in layer.frame_results if item.direction == "master"), None)
    if master is not None and not any(number == master.frame_number for number, _ in sources):
        sources.append((master.frame_number, master.mask_reference))
    # Preserve duplicate temporal records so the readiness gate can reject
    # ambiguous frame sources instead of silently choosing the last mask.
    return tuple(sorted(sources, key=lambda source: source[0]))


def _revision(project: Project) -> str:
    # Conservative in-memory state check, not an asset hash or portable revision ID.
    return sha256(project.model_dump_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PreparedRenderOperation:
    project_id: UUID
    shot_id: UUID
    layer_id: UUID
    layer_version: int
    session_key: tuple[int, str]
    project_revision: str
    clip: AlphaClipRequest

    def validate_current(self, project: Project, session_key: tuple[int, str]) -> None:
        if (
            self.session_key != session_key or self.project_id != project.id
            or self.project_revision != _revision(project)
        ):
            raise RenderOperationError(
                "Project state or editing session changed during rendering; output discarded.",
            )


def prepare_render_operation(
    project: Project,
    *,
    shot_id: UUID,
    layer_id: UUID,
    session_key: tuple[int, str],
    mask_exists: Callable[[str], bool],
    provider_probe: Callable[[], tuple[bool, str]],
) -> PreparedRenderOperation:
    revision = _revision(project)
    shots = [
        shot for sequence in project.sequences for shot in sequence.shots if shot.id == shot_id
    ]
    if len(shots) != 1:
        raise RenderOperationError("Requested shot is missing or ambiguous in this project.")
    shot = shots[0]
    layers = [layer for layer in shot.smart_layers if layer.id == layer_id]
    if len(layers) != 1:
        raise RenderOperationError("Requested layer is missing or ambiguous in this shot.")
    layer = layers[0]
    sources = layer_frame_sources(layer)
    readiness = check_render_readiness(
        project_available=True, package_available=bool(session_key[1]), shot=shot, layer=layer,
        sources=sources, mask_exists=mask_exists, provider_probe=provider_probe,
    )
    if not readiness.ready:
        raise RenderOperationError(readiness.reason)
    operation = PreparedRenderOperation(
        project.id, shot.id, layer.id, layer.version, session_key, revision,
        AlphaClipRequest(shot.range_start, shot.range_end, sources, layer.alpha_extraction_recipe),
    )
    operation.validate_current(project, session_key)
    return operation


@dataclass(frozen=True, slots=True)
class PreparedAlphaResult:
    operation: PreparedRenderOperation
    extraction: AlphaClipResult


def execute_prepared_alpha(
    operation: PreparedRenderOperation,
    service: FrameExtractor,
    *,
    current_context: Callable[[], tuple[Project, tuple[int, str]]],
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_mask: Callable[[str], NDArray[np.uint8]],
    stage_frame: Callable[[FrameExtractionOutput], str],
    should_cancel: CancelChecker,
    report_progress: ProgressReporter,
) -> PreparedAlphaResult:
    """Execute a prepared alpha request; return a proposal, never publish it.

    The owner must serialize project mutations and provide fresh context on each
    call, not a captured copy. It owns engine lifetime and all staging cleanup on
    failure. Recheck the result again at publication: returning here grants no
    lock, revision reservation or permission to write the manifest.
    """
    def check_current() -> None:
        if should_cancel():
            raise VideoExtractionError("CANCELLED", "extraction cancelled")
        project, session_key = current_context()
        operation.validate_current(project, session_key)

    check_current()
    extraction = extract_alpha_clip(
        operation.clip, service,
        read_frame=read_frame, read_mask=read_mask, stage_frame=stage_frame,
        should_cancel=should_cancel, report_progress=report_progress,
    )
    check_current()
    return PreparedAlphaResult(operation, extraction)
