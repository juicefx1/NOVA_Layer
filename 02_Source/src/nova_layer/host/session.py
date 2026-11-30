from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import replace
from hashlib import file_digest, sha256
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import UUID, uuid4

import numpy as np
from numpy.typing import NDArray

from nova_layer.adapters.media.pyav_reader import MediaReadError, PyAvMediaReader
from nova_layer.adapters.persistence.atomic_rename import rename_no_replace
from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease
from nova_layer.adapters.persistence.durability import directory_durability_barrier
from nova_layer.adapters.persistence.external_write_lease import external_write_lease_scope
from nova_layer.adapters.persistence.json_store import (
    JsonProjectStore,
    ProjectStoreError,
    RecoveryJournalPolicy,
)
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageLease,
    ProjectPackageLeaseError,
)
from nova_layer.adapters.persistence.safe_paths import (
    UnsafePackagePathError,
    assert_path_outside_root,
    resolve_within_root,
)
from nova_layer.app.alpha_clip_service import AlphaClipRequest
from nova_layer.app.alpha_extraction import create_matting_engine, matting_availability
from nova_layer.app.maturity import (
    MaturityPromotionError,
    current_render_for_production,
    production_ready_blockers,
    promote_to_production_ready,
)
from nova_layer.app.media_identity import compare_media
from nova_layer.app.project_assets import (
    MaterializedProjectAsset,
    discard_uncommitted_assets,
)
from nova_layer.app.render_commit_validation import validate_render_commit
from nova_layer.app.render_integrity import verify_render_assets
from nova_layer.app.render_operation import (
    RenderOperationError,
    execute_prepared_alpha,
    prepare_render_operation,
)
from nova_layer.app.video_extraction_service import (
    CancelChecker,
    DirectMaskExtractionService,
    FrameExtractionOutput,
    FrameExtractor,
    ProgressReporter,
    VideoExtractionService,
)
from nova_layer.domain.models import MediaLinkState, Project, Shot, SmartLayer, SmartLayerRender
from nova_layer.domain.state_transitions import invalidate_for_media_change
from nova_layer.export.smart_layer import ExportFormat
from nova_layer.host.frame_preview import HostFramePreview, write_preview_png
from nova_layer.host.snapshot_export import export_layer_snapshot
from nova_layer.host.snapshot_import import (
    materialize_snapshot_assets,
    snapshot_import_preflight,
)
from nova_layer.object_workflow.ports.precision_extraction import RgbaImage
from nova_layer.ports.media import MediaReader

HOST_API_VERSION = "1.3"


class HostSessionError(RuntimeError):
    """Raised when a headless host session cannot complete an operation."""


class HeadlessHostSession:
    """Qt-free project session for host applications and automation."""

    def __init__(
        self,
        store: JsonProjectStore | None = None,
        media_reader: MediaReader | None = None,
    ) -> None:
        self._store = store or JsonProjectStore()
        self._media_reader: MediaReader = media_reader or PyAvMediaReader()
        self._package_path: Path | None = None
        self._project: Project | None = None
        self._package_lease: ProjectPackageLease | None = None
        self._session_guard = RLock()

    @property
    def package_path(self) -> str | None:
        with self._session_guard:
            return str(self._package_path) if self._package_path is not None else None

    @property
    def project(self) -> Project | None:
        with self._session_guard:
            return self._project

    def open_project(self, package_path: Path | str) -> Project:
        with self._session_guard:
            return self._open_project_locked(package_path)

    def _open_project_locked(self, package_path: Path | str) -> Project:
        path = Path(package_path).expanduser().resolve()
        if path.is_file() and path.suffix.lower() == ".nova":
            raise HostSessionError(
                "This .nova is a single file. NOVA Layer requires a .nova project "
                "directory containing manifest.json; NOVA VFX's .nova JSON files "
                "have a separate format.",
            )
        previous_path = self._package_path
        previous_project = self._project
        current_lease = self._package_lease
        candidate_lease: ProjectPackageLease | None = None
        acquired_candidate = False
        try:
            if current_lease is not None and current_lease.matches(path):
                candidate_lease = current_lease
            else:
                candidate_lease = ProjectPackageLease.acquire(path)
                acquired_candidate = True
            project = self._store.load(path, lease=candidate_lease)
        except (OSError, ProjectPackageLeaseError, ProjectStoreError, ValueError) as exc:
            if acquired_candidate and candidate_lease is not None:
                candidate_lease.release()
            raise HostSessionError(f"Could not open project: {exc}") from exc
        self._package_path = path
        self._project = project
        self._package_lease = candidate_lease
        try:
            if self._active_shot() is not None:
                self.validate_media_link()
        except Exception as exc:
            self._package_path = previous_path
            self._project = previous_project
            self._package_lease = current_lease
            if acquired_candidate and candidate_lease is not None:
                candidate_lease.release()
            raise HostSessionError(f"Could not open project: {exc}") from exc
        if (
            current_lease is not None
            and current_lease is not candidate_lease
            and not current_lease.release()
        ):
            self._package_path = previous_path
            self._project = previous_project
            self._package_lease = current_lease
            if candidate_lease is not None:
                candidate_lease.release()
            raise HostSessionError("Could not release the previously open project package.")
        return project

    def reload(self) -> Project:
        with self._session_guard:
            if self._package_path is None:
                raise HostSessionError("No project is open.")
            return self._open_project_locked(self._package_path)

    def save(self) -> Project:
        with self._session_guard:
            project = self._project
            package_path = self._package_path
            lease = self._package_lease
            if project is None or package_path is None:
                raise HostSessionError("No project is open.")
            if lease is None or not lease.matches(package_path):
                raise HostSessionError("No exclusive project package lease is active.")
            # A pending journal may contain the only durable copy of a failed
            # interactive edit.  A normal headless save must not replace it
            # with the currently loaded canonical model.
            if self._store.has_recovery(package_path):
                raise HostSessionError(
                    "A recovery journal is pending. Resolve it before saving the project."
                )
            try:
                self._store.save(
                    project,
                    package_path,
                    lease=lease,
                    recovery_policy=RecoveryJournalPolicy.REQUIRE_ABSENT,
                )
            except (OSError, ProjectStoreError, ValueError) as exc:
                raise HostSessionError(f"Could not save project: {exc}") from exc
            return project

    def close(self) -> bool:
        """Release package ownership and clear the in-memory editing session."""
        with self._session_guard:
            lease = self._package_lease
            self._package_path = None
            self._project = None
            if lease is None:
                return True
            released = lease.release()
            self._package_lease = None if released else lease
            return released

    def __enter__(self) -> HeadlessHostSession:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def status(self) -> dict[str, Any]:
        with self._session_guard:
            return self._status_locked()

    def list_render_targets(self) -> dict[str, Any]:
        """Return discovery metadata only; never infer readiness from maturity."""
        with self._session_guard:
            project = self._project
            if project is None:
                raise HostSessionError("No project is open.")
            targets = []
            for sequence in project.sequences:
                for shot in sequence.shots:
                    for layer in shot.smart_layers:
                        targets.append({
                            "sequence_id": str(sequence.id), "sequence_name": sequence.name,
                            "shot_id": str(shot.id), "shot_name": shot.name,
                            "layer_id": str(layer.id), "layer_name": layer.name,
                            "layer_version": layer.version,
                            "frame_start": shot.range_start, "frame_end": shot.range_end,
                            "master_frame": shot.master_frame,
                            "maturity_state": layer.object_identity.maturity_state.value,
                            "recipe": layer.alpha_extraction_recipe.model_dump(mode="json"),
                            "render_count": len(layer.renders),
                        })
            return {
                "host_api_version": HOST_API_VERSION,
                "schema_version": project.schema_version,
                "project_revision": self.project_revision(),
                "project_id": str(project.id), "project_name": project.name,
                "sequence_count": len(project.sequences),
                "shot_count": sum(len(sequence.shots) for sequence in project.sequences),
                "target_count": len(targets), "readiness_checked": False,
                "targets": targets,
            }

    def project_revision(self) -> str:
        """Return the current in-memory project revision for host preconditions."""
        with self._session_guard:
            if self._project is None:
                raise HostSessionError("No project is open.")
            return sha256(self._project.model_dump_json().encode("utf-8")).hexdigest()

    def render_frame_preview(
        self, *, shot_id: UUID, layer_id: UUID, frame_number: int,
        should_cancel: CancelChecker | None = None,
    ) -> HostFramePreview:
        """Compute one source-RGB8 frame in memory; no package write or approval.

        Requires a validated full-range target. Display looks/scene-linear output
        are intentionally unsupported. The caller owns display/export of the bytes.
        """
        from PIL import Image

        from nova_layer.adapters.persistence.mask_validation import validate_mask_png

        cancel = should_cancel or (lambda: False)
        with self._session_guard:
            if cancel():
                raise HostSessionError("Preview cancelled.")
            report = self.render_preflight(shot_id=shot_id, layer_id=layer_id)
            if not report["ready"]:
                raise HostSessionError(report["reason"])
            project, path = self._project, self._package_path
            assert project is not None and path is not None
            shot = next(s for seq in project.sequences for s in seq.shots if s.id == shot_id)
            if not shot.range_start <= frame_number <= shot.range_end:
                raise HostSessionError("Preview frame is outside the selected shot range.")
            engine = None
            try:
                prepared = prepare_render_operation(
                    project, shot_id=shot_id, layer_id=layer_id,
                    session_key=(id(project), str(path)),
                    mask_exists=lambda ref: resolve_within_root(
                        path, ref, must_exist=True, expect="file",
                    ).is_file(),
                    provider_probe=lambda: (True, "Already checked by preflight"),
                )
                reference = dict(prepared.clip.sources)[frame_number]
                validate_mask_png(path, reference, width=shot.media.width, height=shot.media.height)
                source = resolve_within_root(path, reference, must_exist=True, expect="file")
                with Image.open(source) as image:
                    if image.mode != "L":
                        raise HostSessionError("Preview requires an 8-bit grayscale PNG mask.")
                    mask = np.asarray(image, dtype=np.uint8).copy()
                scoped = replace(prepared, clip=AlphaClipRequest(
                    frame_number, frame_number, ((frame_number, reference),), prepared.clip.recipe,
                ))
                if cancel():
                    raise HostSessionError("Preview cancelled.")
                service: FrameExtractor
                if prepared.clip.recipe.mode == "mask_refine":
                    service = DirectMaskExtractionService()
                else:
                    engine = create_matting_engine(prepared.clip.recipe.mode)
                    service = VideoExtractionService(engine)
                outputs: list[FrameExtractionOutput] = []

                def context() -> tuple[Project, tuple[int, str]]:
                    if self._project is None or self._package_path is None:
                        raise HostSessionError("Preview session was closed.")
                    return self._project, (id(self._project), str(self._package_path))

                def collect(output: FrameExtractionOutput) -> str:
                    outputs.append(output)
                    return "memory-preview.png"

                assert shot.media.source_path is not None
                media_path = Path(shot.media.source_path)
                result = execute_prepared_alpha(
                    scoped, service, current_context=context,
                    read_frame=lambda n: self._media_reader.read_frame(media_path, n),
                    read_mask=lambda _: mask, stage_frame=collect,
                    should_cancel=cancel, report_progress=lambda *_: None,
                )
                # External media can change without a Project edit.
                if compare_media(
                    shot.media, self._media_reader.inspect(media_path),
                ).requires_review:
                    raise HostSessionError("Source media changed during preview.")
                current, key = context()
                prepared.validate_current(current, key)
                if cancel():
                    raise HostSessionError("Preview cancelled.")
                rgba = outputs[0].rgba
                return HostFramePreview(
                    project.id, shot_id, layer_id, frame_number,
                    RgbaImage(rgba.shape[1], rgba.shape[0], rgba.tobytes()),
                    result.extraction.alpha_extraction,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                raise HostSessionError(f"Could not compute frame preview: {exc}") from exc
            finally:
                if engine is not None:
                    engine.shutdown()

    def export_frame_preview(
        self, destination: Path | str, *, shot_id: UUID, layer_id: UUID,
        frame_number: int, should_cancel: CancelChecker | None = None,
    ) -> dict[str, Any]:
        """Save one ephemeral preview outside the package, never overwrite a file."""
        with self._session_guard:
            if self._project is None or self._package_path is None:
                raise HostSessionError("No project is open.")
            try:
                requested = Path(destination).expanduser()
                if requested.is_symlink():
                    raise HostSessionError("Preview output must not be a symlink.")
                target = assert_path_outside_root(
                    self._package_path, requested, label="Preview output",
                )
                if target.suffix.lower() != ".png" or not target.parent.is_dir():
                    raise HostSessionError("Choose a .png output in an existing directory.")
                with external_write_lease_scope(target):
                    if target.exists() or target.is_symlink():
                        raise HostSessionError(
                            "Preview output already exists; choose a new filename.",
                        )
                    preview = self.render_frame_preview(
                        shot_id=shot_id, layer_id=layer_id, frame_number=frame_number,
                        should_cancel=should_cancel,
                    )
                    if should_cancel is not None and should_cancel():
                        raise HostSessionError("Preview cancelled before publication.")
                    if assert_path_outside_root(self._package_path, target) != target:
                        raise HostSessionError("Preview output path changed during computation.")
                    write_preview_png(preview, target)
                return {
                    "host_api_version": HOST_API_VERSION, "output": str(target),
                    "project_id": str(preview.project_id), "shot_id": str(shot_id),
                    "layer_id": str(layer_id), "frame_number": frame_number,
                    "width": preview.image.width, "height": preview.image.height,
                    "color_policy": preview.color_policy, "premultiplied": preview.premultiplied,
                    "alpha_extraction": preview.alpha_extraction.model_dump(mode="json"),
                    "published_to_project": False,
                }
            except (OSError, ValueError, RuntimeError) as exc:
                raise HostSessionError(f"Could not export frame preview: {exc}") from exc

    def export_snapshot(
        self, destination: Path | str, *, shot_id: UUID, layer_id: UUID,
    ) -> dict[str, Any]:
        """Publish an editable, asset-verified snapshot outside the project."""
        with self._session_guard:
            project, path, lease = self._project, self._package_path, self._package_lease
            if project is None or path is None or lease is None or not lease.matches(path):
                raise HostSessionError("No project is open with an exclusive package lease.")
            if self._store.has_recovery(path):
                raise HostSessionError("Resolve the pending recovery journal first.")
            targets = [
                (sequence, shot, layer)
                for sequence in project.sequences for shot in sequence.shots
                for layer in shot.smart_layers
                if shot.id == shot_id and layer.id == layer_id
            ]
            if len(targets) != 1:
                raise HostSessionError("Requested shot/layer is missing or ambiguous.")
            sequence, shot, layer = targets[0]
            try:
                return export_layer_snapshot(
                    project=project, sequence=sequence, shot=shot, layer=layer,
                    package_path=path, destination=Path(destination),
                    project_revision=self.project_revision(),
                    current_revision=self.project_revision,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                raise HostSessionError(f"Could not export Layer snapshot: {exc}") from exc

    def snapshot_import_preflight(self, snapshot_path: Path | str) -> dict[str, Any]:
        """Check a returned bundle's base and assets without changing the project."""
        with self._session_guard:
            project, path, lease = self._project, self._package_path, self._package_lease
            if project is None or path is None or lease is None or not lease.matches(path):
                raise HostSessionError("No project is open with an exclusive package lease.")
            if self._store.has_recovery(path):
                raise HostSessionError("Resolve the pending recovery journal first.")
            return snapshot_import_preflight(
                project=project, package_path=path,
                project_revision=self.project_revision(),
                snapshot_path=Path(snapshot_path),
            )

    def import_snapshot(self, snapshot_path: Path | str) -> dict[str, Any]:
        """Apply a reviewed Layer revision after conflict and asset verification."""
        with self._session_guard:
            project, path, lease = self._project, self._package_path, self._package_lease
            if project is None or path is None or lease is None or not lease.matches(path):
                raise HostSessionError("No project is open with an exclusive package lease.")
            if self._store.has_recovery(path):
                raise HostSessionError("Resolve the pending recovery journal first.")
            try:
                source = Path(snapshot_path).expanduser()
                if source.is_symlink():
                    raise ValueError("Snapshot path must not be a symlink.")
                source = assert_path_outside_root(path, source, label="Layer snapshot source")
                preflight = snapshot_import_preflight(
                    project=project, package_path=path,
                    project_revision=self.project_revision(), snapshot_path=source,
                )
                if not preflight["ready"]:
                    raise ValueError(
                        f"Snapshot conflict {preflight['conflict_code']}: {preflight['reason']}"
                    )
                if not preflight["changes"]:
                    return {
                        "imported": False, "changes": False,
                        "project_revision": self.project_revision(),
                        "shot_id": preflight["shot_id"],
                        "layer_id": preflight["layer_id"],
                    }
                manifest_path = source / "manifest.json"
                manifest_bytes = manifest_path.read_bytes()
                manifest = json.loads(manifest_bytes)
                incoming = SmartLayer.model_validate(manifest["layer"])
                shot_id = UUID(manifest["shot"]["id"])
                matches = [
                    (shot, index, layer)
                    for sequence in project.sequences for shot in sequence.shots
                    for index, layer in enumerate(shot.smart_layers)
                    if shot.id == shot_id and layer.id == incoming.id
                ]
                if len(matches) != 1:
                    raise ValueError("Snapshot target changed during import.")
                shot, index, previous = matches[0]
                created_assets: list[MaterializedProjectAsset] = []
                try:
                    materialize_snapshot_assets(
                        snapshot_path=source, package_path=path,
                        asset_entries=manifest["assets"], created_assets=created_assets,
                    )
                    if manifest_path.read_bytes() != manifest_bytes:
                        raise ValueError("Snapshot manifest changed during import.")
                    checked = snapshot_import_preflight(
                        project=project, package_path=path,
                        project_revision=self.project_revision(), snapshot_path=source,
                    )
                    if not checked["ready"] or not checked["changes"]:
                        raise ValueError(
                            "Snapshot changed during import: "
                            f"{checked['conflict_code']}: {checked['reason']}"
                        )
                    shot.smart_layers[index] = incoming
                    try:
                        self.save()
                    except HostSessionError as exc:
                        if not self._save_failure_recovery_committed(exc):
                            shot.smart_layers[index] = previous
                            discard_uncommitted_assets(created_assets)
                        raise
                except HostSessionError:
                    raise
                except Exception:
                    shot.smart_layers[index] = previous
                    discard_uncommitted_assets(created_assets)
                    raise
                return {
                    "imported": True, "changes": True,
                    "project_revision": self.project_revision(),
                    "shot_id": str(shot_id), "layer_id": str(incoming.id),
                    "layer_version": incoming.version,
                    "copied_asset_count": len(created_assets),
                }
            except (OSError, ValueError, RuntimeError) as exc:
                if isinstance(exc, HostSessionError):
                    raise
                raise HostSessionError(f"Could not import Layer snapshot: {exc}") from exc

    def render_clip(
        self, *, shot_id: UUID, layer_id: UUID,
        should_cancel: CancelChecker | None = None,
        report_progress: ProgressReporter | None = None,
        operation_id: UUID | None = None,
        expected_project_revision: str | None = None,
    ) -> dict[str, Any]:
        """Compute and register one full-range source-RGB8 Smart Layer render."""
        from PIL import Image

        cancel = should_cancel or (lambda: False)
        with self._session_guard:
            project, path, package_lease = self._project, self._package_path, self._package_lease
            if project is None or path is None or package_lease is None:
                raise HostSessionError("No project is open with an exclusive package lease.")
            if not package_lease.matches(path):
                raise HostSessionError("No exclusive project package lease is active.")
            if cancel():
                raise HostSessionError("Render cancelled.")
            if self._store.has_recovery(path):
                raise HostSessionError("Resolve the pending recovery journal first.")
            shots = [s for seq in project.sequences for s in seq.shots if s.id == shot_id]
            if len(shots) != 1:
                raise HostSessionError("Requested shot is missing or ambiguous.")
            shot = shots[0]
            layers = [item for item in shot.smart_layers if item.id == layer_id]
            if len(layers) != 1:
                raise HostSessionError("Requested layer is missing or ambiguous.")
            layer = layers[0]
            try:
                input_fingerprint = self._render_input_fingerprint(path, shot, layer)
            except (OSError, ValueError) as exc:
                raise HostSessionError(f"Could not fingerprint render inputs: {exc}") from exc
            if operation_id is not None:
                matching = [
                    render
                    for sequence in project.sequences
                    for existing_shot in sequence.shots
                    for existing_layer in existing_shot.smart_layers
                    for render in existing_layer.renders
                    if render.operation_id == operation_id
                ]
                if matching:
                    if len(matching) != 1 or matching[0].input_fingerprint != input_fingerprint:
                        raise HostSessionError(
                            "Operation ID was already used for different render inputs.",
                        )
                    if shot.media.source_path is None:
                        raise HostSessionError("Source media is not linked for render retry.")
                    try:
                        current_media = self._media_reader.inspect(Path(shot.media.source_path))
                    except (MediaReadError, OSError, ValueError) as exc:
                        raise HostSessionError(
                            f"Could not verify source media for render retry: {exc}",
                        ) from exc
                    if compare_media(shot.media, current_media).requires_review:
                        raise HostSessionError(
                            "Source media changed; relink and review before render retry.",
                        )
                    existing = matching[0]
                    if (
                        not existing.frames
                        or len(existing.checksums) != len(existing.frames)
                        or set(existing.checksums) != {
                            frame.image_reference for frame in existing.frames
                        }
                    ):
                        raise HostSessionError("Existing operation has no verifiable frame assets.")
                    try:
                        for reference, expected_hash in existing.checksums.items():
                            source = resolve_within_root(
                                path, reference, must_exist=True, expect="file",
                            )
                            with source.open("rb") as stream:
                                if file_digest(stream, "sha256").hexdigest() != expected_hash:
                                    raise HostSessionError(
                                        "Existing operation's render assets failed "
                                        "integrity check.",
                                    )
                    except (OSError, ValueError) as exc:
                        raise HostSessionError(
                            f"Existing operation's render assets could not be verified: {exc}",
                        ) from exc
                    return {
                        "host_api_version": HOST_API_VERSION,
                        "project_id": str(project.id), "shot_id": str(shot_id),
                        "layer_id": str(layer_id), "render_version": existing.version,
                        "frame_start": existing.frame_start, "frame_end": existing.frame_end,
                        "frame_count": len(existing.frames),
                        "render_path": str(path / "renders" / f"v{existing.version:04d}"),
                        "color_policy": "source_rgb8", "premultiplied": False,
                        "alpha_extraction": (
                            existing.alpha_extraction.model_dump(mode="json")
                            if existing.alpha_extraction is not None else None
                        ),
                        "operation_id": str(operation_id),
                        "input_fingerprint": input_fingerprint,
                        "deduplicated": True, "published_to_project": True,
                    }
            if (
                expected_project_revision is not None
                and expected_project_revision != self.project_revision()
            ):
                raise HostSessionError("Project revision differs from the expected base.")
            report = self.render_preflight(
                shot_id=shot_id, layer_id=layer_id, verify_masks=True,
            )
            if not report["ready"]:
                raise HostSessionError(report["reason"])
            engine = None
            frame_stream: Iterator[tuple[int, NDArray[np.uint8]]] | None = None
            staging_lease: ActiveDirectoryLease | None = None
            staged_path: Path | None = None
            published_path: Path | None = None
            recovery_owns_render = False
            save_succeeded = False
            try:
                prepared = prepare_render_operation(
                    project, shot_id=shot_id, layer_id=layer_id,
                    session_key=(id(project), str(path)),
                    mask_exists=lambda ref: resolve_within_root(
                        path, ref, must_exist=True, expect="file",
                    ).is_file(),
                    provider_probe=lambda: (True, "Already checked by preflight"),
                )
                renders_root = resolve_within_root(
                    path, "renders", must_exist=True, expect="dir",
                )
                highest = max(
                    layer.render_version_counter,
                    max((item.version for item in layer.renders), default=0),
                )
                for child in renders_root.iterdir():
                    match = re.fullmatch(r"v([0-9]+)", child.name)
                    if match is not None:
                        highest = max(highest, int(match.group(1)))
                version = highest + 1
                final_relative = f"renders/v{version:04d}"
                final_path = resolve_within_root(path, final_relative)
                staged_path = renders_root / f".staging_v{version:04d}_{uuid4().hex}"
                staging_lease = ActiveDirectoryLease.create(
                    staged_path, purpose="render_publish",
                )
                if prepared.clip.recipe.mode == "mask_refine":
                    service: FrameExtractor = DirectMaskExtractionService()
                else:
                    engine = create_matting_engine(prepared.clip.recipe.mode)
                    service = VideoExtractionService(engine)

                assert shot.media.source_path is not None
                media_path = Path(shot.media.source_path)
                stream_factory = getattr(self._media_reader, "iter_frames", None)
                if callable(stream_factory):
                    frame_stream = iter(stream_factory(
                        media_path, shot.range_start, shot.range_end,
                    ))

                def read_source_frame(number: int) -> np.ndarray:
                    if frame_stream is None:
                        return self._media_reader.read_frame(media_path, number)
                    try:
                        decoded_number, rgb = next(frame_stream)
                    except StopIteration as exc:
                        raise MediaReadError(f"Frame {number} is missing from the source.") from exc
                    if decoded_number != number:
                        raise MediaReadError(
                            f"Expected source frame {number}, received {decoded_number}.",
                        )
                    return rgb

                def context() -> tuple[Project, tuple[int, str]]:
                    if self._project is None or self._package_path is None:
                        raise HostSessionError("Render session was closed.")
                    return self._project, (id(self._project), str(self._package_path))

                def read_mask(reference: str) -> np.ndarray:
                    source = resolve_within_root(path, reference, must_exist=True, expect="file")
                    with Image.open(source) as image:
                        if image.format != "PNG" or image.mode != "L":
                            raise HostSessionError(
                                "Render requires an 8-bit grayscale PNG mask.",
                            )
                        return np.asarray(image, dtype=np.uint8).copy()

                def stage_frame(output: FrameExtractionOutput) -> str:
                    assert staged_path is not None
                    reference = f"frame_{output.frame_number:06d}.png"
                    with (staged_path / reference).open("xb") as stream:
                        Image.fromarray(output.rgba, mode="RGBA").save(stream, format="PNG")
                    return reference

                executed = execute_prepared_alpha(
                    prepared, service, current_context=context,
                    read_frame=read_source_frame,
                    read_mask=read_mask, stage_frame=stage_frame,
                    should_cancel=cancel,
                    report_progress=report_progress or (lambda *_: None),
                )
                if compare_media(
                    shot.media, self._media_reader.inspect(media_path),
                ).requires_review:
                    raise HostSessionError("Source media changed during rendering.")
                current, key = context()
                prepared.validate_current(current, key)
                if cancel():
                    raise HostSessionError("Render cancelled before publication.")
                frames = executed.extraction.frames
                if tuple((item.frame_number, item.mask_reference) for item in frames) != (
                    prepared.clip.sources
                ):
                    raise HostSessionError("Render result does not match the prepared masks.")
                problem = validate_render_commit(
                    shot=shot, layer=layer, shot_id=shot_id, layer_id=layer_id,
                    layer_version=prepared.layer_version, requested_recipe=prepared.clip.recipe,
                    frames=frames, frame_range=(shot.range_start, shot.range_end),
                )
                if problem is not None:
                    raise HostSessionError(problem.message)
                checksums = {}
                for item in frames:
                    with (staged_path / item.image_reference).open("rb") as stream:
                        checksums[f"{final_relative}/{item.image_reference}"] = (
                            file_digest(stream, "sha256").hexdigest()
                        )
                color_meta = {
                    "color_policy": "source_rgb8", "alpha_mode": "straight",
                    "premultiplied": False, "scene_linear": False,
                    "pixel_encoding": "source_uint8",
                    "alpha_extraction": executed.extraction.diagnostics,
                }
                (staged_path / "color_policy.json").write_text(
                    json.dumps(color_meta, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                if cancel():
                    raise HostSessionError("Render cancelled before publication.")
                prepared.validate_current(*context())
                if not staging_lease.owns_directory(staged_path):
                    raise HostSessionError("Render staging ownership changed.")
                rename_no_replace(staged_path, final_path)
                published_path = final_path
                directory_durability_barrier(renders_root)
                if not staging_lease.detach_marker(marker_directory=final_path):
                    raise HostSessionError("Render staging marker could not be detached.")
                if cancel():
                    raise HostSessionError("Render cancelled before project registration.")
                prepared.validate_current(*context())
                if compare_media(
                    shot.media, self._media_reader.inspect(media_path),
                ).requires_review:
                    raise HostSessionError("Source media changed before project registration.")
                if self._render_input_fingerprint(path, shot, layer) != input_fingerprint:
                    raise HostSessionError("Render inputs changed before project registration.")
                published_frames = [
                    item.model_copy(update={
                        "image_reference": f"{final_relative}/{item.image_reference}",
                    }) for item in frames
                ]
                render = SmartLayerRender(
                    version=version, operation_id=operation_id,
                    input_fingerprint=input_fingerprint,
                    source_layer_version=prepared.layer_version,
                    frame_start=shot.range_start, frame_end=shot.range_end,
                    frames=published_frames, checksums=checksums,
                    alpha_extraction=executed.extraction.alpha_extraction,
                )
                layer.renders.append(render)
                previous_counter = layer.render_version_counter
                layer.render_version_counter = version
                try:
                    self.save()
                except HostSessionError as exc:
                    recovery_owns_render = self._save_failure_recovery_committed(exc)
                    if not recovery_owns_render:
                        layer.renders.pop()
                        layer.render_version_counter = previous_counter
                    raise
                save_succeeded = True
                return {
                    "host_api_version": HOST_API_VERSION,
                    "project_id": str(project.id), "shot_id": str(shot_id),
                    "layer_id": str(layer_id), "render_version": version,
                    "frame_start": shot.range_start, "frame_end": shot.range_end,
                    "frame_count": len(published_frames), "render_path": str(final_path),
                    "color_policy": "source_rgb8", "premultiplied": False,
                    "alpha_extraction": executed.extraction.alpha_extraction.model_dump(
                        mode="json",
                    ),
                    "operation_id": str(operation_id) if operation_id is not None else None,
                    "input_fingerprint": input_fingerprint,
                    "deduplicated": False, "published_to_project": True,
                }
            except (OSError, ValueError, RuntimeError) as exc:
                raise HostSessionError(f"Could not render clip: {exc}") from exc
            finally:
                try:
                    try:
                        if engine is not None:
                            engine.shutdown()
                    finally:
                        if frame_stream is not None:
                            close_stream = getattr(frame_stream, "close", None)
                            if callable(close_stream):
                                close_stream()
                finally:
                    if staging_lease is not None:
                        cleanup_path = published_path or staged_path
                        if cleanup_path is not None:
                            if recovery_owns_render or save_succeeded:
                                staging_lease.release(marker_directory=cleanup_path)
                            else:
                                staging_lease.remove_directory(cleanup_path)

    @staticmethod
    def _render_input_fingerprint(path: Path, shot: Shot, layer: SmartLayer) -> str:
        from nova_layer.app.render_operation import layer_frame_sources

        masks = []
        for number, reference in layer_frame_sources(layer):
            source = resolve_within_root(path, reference, must_exist=True, expect="file")
            with source.open("rb") as stream:
                masks.append((number, reference, file_digest(stream, "sha256").hexdigest()))
        recipe = layer.alpha_extraction_recipe.model_dump(mode="json")
        # Schema 1.5 added foreground_color; omit its legacy value so fingerprints of
        # unchanged recipes stay identical to those recorded before the upgrade.
        if recipe.get("foreground_color") == "source":
            recipe.pop("foreground_color")
        if recipe.get("temporal_smoothing") == "off":  # Schema 1.6 field, same reasoning
            recipe.pop("temporal_smoothing")
        if recipe.get("research_prior") == "off":  # Schema 1.7 field, same reasoning
            recipe.pop("research_prior")
        if recipe.get("matting_input_resample") == "bilinear":  # Schema 1.8 field
            recipe.pop("matting_input_resample")
        if recipe.get("matting_subjects") == "together":  # Schema 1.9 field
            recipe.pop("matting_subjects")
        data = {
            "shot_id": str(shot.id), "layer_id": str(layer.id),
            "layer_version": layer.version,
            "frame_start": shot.range_start, "frame_end": shot.range_end,
            "media_fingerprint": shot.media.fingerprint,
            "recipe": recipe,
            "masks": masks,
        }
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return f"sha256:{sha256(encoded).hexdigest()}"

    def render_preflight(
        self, *, shot_id: UUID, layer_id: UUID, verify_masks: bool = False,
    ) -> dict[str, Any]:
        """Inspect a selected render target without inference, staging or saving.

        Opening a session still uses the normal exclusive package lease and load
        recovery semantics. This is a readiness report, not a reusable render token.
        """
        with self._session_guard:
            project, path = self._project, self._package_path
            if project is None or path is None:
                raise HostSessionError("No project is open.")
            if self._package_lease is None or not self._package_lease.matches(path):
                raise HostSessionError("No exclusive project package lease is active.")
            report: dict[str, Any] = {
                "host_api_version": HOST_API_VERSION, "ready": False,
                "project_id": str(project.id), "shot_id": str(shot_id),
                "layer_id": str(layer_id), "reason": "", "request": None,
                "validation": {
                    "mask_check": "decode" if verify_masks else "existence",
                    "verified_mask_files": 0,
                    "source_metadata_checked": False,
                },
            }
            try:
                if self._store.has_recovery(path):
                    raise RenderOperationError("Resolve the pending recovery journal first.")
                shots = [s for seq in project.sequences for s in seq.shots if s.id == shot_id]
                if len(shots) != 1:
                    raise RenderOperationError("Requested shot is missing or ambiguous.")
                shot = shots[0]
                layers = [layer for layer in shot.smart_layers if layer.id == layer_id]
                if len(layers) != 1:
                    raise RenderOperationError("Requested layer is missing or ambiguous.")
                layer = layers[0]
                if shot.media.source_path is None:
                    raise RenderOperationError("Source media is not linked.")
                info = self._media_reader.inspect(Path(shot.media.source_path))
                change = compare_media(shot.media, info)
                if change.fingerprint:
                    raise RenderOperationError(
                        "Source media content has changed; relink and review.",
                    )
                if change.metadata:
                    raise RenderOperationError(
                        "Source media dimensions, frame count, frame rate or decode metadata "
                        "differ from project; "
                        "relink and review.",
                    )
                report["validation"]["source_metadata_checked"] = True

                def mask_exists(reference: str) -> bool:
                    try:
                        resolve_within_root(path, reference, must_exist=True, expect="file")
                    except UnsafePackagePathError:
                        return False
                    return True

                mode = layer.alpha_extraction_recipe.mode
                prepared = prepare_render_operation(
                    project, shot_id=shot_id, layer_id=layer_id,
                    session_key=(id(project), str(path)), mask_exists=mask_exists,
                    provider_probe=(lambda: (True, "Direct mask composition; no model required."))
                    if mode == "mask_refine" else lambda: matting_availability(mode),
                )
                if verify_masks:
                    from nova_layer.adapters.persistence.mask_validation import validate_mask_png

                    checked: set[str] = set()
                    for _, reference in prepared.clip.sources:
                        if reference in checked:
                            continue
                        validate_mask_png(path, reference, width=info.width, height=info.height)
                        checked.add(reference)
                        report["validation"]["verified_mask_files"] = len(checked)
                    prepared.validate_current(project, (id(project), str(path)))
                report.update(ready=True, request={
                    "layer_version": prepared.layer_version,
                    "frame_start": prepared.clip.frame_start,
                    "frame_end": prepared.clip.frame_end,
                    "frame_count": len(prepared.clip.sources),
                    "recipe": prepared.clip.recipe.model_dump(mode="json"),
                    "execution": "direct_mask" if mode == "mask_refine" else "matting",
                })
            except (RenderOperationError, MediaReadError, OSError, ValueError, ImportError) as exc:
                report["reason"] = str(exc)
            return report

    def _status_locked(self) -> dict[str, Any]:
        if self._project is None or self._package_path is None:
            return {
                "open": False,
                "package_path": None,
                "project": None,
                "shot": None,
                "smart_layer": None,
                "renders": [],
                "media": None,
                "production_ready": {"eligible": False, "blockers": ["No project is open."]},
                "host_api_version": HOST_API_VERSION,
            }
        shot = self._active_shot()
        layer = self._active_layer(shot)
        renders = self.list_renders()
        blockers = (
            production_ready_blockers(layer, shot=shot)
            if layer is not None else ("No Smart Layer.",)
        )
        if not blockers and layer is not None:
            candidate = current_render_for_production(layer, shot=shot)
            if candidate is not None:
                _, integrity_issues = verify_render_assets(self._package_path, candidate)
                blockers = tuple(
                    f"Render integrity verification failed: {issue}"
                    for issue in integrity_issues
                )
        return {
            "open": True,
            "package_path": str(self._package_path),
            "schema_version": self._project.schema_version,
            "project": {
                "id": str(self._project.id),
                "name": self._project.name,
                "sequence_count": len(self._project.sequences),
            },
            "shot": None
            if shot is None
            else {
                "id": str(shot.id),
                "name": shot.name,
                "range_start": shot.range_start,
                "range_end": shot.range_end,
                "master_frame": shot.master_frame,
                "media_link_state": shot.media.link_state.value,
                "frame_count": shot.media.frame_count,
                "frame_rate": shot.media.frame_rate,
                "width": shot.media.width,
                "height": shot.media.height,
                "source_path": shot.media.source_path,
            },
            "media": self.media_status(),
            "smart_layer": None
            if layer is None
            else {
                "id": str(layer.id),
                "name": layer.name,
                "version": layer.version,
                "maturity_state": layer.object_identity.maturity_state.value,
                "lifecycle_state": layer.object_identity.lifecycle_state.value,
                "confidence": layer.object_identity.confidence,
                "render_version_counter": layer.render_version_counter,
            },
            "renders": renders,
            "production_ready": {
                "eligible": not blockers,
                "blockers": list(blockers),
                "current_maturity": (
                    None if layer is None else layer.object_identity.maturity_state.value
                ),
            },
            "host_api_version": HOST_API_VERSION,
        }

    def list_renders(
        self, *, shot_id: UUID | None = None, layer_id: UUID | None = None,
    ) -> list[dict[str, Any]]:
        with self._session_guard:
            return self._list_renders_locked(shot_id=shot_id, layer_id=layer_id)

    def _list_renders_locked(
        self, *, shot_id: UUID | None = None, layer_id: UUID | None = None,
    ) -> list[dict[str, Any]]:
        if (shot_id is None) != (layer_id is None):
            raise HostSessionError("Provide both shot_id and layer_id to list a target.")
        if shot_id is not None and layer_id is not None:
            if self._project is None:
                raise HostSessionError("No project is open.")
            shots = [
                shot for seq in self._project.sequences for shot in seq.shots
                if shot.id == shot_id
            ]
            if len(shots) != 1:
                raise HostSessionError("Requested shot is missing or ambiguous.")
            layers = [layer for layer in shots[0].smart_layers if layer.id == layer_id]
            if len(layers) != 1:
                raise HostSessionError("Requested layer is missing or ambiguous.")
            selected_layer: SmartLayer | None = layers[0]
        else:
            selected_layer = self._active_layer(self._active_shot())
        if selected_layer is None:
            return []
        return [
            {
                "version": render.version,
                "frame_start": render.frame_start,
                "frame_end": render.frame_end,
                "frame_count": len(render.frames),
                "protected": render.protected,
                "source_layer_version": render.source_layer_version,
                "operation_id": str(render.operation_id) if render.operation_id else None,
                "input_fingerprint": render.input_fingerprint,
                "alpha_extraction": (
                    render.alpha_extraction.model_dump(mode="json")
                    if render.alpha_extraction is not None else None
                ),
            }
            for render in selected_layer.renders
        ]

    def media_status(self) -> dict[str, Any] | None:
        with self._session_guard:
            return self._media_status_locked()

    def _media_status_locked(self) -> dict[str, Any] | None:
        shot = self._active_shot()
        if shot is None:
            return None
        source = shot.media.source_path
        return {
            "source_path": source,
            "relative_path": shot.media.relative_path,
            "fingerprint": shot.media.fingerprint,
            "link_state": shot.media.link_state.value,
            "frame_count": shot.media.frame_count,
            "frame_rate": shot.media.frame_rate,
            "width": shot.media.width,
            "height": shot.media.height,
        }

    def validate_media_link(self) -> dict[str, Any]:
        with self._session_guard:
            return self._validate_media_link_locked()

    def _validate_media_link_locked(self) -> dict[str, Any]:
        shot = self._require_shot()
        source = shot.media.source_path
        if source is None:
            shot.media.link_state = MediaLinkState.MISSING
            return {
                "link_state": MediaLinkState.MISSING.value,
                "message": "Source media path is not set.",
            }
        try:
            info = self._media_reader.inspect(Path(source))
        except (MediaReadError, OSError, ValueError) as exc:
            shot.media.link_state = MediaLinkState.MISSING
            return {"link_state": MediaLinkState.MISSING.value, "message": str(exc)}
        if compare_media(shot.media, info).requires_review:
            shot.media.link_state = MediaLinkState.CHANGED
            return {
                "link_state": MediaLinkState.CHANGED.value,
                "message": "Source media content or interpretation has changed.",
            }
        shot.media.link_state = MediaLinkState.LINKED
        return {
            "link_state": MediaLinkState.LINKED.value,
            "message": "Source media linked.",
        }

    def relink_media(
        self,
        media_path: Path | str,
        *,
        accept_changed: bool = False,
    ) -> dict[str, Any]:
        with self._session_guard:
            return self._relink_media_locked(
                media_path,
                accept_changed=accept_changed,
            )

    def _relink_media_locked(
        self,
        media_path: Path | str,
        *,
        accept_changed: bool,
    ) -> dict[str, Any]:
        shot = self._require_shot()
        path = Path(media_path).expanduser().resolve()
        try:
            info = self._media_reader.inspect(path)
        except (MediaReadError, OSError, ValueError) as exc:
            raise HostSessionError(str(exc)) from exc
        change = compare_media(shot.media, info)
        if change.requires_review and not accept_changed:
            shot.media.link_state = MediaLinkState.CHANGED
            raise HostSessionError(
                "Replacement content or interpretation differs from the original. "
                "Pass accept_changed=true to confirm."
            )
        if shot.range_end >= info.frame_count:
            raise HostSessionError(
                "Replacement media is shorter than the saved Shot Range and cannot be linked."
            )
        assert self._project is not None
        project_before_relink = self._project.model_copy(deep=True)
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
        if change.requires_review:
            for layer in shot.smart_layers:
                invalidate_for_media_change(layer)
        try:
            self.save()
        except HostSessionError as exc:
            if not self._save_failure_recovery_committed(exc):
                self._project = project_before_relink
            raise
        return {
            "link_state": MediaLinkState.LINKED.value,
            "source_path": shot.media.source_path,
            "fingerprint": shot.media.fingerprint,
            "accepted_changed_fingerprint": change.fingerprint,
            "accepted_changed_metadata": change.metadata,
            "requires_new_hypothesis": change.requires_review,
        }

    def promote_production_ready(self) -> dict[str, Any]:
        with self._session_guard:
            return self._promote_production_ready_locked()

    def _promote_production_ready_locked(self) -> dict[str, Any]:
        layer = self._require_layer()
        assert self._project is not None
        shot = self._active_shot()
        assert shot is not None and self._package_path is not None
        candidate = current_render_for_production(layer, shot=shot)
        if candidate is not None:
            _, issues = verify_render_assets(self._package_path, candidate)
            if issues:
                raise HostSessionError(
                    "Current Smart Layer render failed integrity verification: "
                    + "; ".join(issues)
                )
        project_before_promotion = self._project.model_copy(deep=True)
        try:
            promote_to_production_ready(layer, shot=shot)
        except MaturityPromotionError as exc:
            raise HostSessionError(str(exc)) from exc
        try:
            self.save()
        except HostSessionError as exc:
            if not self._save_failure_recovery_committed(exc):
                self._project = project_before_promotion
            raise
        return {
            "maturity_state": layer.object_identity.maturity_state.value,
            "layer_version": layer.version,
            "decision": "smart_layer_promoted_to_production_ready",
        }

    @staticmethod
    def _save_failure_recovery_committed(exc: HostSessionError) -> bool:
        """Return whether a visible recovery journal owns the failed mutation."""
        cause = exc.__cause__
        return isinstance(cause, ProjectStoreError) and cause.recovery_committed

    def export_render(
        self,
        destination_directory: Path | str,
        *,
        version: int | None = None,
        format: str | ExportFormat = ExportFormat.PNG_SEQUENCE,
        shot_id: UUID | None = None,
        layer_id: UUID | None = None,
    ) -> dict[str, Any]:
        with self._session_guard:
            return self._export_render_locked(
                destination_directory,
                version=version,
                format=format,
                shot_id=shot_id,
                layer_id=layer_id,
            )

    def _export_render_locked(
        self,
        destination_directory: Path | str,
        *,
        version: int | None,
        format: str | ExportFormat,
        shot_id: UUID | None,
        layer_id: UUID | None,
    ) -> dict[str, Any]:
        from nova_layer.export_render import export_render_from_project

        if self._package_path is None:
            raise HostSessionError("No project is open.")
        try:
            export_format = (
                format if isinstance(format, ExportFormat) else ExportFormat(str(format))
            )
        except ValueError as exc:
            raise HostSessionError(f"Unsupported export format: {format}") from exc
        try:
            path = export_render_from_project(
                self._package_path,
                Path(destination_directory),
                version=version,
                format=export_format,
                shot_id=shot_id,
                layer_id=layer_id,
                lease=self._package_lease,
            )
        except Exception as exc:  # noqa: BLE001 - host boundary normalizes errors
            raise HostSessionError(f"Smart Layer export failed: {exc}") from exc
        return {
            "path": str(path),
            "format": export_format.value,
            "manifest": str(path / "manifest.json"),
        }

    def _require_shot(self) -> Shot:
        shot = self._active_shot()
        if shot is None:
            raise HostSessionError("No Shot is available.")
        return shot

    def _require_layer(self) -> SmartLayer:
        layer = self._active_layer(self._active_shot())
        if layer is None:
            raise HostSessionError("No Smart Layer is available.")
        return layer

    def _active_shot(self) -> Shot | None:
        if self._project is None or not self._project.sequences:
            return None
        shots = self._project.sequences[0].shots
        return shots[0] if shots else None

    def _active_layer(self, shot: Shot | None) -> SmartLayer | None:
        if shot is None or not shot.smart_layers:
            return None
        return shot.smart_layers[0]
