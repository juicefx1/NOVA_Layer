from pathlib import Path

from nova_layer.app.media_identity import compare_media
from nova_layer.domain.models import MediaReference
from nova_layer.ports.media import MediaInfo


def _media() -> tuple[MediaReference, MediaInfo]:
    saved = MediaReference(
        relative_path="media/source.mov", fingerprint="sha256:same",
        frame_count=100, frame_rate=24.0, width=1920, height=1080,
    )
    inspected = MediaInfo(
        path=Path("/tmp/source.mov"), fingerprint="sha256:same",
        frame_count=100, frame_rate=24.0, width=1920, height=1080,
        time_base="1/24", pixel_format="yuv420p",
    )
    return saved, inspected


def test_legacy_unknown_decode_metadata_does_not_force_review() -> None:
    saved, inspected = _media()
    assert not compare_media(saved, inspected).requires_review


def test_known_time_base_and_pixel_format_changes_require_review() -> None:
    saved, inspected = _media()
    saved.time_base = "2/48"
    saved.pixel_format = "yuv420p"
    assert not compare_media(saved, inspected).requires_review
    saved.time_base = "1/25"
    assert compare_media(saved, inspected).metadata
    saved.time_base = "1/24"
    saved.pixel_format = "yuv444p"
    assert compare_media(saved, inspected).metadata


def test_malformed_saved_time_base_is_treated_as_change_not_a_crash() -> None:
    saved, inspected = _media()
    saved.time_base = "unknown"
    assert compare_media(saved, inspected).metadata
