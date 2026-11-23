"""Compare saved media interpretation with a newly inspected source."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from nova_layer.domain.models import MediaReference
from nova_layer.ports.media import MediaInfo


@dataclass(frozen=True, slots=True)
class MediaChange:
    fingerprint: bool
    metadata: bool

    @property
    def requires_review(self) -> bool:
        return self.fingerprint or self.metadata


def _time_base_differs(saved: str, inspected: str) -> bool:
    if saved == "1/1":
        return False
    try:
        return Fraction(saved) != Fraction(inspected)
    except (ValueError, ZeroDivisionError):
        return saved != inspected


def compare_media(saved: MediaReference, inspected: MediaInfo) -> MediaChange:
    """Treat known decode/timing changes as a new source interpretation.

    Legacy projects use ``1/1`` and ``None`` for unknown time base and pixel
    format. Those placeholders must not invalidate an otherwise identical file.
    """
    metadata_changed = (
        saved.frame_count != inspected.frame_count
        or abs(saved.frame_rate - inspected.frame_rate) > 1e-6
        or saved.width != inspected.width
        or saved.height != inspected.height
        or _time_base_differs(saved.time_base, inspected.time_base)
        or (saved.pixel_format is not None and saved.pixel_format != inspected.pixel_format)
    )
    return MediaChange(
        fingerprint=saved.fingerprint != inspected.fingerprint,
        metadata=metadata_changed,
    )
