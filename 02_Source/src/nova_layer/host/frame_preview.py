"""Ephemeral host preview value, not a published SmartLayerRender."""

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from nova_layer.domain.models import AlphaExtractionRecord
from nova_layer.object_workflow.ports.precision_extraction import RgbaImage


@dataclass(frozen=True, slots=True)
class HostFramePreview:
    project_id: UUID
    shot_id: UUID
    layer_id: UUID
    frame_number: int
    image: RgbaImage
    alpha_extraction: AlphaExtractionRecord
    color_policy: Literal["source_rgb8"] = "source_rgb8"
    premultiplied: Literal[False] = False


def write_preview_png(preview: HostFramePreview, destination: Path) -> None:
    """Publish a complete PNG without replacement; caller owns output lease.

    Requires hard-link support. No overwrite fallback is used for user-chosen
    destinations. A post-publication durability failure preserves the output.
    """
    from PIL import Image

    from nova_layer.adapters.persistence.durability import (
        directory_durability_barrier,
        sync_regular_file,
    )

    descriptor, name = tempfile.mkstemp(prefix=".nova-preview-", suffix=".png",
                                        dir=destination.parent)
    temporary = Path(name)
    published = False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            image = Image.frombytes("RGBA", (preview.image.width, preview.image.height),
                                    preview.image.data)
            image.save(stream, format="PNG")
        sync_regular_file(temporary)
        os.link(temporary, destination)
        published = True
        temporary.unlink()
        directory_durability_barrier(destination.parent)
    except (OSError, RuntimeError, ValueError) as exc:
        if published:
            raise RuntimeError(
                f"Preview was published at {destination}, but durability/cleanup could not be "
                "confirmed. The file was preserved; inspect it before retrying.",
            ) from exc
        raise
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            logging.getLogger(__name__).warning("Could not remove preview temporary: %s", temporary)
