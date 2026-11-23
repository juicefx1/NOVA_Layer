"""Read-only, Qt-free PNG integrity checks for headless preflight."""

from __future__ import annotations

import warnings
from pathlib import Path

from nova_layer.adapters.persistence.safe_paths import resolve_within_root


class MaskValidationError(ValueError):
    pass


def validate_mask_png(
    package_path: Path, reference: str, *, width: int, height: int,
) -> None:
    """Check path containment, PNG integrity, dimensions and pixel decoding.

    Does not modify or normalize pixels. This is not a semantic mask-quality check.
    Pillow is loaded only when deep validation is explicitly requested.
    """
    from PIL import Image

    source = resolve_within_root(package_path, reference, must_exist=True, expect="file")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with source.open("rb") as stream:
                for verify_structure in (True, False):
                    stream.seek(0)
                    with Image.open(stream) as image:
                        if image.format != "PNG":
                            raise MaskValidationError(f"Mask is not PNG: {reference}")
                        if image.size != (width, height):
                            raise MaskValidationError(
                                f"Mask dimensions differ from source: {reference} "
                                f"({image.width}x{image.height}, expected {width}x{height})",
                            )
                        if image.mode != "L":
                            raise MaskValidationError(
                                f"Mask must be an 8-bit grayscale PNG: {reference}",
                            )
                        # Verify CRC/structure, then actually decode the same open file.
                        if verify_structure:
                            image.verify()
                        else:
                            image.load()
    except (OSError, SyntaxError, ValueError,
            Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise MaskValidationError(f"Mask validation failed for {reference}: {exc}") from exc
