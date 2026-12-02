"""Reduced previews of the segment images, which the pages show instead of the original frames.
The original frames are only in the dataset downloads."""

import io
from pathlib import Path

from PIL import Image

#: The longer side of a preview at most, in pixels.
PREVIEW_MAX_SIZE_PX = 960
_JPEG_QUALITY = 85


def make_image_preview(path: Path, max_size_px: int = PREVIEW_MAX_SIZE_PX) -> bytes:
    """Return a JPEG of an image, reduced so that its longer side is at most `max_size_px`. A
    smaller image keeps its size."""
    with Image.open(path) as image:
        preview = image.convert("RGB")
    preview.thumbnail((max_size_px, max_size_px), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=_JPEG_QUALITY)
    return buffer.getvalue()
