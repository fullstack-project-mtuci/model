from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from ..core.config import Settings
from .exceptions import ReceiptProcessingError


@dataclass
class PreparedImage:
    image: Image.Image
    width: int
    height: int


def validate_upload(content_type: str, size: int, settings: Settings) -> None:
    if size == 0:
        raise ReceiptProcessingError("Empty file received", status_code=400)
    if size > settings.max_file_size_bytes:
        raise ReceiptProcessingError("File exceeds allowed size", status_code=400)
    if settings.supported_content_types and content_type not in settings.supported_content_types:
        raise ReceiptProcessingError("Unsupported content type", status_code=415)


def prepare_image(data: bytes, settings: Settings) -> PreparedImage:
    try:
        image = Image.open(BytesIO(data))
    except UnidentifiedImageError as exc:
        raise ReceiptProcessingError("Uploaded file is not a valid image", status_code=400) from exc

    image = ImageOps.exif_transpose(image)
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")

    width, height = image.size
    min_dimension = max(width, height)
    if min_dimension < settings.min_dimension_px:
        raise ReceiptProcessingError("Image resolution is too low for reliable OCR", status_code=400)

    return PreparedImage(image=image, width=width, height=height)
