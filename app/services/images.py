"""Bounded decoding and preprocessing for prediction uploads.

The exported MobileNetV2 bundle embeds rescaling (``x / 127.5 - 1``), so this
module must hand the model float32 pixels in ``[0, 255]``. Decoding mirrors
``ml.pipeline.decode_rgb``: first frame, EXIF transpose, RGB, Pillow bilinear
resize, no cropping and no extra normalization.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 7 * 1024 * 1024
MAX_DECODED_PIXELS = 20_000_000
ALLOWED_FORMATS = frozenset({"JPEG", "PNG"})
DEFAULT_IMAGE_SIZE = (224, 224)

UNREADABLE_MESSAGE = "Upload a readable JPEG or PNG image."


class ImageUploadError(Exception):
    """A rejected upload with a stable client-facing code and status."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def decode_upload(
    raw: bytes | bytearray,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Decode one uploaded image into a float32 ``(H, W, 3)`` array in [0, 255]."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ImageUploadError(400, "invalid_image", UNREADABLE_MESSAGE)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ImageUploadError(
            413,
            "upload_too_large",
            f"Image files must be {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB or smaller.",
        )

    try:
        with Image.open(io.BytesIO(bytes(raw))) as opened:
            if opened.format not in ALLOWED_FORMATS:
                raise ImageUploadError(
                    415,
                    "unsupported_image_type",
                    "Upload a JPEG or PNG image. Other formats are not supported.",
                )
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise ImageUploadError(400, "invalid_image", UNREADABLE_MESSAGE)
            if width * height > MAX_DECODED_PIXELS:
                raise ImageUploadError(
                    413,
                    "image_too_large",
                    "The image dimensions are too large. Upload a photo under 20 megapixels.",
                )
            opened.seek(0)
            frame = ImageOps.exif_transpose(opened).convert("RGB")
            frame = frame.resize(
                (int(image_size[1]), int(image_size[0])), Image.Resampling.BILINEAR
            )
            pixels = np.asarray(frame, dtype=np.float32)
    except ImageUploadError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageUploadError(
            413,
            "image_too_large",
            "The image dimensions are too large. Upload a photo under 20 megapixels.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageUploadError(400, "invalid_image", UNREADABLE_MESSAGE) from exc

    expected = (int(image_size[0]), int(image_size[1]), 3)
    if pixels.shape != expected:
        raise ImageUploadError(400, "invalid_image", UNREADABLE_MESSAGE)
    return pixels
