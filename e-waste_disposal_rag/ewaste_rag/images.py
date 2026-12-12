"""Decode, check, strip metadata from and resize the two request images. Nothing is written to disk."""
from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

from . import config


class ImageError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class DecodedImage:
    size: tuple[int, int]  # width, height of the original
    model_bytes: bytes  # metadata-free JPEG, longest side at most MODEL_IMAGE_SIDE


def decode_image(b64: object) -> DecodedImage:
    if not isinstance(b64, str) or not b64 or b64.startswith("data:"):
        raise ImageError("image_unreadable")
    if len(b64) > config.MAX_IMAGE_BYTES * 4 // 3 + 16:
        raise ImageError("image_too_large")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("image_unreadable") from None
    if len(raw) > config.MAX_IMAGE_BYTES:
        raise ImageError("image_too_large")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ("JPEG", "PNG", "MPO"):  # MPO: multi-picture JPEG; the first frame is used
                raise ImageError("image_unreadable")
            if max(img.size) > config.MAX_IMAGE_SIDE:
                raise ImageError("image_too_large")
            img.load()
            # Rebuild from raw pixels so EXIF, GPS, ICC and text chunks cannot survive.
            # Apply EXIF rotation first: masks refer to the photo as it is displayed.
            upright = ImageOps.exif_transpose(img)
            width, height = upright.size
            rgb = upright.convert("RGB")
            clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    except ImageError:
        raise
    except Image.DecompressionBombError:
        raise ImageError("image_too_large") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise ImageError("image_unreadable") from None
    if max(clean.size) > config.MODEL_IMAGE_SIDE:
        clean.thumbnail((config.MODEL_IMAGE_SIDE, config.MODEL_IMAGE_SIDE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    clean.save(out, format="JPEG", quality=92)
    return DecodedImage(size=(width, height), model_bytes=out.getvalue())
