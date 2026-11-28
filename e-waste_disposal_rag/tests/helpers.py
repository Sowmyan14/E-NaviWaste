"""Small builders shared by tests: fake photos and the plan's base request."""
from __future__ import annotations

import base64
import copy
import io

from PIL import Image


def make_image_b64(size=(200, 150), fmt="JPEG", color=(120, 60, 30), exif: bytes | None = None) -> str:
    img = Image.new("RGB", size, color)
    out = io.BytesIO()
    kwargs = {"exif": exif} if exif else {}
    img.save(out, format=fmt, **kwargs)
    return base64.b64encode(out.getvalue()).decode()


def base_request(**changes) -> dict:
    """The plan's base request: one Apple phone, label smartphone, confidence 0.94, no answers."""
    req = {
        "request_id": "demo-001",
        "image": {"full": make_image_b64(), "annotated": make_image_b64(color=(30, 60, 120))},
        "objects": [{
            "object_id": "obj-1",
            "mask": [[20, 10], [140, 10], [140, 120], [20, 120]],
            "classification": {"label": "smartphone", "confidence": 0.94},
            "details": {"brand": "Apple"},
        }],
    }
    req.update(copy.deepcopy(changes))
    return req


def obj_with(req: dict, index: int = 0, **changes) -> dict:
    """Update one object in place and return the request."""
    for key, value in changes.items():
        if key in ("state", "intent") and key in req["objects"][index]:
            req["objects"][index][key].update(value)
        else:
            req["objects"][index][key] = value
    return req


def second_object(req: dict, **changes) -> dict:
    other = copy.deepcopy(req["objects"][0])
    other["object_id"] = "obj-2"
    other.update(changes)
    req["objects"].append(other)
    return req
