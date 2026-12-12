"""Request validation. Output is built as plain dicts elsewhere; only input is modelled here.

Departure from the plan: pydantic is replaced by hand-written validation (standard library only).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import config
from .images import DecodedImage, ImageError, decode_image
from .screening import contains_private_data

ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_SAFE_KEY = re.compile(r"[A-Za-z0-9_.-]{1,64}")

ERROR_MESSAGES = {
    "invalid_json": "The request is not valid JSON.",
    "invalid_field": "A field is missing, has the wrong type or an unsupported value.",
    "unknown_field": "The request has a field that is not accepted.",
    "image_unreadable": "An image is missing, is not base64 JPEG or PNG, or cannot be read.",
    "image_too_large": "An image is over the size limit.",
    "image_size_mismatch": "The two images must have the same width and height.",
    "invalid_mask": "The mask is missing, malformed or outside the photo.",
    "duplicate_object_id": "Each object_id must be unique within the request.",
    "too_many_objects": "The request has more objects than the limit.",
    "forbidden_data": "A text field holds an email address or a long digit string. Remove it.",
}

STATE_VALUES = {
    "battery": ("ok", "swollen_or_damaged"),
    "ownership": ("personal", "work_school"),
    "powers_on": ("yes", "no"),
    "can_unlock": ("yes", "no"),
    "disk_encryption": ("on", "off"),
    "stuck_part": ("yes", "no"),
}
INTENT_VALUES = {
    "disposal_route": ("recycle", "sell", "donate", "trade_in"),
    "backup_status": ("done", "not_done", "not_needed"),
    "data_sensitivity": ("personal", "high"),
    "erase_result": ("not_tried", "done", "failed"),
}
_TOP_KEYS = {"request_id", "image", "objects"}
_OBJECT_KEYS = {
    "object_id", "mask", "bbox_xyxy", "classification", "details",
    "category_confirmed", "category_choice", "question", "state", "intent",
}


def error(code: str, field_name: str | None = None) -> dict:
    return {"code": code, "field": field_name, "message": ERROR_MESSAGES[code]}


def _safe_key(key: object) -> str:
    safe = isinstance(key, str) and _SAFE_KEY.fullmatch(key) and not contains_private_data(key)
    return key if safe else "<invalid key>"


def _is_number(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    # A huge int overflows float(); no accepted number is anywhere near this limit.
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 10**15


@dataclass
class ObjectInput:
    position: int  # 1-based
    object_id: str | None  # None when invalid
    errors: list[dict] = field(default_factory=list)
    label: str = ""
    confidence: float = 0.0
    brand: str | None = None
    brand_origin: str = "user"  # or "classifier": who supplied the brand
    polygon: list[tuple[float, float]] = field(default_factory=list)
    state: dict[str, str] = field(default_factory=dict)  # only answers actually sent (not unknown)
    intent: dict[str, str] = field(default_factory=dict)
    category_confirmed: bool = False
    category_choice: str | None = None
    question: str | None = None

    @property
    def display_id(self) -> str:
        return self.object_id if self.object_id else f"#{self.position}"

    @property
    def valid(self) -> bool:
        return not self.errors


@dataclass
class ParsedRequest:
    request_id: str | None = None
    errors: list[dict] = field(default_factory=list)  # whole-request errors
    full: DecodedImage | None = None
    annotated: DecodedImage | None = None
    objects: list[ObjectInput] = field(default_factory=list)


def parse_request(raw: object) -> ParsedRequest:
    parsed = ParsedRequest()
    errs = parsed.errors
    if not isinstance(raw, dict):
        errs.append(error("invalid_field", "request"))
        return parsed
    for key in raw:
        if key not in _TOP_KEYS:
            errs.append(error("unknown_field", _safe_key(key)))

    request_id = raw.get("request_id")
    if not isinstance(request_id, str) or not ID_PATTERN.fullmatch(request_id):
        errs.append(error("invalid_field", "request_id"))
    elif contains_private_data(request_id):
        errs.append(error("forbidden_data", "request_id"))
    else:
        parsed.request_id = request_id

    _parse_images(raw.get("image"), parsed)

    objects = raw.get("objects")
    if not isinstance(objects, list) or not objects:
        errs.append(error("invalid_field", "objects"))
    elif len(objects) > config.MAX_OBJECTS:
        errs.append(error("too_many_objects", "objects"))
    else:
        seen: set[str] = set()
        for position, item in enumerate(objects, start=1):
            obj = _parse_object(item, position, parsed.full)
            if obj.object_id is not None:
                if obj.object_id in seen:
                    errs.append(error("duplicate_object_id", "objects"))
                seen.add(obj.object_id)
            parsed.objects.append(obj)
    return parsed


def _parse_images(image: object, parsed: ParsedRequest) -> None:
    errs = parsed.errors
    if not isinstance(image, dict):
        errs.append(error("image_unreadable", "image"))
        return
    for key in image:
        if key not in ("full", "annotated"):
            errs.append(error("unknown_field", "image." + _safe_key(key)))
    decoded: dict[str, DecodedImage] = {}
    for name in ("full", "annotated"):
        try:
            decoded[name] = decode_image(image.get(name))
        except ImageError as exc:
            errs.append(error(exc.code, f"image.{name}"))
    if len(decoded) == 2:
        if decoded["full"].size != decoded["annotated"].size:
            errs.append(error("image_size_mismatch", "image"))
        else:
            parsed.full, parsed.annotated = decoded["full"], decoded["annotated"]


def _parse_object(item: object, position: int, full: DecodedImage | None) -> ObjectInput:
    obj = ObjectInput(position=position, object_id=None)
    errs = obj.errors
    if not isinstance(item, dict):
        errs.append(error("invalid_field", "objects"))
        return obj
    for key in item:
        if key not in _OBJECT_KEYS:
            errs.append(error("unknown_field", _safe_key(key)))

    object_id = item.get("object_id")
    if not isinstance(object_id, str) or not ID_PATTERN.fullmatch(object_id):
        errs.append(error("invalid_field", "object_id"))
    elif contains_private_data(object_id):
        errs.append(error("forbidden_data", "object_id"))
    else:
        obj.object_id = object_id

    _parse_classification(item.get("classification"), obj)
    _parse_brand(item.get("details"), obj)
    _parse_mask(item, obj, full)
    _parse_answers(item.get("state"), STATE_VALUES, "state", obj.state, errs)
    _parse_answers(item.get("intent"), INTENT_VALUES, "intent", obj.intent, errs)

    confirmed = item.get("category_confirmed", False)
    if isinstance(confirmed, bool):
        obj.category_confirmed = confirmed
    else:
        errs.append(error("invalid_field", "category_confirmed"))
    choice = item.get("category_choice")
    if choice is not None:
        if isinstance(choice, str) and choice in config.CATEGORY_IDS:
            obj.category_choice = choice
        else:
            errs.append(error("invalid_field", "category_choice"))
    question = item.get("question")
    if question is not None:
        if not isinstance(question, str) or len(question) > config.MAX_QUESTION:
            errs.append(error("invalid_field", "question"))
        elif contains_private_data(question):
            errs.append(error("forbidden_data", "question"))
        elif question.strip():
            obj.question = question.strip()
    return obj


def _parse_classification(cls: object, obj: ObjectInput) -> None:
    errs = obj.errors
    if not isinstance(cls, dict):
        errs.append(error("invalid_field", "classification"))
        return
    for key in cls:
        if key not in ("label", "confidence"):
            errs.append(error("unknown_field", "classification." + _safe_key(key)))
    label = cls.get("label")
    if not isinstance(label, str) or not label.strip() or len(label) > config.MAX_LABEL:
        errs.append(error("invalid_field", "classification.label"))
    elif contains_private_data(label):
        errs.append(error("forbidden_data", "classification.label"))
    else:
        obj.label = label
    conf = cls.get("confidence")
    if not _is_number(conf) or not 0 <= conf <= 1:
        errs.append(error("invalid_field", "classification.confidence"))
    else:
        obj.confidence = float(conf)


def _parse_brand(details: object, obj: ObjectInput) -> None:
    if details is None:
        return
    errs = obj.errors
    if not isinstance(details, dict):
        errs.append(error("invalid_field", "details"))
        return
    for key in details:
        if key not in ("brand", "brand_origin"):
            errs.append(error("unknown_field", "details." + _safe_key(key)))
    origin = details.get("brand_origin")
    if origin in ("classifier", "user"):
        obj.brand_origin = origin
    elif origin is not None:
        errs.append(error("invalid_field", "details.brand_origin"))
    brand = details.get("brand")
    if brand is None:
        return
    if not isinstance(brand, str) or len(brand) > config.MAX_BRAND:
        errs.append(error("invalid_field", "details.brand"))
    elif contains_private_data(brand):
        errs.append(error("forbidden_data", "details.brand"))
    else:
        obj.brand = brand.strip() or None  # cleaned and matched later; "unknown" handled there


def _parse_mask(item: dict, obj: ObjectInput, full: DecodedImage | None) -> None:
    """A polygon of 3 to 2000 points, or (departure from the plan) a bbox_xyxy fallback."""
    errs = obj.errors
    mask, bbox = item.get("mask"), item.get("bbox_xyxy")
    if mask is not None and bbox is not None:
        errs.append(error("invalid_field", "bbox_xyxy"))
        return
    if mask is None and bbox is None:
        errs.append(error("invalid_mask", "mask"))
        return
    if bbox is not None:
        ok = (isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(v) for v in bbox)
              and bbox[0] < bbox[2] and bbox[1] < bbox[3])
        if not ok:
            errs.append(error("invalid_mask", "bbox_xyxy"))
            return
        x1, y1, x2, y2 = (float(v) for v in bbox)
        points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        name = "bbox_xyxy"
    else:
        if (not isinstance(mask, list)
                or not config.MASK_MIN_POINTS <= len(mask) <= config.MASK_MAX_POINTS
                or not all(isinstance(p, list) and len(p) == 2 and all(_is_number(v) for v in p) for p in mask)):
            errs.append(error("invalid_mask", "mask"))
            return
        points = [(float(p[0]), float(p[1])) for p in mask]
        name = "mask"
    if full is not None:
        width, height = full.size
        if not all(0 <= x <= width and 0 <= y <= height for x, y in points):
            errs.append(error("invalid_mask", name))
            return
    obj.polygon = points


def _parse_answers(block: object, allowed: dict, prefix: str, out: dict, errs: list) -> None:
    if block is None:
        return
    if not isinstance(block, dict):
        errs.append(error("invalid_field", prefix))
        return
    for key, value in block.items():
        if key not in allowed:
            errs.append(error("unknown_field", f"{prefix}.{_safe_key(key)}"))
        elif not isinstance(value, str) or (value != "unknown" and value not in allowed[key]):
            errs.append(error("invalid_field", f"{prefix}.{key}"))
        elif value != "unknown":
            out[key] = value
