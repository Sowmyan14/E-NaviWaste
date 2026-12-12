"""One object for everything a "Get disposal plan" click produces, built without any UI.

The values are data, not display text: codes such as an escalation's destination are turned into
sentences by the app.
"""
from __future__ import annotations

import base64
import io
import logging
import secrets
import string
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

from ewaste_locator.find_recyclers import RADIUS_MILES, LocatorError, find_recyclers
from ewaste_rag import config as rag_config
from ewaste_rag.api import Deps, assess

from .devices import BY_NAME, Device, match_device

Source = Literal["classifier", "guidance", "dropoffs"]


class Problem(BaseModel):
    source: Source
    level: Literal["notice", "warning", "error"]  # notice: the step still ran
    message: str


class Photo(BaseModel):
    width: int
    height: int
    annotated_jpeg: bytes  # shrunk to the size the guidance model sees


class DetectionSummary(BaseModel):
    items: list[dict]  # classifier items, most confident first
    chosen_id: str | None
    warnings: list[str]  # warning codes of the chosen item


class ChosenDevice(BaseModel):
    name: str
    rag_category: str
    locator_column: str | None
    brand: str | None  # only when the detected item is the chosen device
    confidence: float | None  # the classifier's, under the same condition
    how_chosen: Literal["classifier", "user"]


class Link(BaseModel):
    title: str
    url: str


class Reason(BaseModel):
    condition: str
    go_to: str
    what_to_do: str


class Escalation(BaseModel):
    destination: str
    what_to_do: str
    reasons: list[Reason]
    links: list[Link]


class ChecklistItem(BaseModel):
    text: str
    emphasize: bool
    source_urls: list[str]


class Sentence(BaseModel):
    text: str


class Warning_(BaseModel):
    condition: str
    go_to_text: str


class Assumption(BaseModel):
    field: str
    value: str
    correct_it: str


class Question(BaseModel):
    field: str
    prompt: str
    allowed_values: list[str]
    outcomes: list[dict]  # what each answer would change


class SourceRecord(BaseModel):
    title: str
    url: str | None


class Guidance(BaseModel):
    status: Literal["guidance", "escalate", "needs_info"]
    escalation: Escalation | None
    checklist: list[ChecklistItem]
    maker_link: str | None
    explanation: list[Sentence]
    warnings: list[Warning_]
    notices: list[str]
    assumptions: list[Assumption]
    questions: list[Question]
    sources: list[SourceRecord]
    disclaimer: str


class Site(BaseModel):
    name: str
    address: str
    distance_mi: float
    device_status: Literal["yes", "unknown", "no"]
    phone: str
    email: str
    url: str
    accepted: list[str]
    notes: list[str]
    policy_url: str
    policy_checked: str


class Dropoffs(BaseModel):
    zip_code: str
    radius_miles: int | float  # shown as given: 5, not 5.0
    sites: list[Site]
    confirmed_count: int
    covered: bool  # False: the drop-off data has no column for this device


class DisposalPlan(BaseModel):
    request_id: str
    photo: Photo
    detection: DetectionSummary
    device: ChosenDevice
    guidance: Guidance | None  # None: the step failed, see problems
    dropoffs: Dropoffs | None  # None: the step failed, see problems
    problems: list[Problem]

    def problems_from(self, source: Source) -> list[Problem]:
        return [p for p in self.problems if p.source == source]


@dataclass
class Detection:
    """What the classifier produced for one photo, and which item the user picked."""

    items: list[dict] = field(default_factory=list)
    annotated: np.ndarray | None = None
    chosen_id: str | None = None
    error: str | None = None  # why classification failed, if it did

    @property
    def chosen(self) -> dict | None:
        return next((item for item in self.items if item["id"] == self.chosen_id), None)


def new_request_id() -> str:
    """Letters only. The RAG rejects 14 or more digits as a possible IMEI, which some UUIDs contain."""
    return "".join(secrets.choice(string.ascii_lowercase) for _ in range(16))


def encode_jpeg(image: np.ndarray, size: tuple[int, int]) -> str:
    """An RGB array as a base64 JPEG of the given size (what the RAG request expects)."""
    out = io.BytesIO()
    Image.fromarray(image).convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
        out, format="JPEG", quality=90)
    return base64.b64encode(out.getvalue()).decode("ascii")


def build_rag_request(request_id: str, device: Device, image: np.ndarray, annotated: np.ndarray | None,
                      item: dict | None, answers: dict[str, str]) -> dict:
    """The one-object request for ewaste_rag.api.assess, from the photo and the user's answers."""
    height, width = image.shape[:2]
    # The RAG shrinks images to MODEL_IMAGE_SIDE anyway; doing it here keeps the request small
    # and well under its size limits.
    scale = min(1.0, rag_config.MODEL_IMAGE_SIDE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if annotated is None or annotated.shape[:2] != image.shape[:2]:
        annotated = image  # the two images must be the same size

    if item:
        x1, y1, x2, y2 = (v * scale for v in item["bbox_xyxy"])
        x1, x2 = max(0.0, min(x1, size[0] - 1)), min(float(size[0]), max(x2, x1 + 1))
        y1, y2 = max(0.0, min(y1, size[1] - 1)), min(float(size[1]), max(y2, y1 + 1))
        bbox = [x1, y1, x2, y2]
        category = item["attributes"]["category"]
        label = category if category != "unknown" else device.name.lower()
        confidence = float(item["detector_confidence"])
    else:
        bbox = [0, 0, size[0], size[1]]  # no detection: the device is the whole photo
        label, confidence = device.name.lower(), 1.0

    obj = {
        "object_id": "device",
        "bbox_xyxy": bbox,
        "classification": {"label": label[: rag_config.MAX_LABEL], "confidence": confidence},
        # The user confirmed the device, so the RAG skips label mapping.
        "category_choice": device.rag,
        "state": {},
        "intent": {},
    }
    # Only pass the brand when the detection is the device the user chose.
    brand = item["attributes"]["brand"] if item else "unknown"
    if brand != "unknown" and match_device(item["attributes"]["category"]) == device:
        obj["details"] = {"brand": brand[: rag_config.MAX_BRAND], "brand_origin": "classifier"}
    for answer_field, value in answers.items():
        block, key = answer_field.split(".")
        if value != "unknown":
            obj[block][key] = value

    return {
        "request_id": request_id,
        "image": {"full": encode_jpeg(image, size), "annotated": encode_jpeg(annotated, size)},
        "objects": [obj],
    }


def _guidance(request: dict, deps: Deps) -> tuple[Guidance | None, list[Problem]]:
    def failed(message: str) -> tuple[None, list[Problem]]:
        return None, [Problem(source="guidance", level="error",
                              message=f"Disposal guidance is unavailable: {message}")]

    try:
        response = assess(request, deps)
        if response["errors"] or not response["results"]:
            return failed("; ".join(e["message"] for e in response["errors"]) or "No result.")
        result = response["results"][0]
        # Scenario rows handled by a rule duplicate the escalation; keep the standalone warnings.
        warnings = [row for row in result["next_steps"]
                    if row["kind"] == "scenario" and row["handled_by"] == "warning"]
        guidance = Guidance.model_validate(
            {**result, "warnings": warnings, "disclaimer": response["disclaimer"]})
    except Exception:  # the drop-off search must still run
        logging.exception("Disposal guidance failed")
        return failed("an unexpected error occurred.")
    return guidance, [Problem(source="guidance", level="warning", message=e["message"])
                      for e in result["errors"]]


def _dropoffs(device: Device, zip_code: str, find: Callable) -> tuple[Dropoffs | None, list[Problem]]:
    def failed(message: str) -> tuple[None, list[Problem]]:
        return None, [Problem(source="dropoffs", level="error", message=message)]

    try:
        # Sites that do not take the device are listed too, marked with a badge.
        found = find(zip_code, device.locator, include_refused=True)
        if device.locator is None:
            found = [{**site, "device_status": "unknown"} for site in found]
        sites = [Site.model_validate(site) for site in found]
    except LocatorError as exc:
        return failed(str(exc))
    except Exception:  # the guidance must still be shown
        logging.exception("Drop-off search failed")
        return failed("The drop-off search failed.")
    return Dropoffs(zip_code=zip_code, radius_miles=RADIUS_MILES, sites=sites,
                    confirmed_count=sum(s.device_status == "yes" for s in sites),
                    covered=device.locator is not None), []


def make_plan(device: str, zip_code: str, image: np.ndarray, detection: Detection,
              answers: dict[str, str], deps: Deps, *, setup_problem: str | None = None,
              find: Callable = find_recyclers) -> DisposalPlan:
    """Guidance and drop-off sites for one device. A failure in one does not stop the other.

    ``device`` is a name from the device table. ``setup_problem`` is anything that went wrong while
    ``deps`` was being prepared.
    """
    row = BY_NAME[device]
    request_id = new_request_id()
    item = detection.chosen
    is_detected = bool(item) and match_device(item["attributes"]["category"]) == row
    brand = item["attributes"]["brand"] if is_detected else "unknown"

    problems = []
    if detection.error:
        problems.append(Problem(source="classifier", level="error", message=detection.error))
    if setup_problem:
        problems.append(Problem(source="guidance", level="notice", message=setup_problem))

    request = build_rag_request(request_id, row, image, detection.annotated, item, answers)
    guidance, guidance_problems = _guidance(request, deps)
    dropoffs, dropoff_problems = _dropoffs(row, zip_code, find)

    return DisposalPlan(
        request_id=request_id,
        photo=Photo(width=image.shape[1], height=image.shape[0],
                    annotated_jpeg=base64.b64decode(request["image"]["annotated"])),
        detection=DetectionSummary(items=detection.items, chosen_id=item["id"] if item else None,
                                   warnings=item["warnings"] if item else []),
        device=ChosenDevice(name=row.name, rag_category=row.rag, locator_column=row.locator,
                            brand=None if brand == "unknown" else brand,
                            confidence=item["detector_confidence"] if is_detected else None,
                            how_chosen="classifier" if is_detected else "user"),
        guidance=guidance,
        dropoffs=dropoffs,
        problems=problems + guidance_problems + dropoff_problems,
    )
