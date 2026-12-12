import string
from datetime import date

import numpy as np
import pytest
from conftest import ROOT

from ewaste_locator.find_recyclers import RADIUS_MILES, LocatorError
from ewaste_rag import config, store
from ewaste_rag.api import Deps
from ewaste_rag.ollama_client import NullClient
from ewaste_rag.screening import contains_private_data
from navewaste.devices import BY_NAME
from navewaste.plan import Detection, build_rag_request, make_plan, new_request_id

IMAGE = np.zeros((600, 800, 3), dtype=np.uint8)
TODAY = date(2026, 12, 11)  # fixed, so the reviews in data/ do not expire under the tests
SITE = {"name": "Shop", "address": "1 Main St", "distance_mi": 0.4, "device_status": "yes", "phone": "",
        "email": "", "url": "", "accepted": ["Laptop"], "notes": [], "policy_url": "", "policy_checked": ""}


def item(category="laptop", brand="Apple"):
    return {"id": "obj_1", "bbox_xyxy": [10, 10, 700, 500], "detector_confidence": 0.8, "warnings": ["SMALL_CROP"],
            "attributes": {"category": category, "brand": brand, "model": "unknown", "color": "silver"}}


def find(zip_code, column, include_refused):
    site = dict(SITE)
    if column is None:
        del site["device_status"]  # the locator leaves it out without a device
    return [site]


def broken_find(*args, **kwargs):
    raise LocatorError("acceptance.csv is missing")


@pytest.fixture(scope="module")
def deps(tmp_path_factory):
    db = tmp_path_factory.mktemp("rag") / "ewaste.db"
    store.build(ROOT / "e-waste_disposal_rag" / config.DEFAULT_DATA_DIR, db, TODAY)
    return Deps(model=NullClient(), db_path=db, today=TODAY)


def plan_for(deps, device="Laptop", detection=None, answers=None, **kwargs):
    detection = detection or Detection([item()], chosen_id="obj_1")
    kwargs.setdefault("find", find)
    return make_plan(device, "11220", IMAGE, detection, answers or {}, deps, **kwargs)


def test_a_complete_plan(deps):
    plan = plan_for(deps)
    assert plan.problems == []
    assert plan.device.model_dump() == {"name": "Laptop", "rag_category": "computer", "locator_column": "Laptop",
                                        "brand": "Apple", "confidence": 0.8, "how_chosen": "classifier"}
    assert plan.guidance.status == "guidance" and plan.guidance.checklist and plan.guidance.questions
    assert plan.guidance.maker_link  # the brand reached the guidance
    assert (plan.dropoffs.confirmed_count, plan.dropoffs.covered, plan.dropoffs.radius_miles) == (1, True, RADIUS_MILES)
    assert plan.detection.warnings == ["SMALL_CROP"] and plan.photo.annotated_jpeg.startswith(b"\xff\xd8")


def test_a_device_the_user_picked_keeps_no_brand_or_confidence(deps):
    plan = plan_for(deps, device="Printer")
    assert (plan.device.how_chosen, plan.device.brand, plan.device.confidence) == ("user", None, None)
    assert not plan.dropoffs.covered and plan.dropoffs.sites[0].device_status == "unknown"


def test_no_detection_still_gives_a_plan(deps):
    plan = plan_for(deps, detection=Detection(error="The classifier could not start: off"))
    assert plan.guidance and plan.detection.chosen_id is None
    assert [(p.source, p.level) for p in plan.problems] == [("classifier", "error")]


def test_answers_reach_the_guidance(deps):
    plan = plan_for(deps, answers={"state.battery": "swollen_or_damaged"})
    assert plan.guidance.status == "escalate" and plan.guidance.escalation.reasons


def test_a_failed_search_keeps_the_guidance(deps):
    plan = plan_for(deps, find=broken_find)
    assert plan.dropoffs is None and plan.guidance
    assert [(p.source, p.message) for p in plan.problems] == [("dropoffs", "acceptance.csv is missing")]


def test_failed_guidance_keeps_the_sites(deps, monkeypatch):
    def fail(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr("navewaste.plan.assess", fail)
    plan = plan_for(deps, setup_problem="No database.")
    assert plan.guidance is None and plan.dropoffs.sites
    assert [(p.source, p.level) for p in plan.problems] == [("guidance", "notice"), ("guidance", "error")]


def test_request_ids_are_letters_only_and_pass_the_privacy_screen():
    ids = [new_request_id() for _ in range(2000)]
    assert len(set(ids)) == len(ids)
    assert all(set(i) <= set(string.ascii_lowercase) and not contains_private_data(i) for i in ids)


def test_the_request_shrinks_the_box_with_the_image():
    big = np.zeros((2000, 2560, 3), dtype=np.uint8)
    request = build_rag_request("abc", BY_NAME["Laptop"], big, None, item(), {})
    assert request["objects"][0]["bbox_xyxy"] == [5.0, 5.0, 350.0, 250.0]
    assert request["objects"][0]["details"] == {"brand": "Apple", "brand_origin": "classifier"}
