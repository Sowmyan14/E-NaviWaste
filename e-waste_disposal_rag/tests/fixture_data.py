"""Clearly fake content for tests. Reviews are computed here with the gate's own hash function;
the `approve` command is never run on data/."""
from __future__ import annotations

import copy
from datetime import date, timedelta
from pathlib import Path

import yaml

from ewaste_rag import store
from ewaste_rag.profiles import record_hash

TODAY = date(2026, 11, 28)
AUTHOR, REVIEWER = "fixture-author", "fixture-reviewer"
FAKE = "https://example.invalid/"

SOURCES = [
    {"source_id": "ncsc_second_hand", "title": "FAKE NCSC", "url": FAKE + "ncsc", "use": ["index"], "license": "FAKE-OGL", "last_checked": "2026-11-01"},
    {"source_id": "ftc_phone", "title": "FAKE FTC", "url": FAKE + "ftc", "use": ["index"], "license": "FAKE-PD", "last_checked": None},
    {"source_id": "epa_battery", "title": "FAKE EPA battery", "url": FAKE + "epa-battery", "use": ["index", "referral"], "license": "FAKE-PD", "last_checked": None},
    {"source_id": "epa_recyclers", "title": "FAKE EPA recyclers", "url": FAKE + "epa-recyclers", "use": ["index", "referral"], "license": "FAKE-PD", "last_checked": None},
    {"source_id": "epa_rad", "title": "FAKE EPA appliance", "url": FAKE + "epa-rad", "use": ["index", "referral"], "license": "FAKE-PD", "last_checked": None},
    {"source_id": "vendor_apple", "title": "FAKE vendor", "url": None, "use": ["link_only"], "license": "FAKE", "last_checked": None},
]

SYNONYMS = {
    "phone_tablet": ["smartphone", "phone", "mobile phone", "tablet"],
    "computer": ["laptop", "computer"],
    "smartwatch": ["smartwatch"], "game_console": ["game console"], "tv_streaming": ["television", "tv"],
    "router": ["router"], "home_printer": ["printer"], "ereader": ["kindle"],
    "bare_storage": ["usb stick", "hard drive"], "copier": ["photocopier", "copier"], "vehicle": ["car"],
    "appliance": ["washer", "washing machine"], "cooling_appliance": ["refrigerator", "fridge"],
    "other": [], "not_electronic": [],
}


def _item(item_id, type_, text, sources=("ncsc_second_hand",), basis="source", escalated=False):
    return {"id": item_id, "type": type_, "text": text, "basis": basis,
            "source_ids": list(sources) if basis == "source" else [], "show_when_escalated": escalated}


def records() -> dict[str, list[dict]]:
    """Unreviewed fixture records by kind."""
    cats = [{"id": f"category.{cid}", "category": cid, "description": f"fake {cid}", "synonyms": list(syn), "author": AUTHOR, "review": None}
            for cid, syn in SYNONYMS.items()]
    profiles = [
        {"id": "profile.common", "category": "_common", "author": AUTHOR, "review": None, "items": [
            _item("common-backup", "backup", "FAKE back up what you want to keep"),
            _item("common-signout", "account", "FAKE sign out of accounts"),
            _item("common-battery", "handling", "FAKE check the battery", ("epa_battery",), escalated=True)]},
        {"id": "profile.general", "category": "_general", "author": AUTHOR, "review": None, "items": [
            _item("general-backup", "backup", "FAKE general backup"),
            _item("general-erase", "erase", "FAKE general erase"),
            _item("general-no-trash", "handling", "FAKE no household trash", ("epa_battery",), escalated=True),
            _item("general-design", "recycle", "FAKE sanitization service", basis="design")]},
        {"id": "profile.phone_tablet", "category": "phone_tablet", "author": AUTHOR, "review": None, "items": [
            _item("phone-erase", "erase", "FAKE use the maker erase page", ("ftc_phone",)),
            _item("phone-lock", "account", "FAKE turn off the find lock", ("ftc_phone",)),
            _item("phone-final", "final_check", "FAKE final check", ("ftc_phone",)),
            _item("phone-sim", "remove_media", "FAKE remove the SIM", ("ftc_phone",)),
            _item("phone-nosource", "prepare", "FAKE item with no source", ()),
        ]},
        {"id": "profile.router", "category": "router", "author": AUTHOR, "review": None, "items": [
            _item("router-reset", "erase", "FAKE router reset", ("ncsc_second_hand",))]},
        {"id": "profile.cooling_appliance", "category": "cooling_appliance", "author": AUTHOR, "review": None, "items": [
            _item("cool-recycler", "recycle", "FAKE refrigerant recycler", ("epa_rad",))]},
    ]
    links = [
        {"id": "link.apple.phone_tablet", "brands": ["apple"], "category": "phone_tablet", "url": FAKE + "apple-phone", "author": AUTHOR, "review": None},
        {"id": "link.apple.router", "brands": ["apple"], "category": "router", "url": None, "author": AUTHOR, "review": None},
    ]
    scenarios = [
        {"id": "scenario.01", "scope": "battery", "categories": [], "condition": "FAKE battery scenario", "go_to_text": "FAKE stop", "handled_by": "rule_1", "author": AUTHOR, "review": None},
        {"id": "scenario.02", "scope": "any", "categories": [], "condition": "FAKE any scenario", "go_to_text": "FAKE admin", "handled_by": "rule_2", "author": AUTHOR, "review": None},
        {"id": "scenario.03", "scope": "category", "categories": ["phone_tablet"], "condition": "FAKE phone scenario", "go_to_text": "FAKE shop", "handled_by": "rule_10", "author": AUTHOR, "review": None},
        {"id": "scenario.04", "scope": "category", "categories": ["router"], "condition": "FAKE router scenario", "go_to_text": "FAKE support", "handled_by": "warning", "author": AUTHOR, "review": None},
    ]
    passages = [
        {"id": "passage.battery", "source_id": "epa_battery", "categories": ["general", "phone_tablet"], "author": AUTHOR, "review": None,
         "text": "FAKE passage about a swollen lithium battery: stop charging it and contact the household hazardous waste program."},
        {"id": "passage.backup", "source_id": "ncsc_second_hand", "categories": ["general"], "author": AUTHOR, "review": None,
         "text": "FAKE passage about backing up photos and contacts before you erase a device."},
        {"id": "passage.fridge", "source_id": "epa_rad", "categories": ["cooling_appliance"], "author": AUTHOR, "review": None,
         "text": "FAKE passage about refrigerant recovery for a refrigerator."},
    ]
    return {"categories": cats, "profiles": profiles, "links": links, "scenarios": scenarios, "passages": passages}


def review(record: dict, today: date = TODAY, age_days: int = 0, reviewer: str = REVIEWER) -> dict:
    record["review"] = {"reviewer": reviewer, "reviewed_on": (today - timedelta(days=age_days)).isoformat(),
                        "hash": record_hash(record)}
    return record


def review_all(recs: dict, today: date = TODAY, skip: tuple = ()) -> dict:
    for items in recs.values():
        for record in items:
            if record["id"] not in skip:
                review(record, today)
    return recs


def write_data(data_dir: Path, recs: dict) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "profiles").mkdir(exist_ok=True)
    (data_dir / "passages").mkdir(exist_ok=True)
    dump = lambda obj: yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)  # noqa: E731
    (data_dir / "sources.yaml").write_text(dump(copy.deepcopy(SOURCES)))
    (data_dir / "categories.yaml").write_text(dump(recs["categories"]))
    (data_dir / "maker_links.yaml").write_text(dump(recs["links"]))
    (data_dir / "scenarios.yaml").write_text(dump(recs["scenarios"]))
    for rec in recs["profiles"]:
        (data_dir / "profiles" / f"{rec['category']}.yaml").write_text(dump(rec))
    for rec in recs["passages"]:
        (data_dir / "passages" / f"{rec['id']}.yaml").write_text(dump(rec))
    return data_dir


def build_db(tmp: Path, recs: dict | None = None, today: date = TODAY, embedder=None) -> tuple[Path, Path]:
    """Write fixture data and build a database; returns (data_dir, db_path)."""
    recs = recs if recs is not None else review_all(records())
    data_dir = write_data(tmp / "data", recs)
    db_path = tmp / "ewaste.db"
    store.build(data_dir, db_path, today, embedder=embedder)
    return data_dir, db_path
