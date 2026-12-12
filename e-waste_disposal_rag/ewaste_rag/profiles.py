"""Review gate and the reviewed-content view. Checklist selection is added in task 5.

A record is visible only if author and reviewer are filled and differ, the SHA-256 of its canonical
JSON (without `review`) matches, today is within REVIEW_DAYS of reviewed_on, and it has the URL or
text it needs. Referral links and rule text do not pass through this gate.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime

from . import config
from .mapping import clean_label


# Plan synonyms missing from categories.yaml. They count only while that category's record is visible, so
# the reviewed data is not edited; move them into the record at its next review.
_EXTRA_SYNONYMS = {"computer": ("chromebook",)}


def canonical_json(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "review"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def record_hash(record: dict) -> str:
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


def _to_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def review_status(record: dict, today: date) -> str:
    """ok, or the first reason the record is hidden."""
    review, author = record.get("review"), record.get("author")
    if not isinstance(review, dict):
        return "not reviewed"
    if not author or not str(author).strip():
        return "no author"
    reviewer = review.get("reviewer")
    if not reviewer or not str(reviewer).strip():
        return "no reviewer"
    if str(reviewer).strip().lower() == str(author).strip().lower():
        return "author and reviewer are the same"
    if review.get("hash") != record_hash(record):
        return "edited after review"
    reviewed_on = _to_date(review.get("reviewed_on"))
    if reviewed_on is None:
        return "no review date"
    age = (today - reviewed_on).days
    if age < 0:
        return "review date is in the future"
    if age > config.REVIEW_DAYS:
        return "review expired"
    return "ok"


def is_reviewed(record: dict, today: date) -> bool:
    return review_status(record, today) == "ok"


def usable_items(profile: dict) -> list[dict]:
    """Items with the text they need; a source item also needs at least one source_id."""
    items = []
    for item in profile.get("items") or []:
        if not isinstance(item, dict) or not item.get("id") or not item.get("type") or not item.get("text"):
            continue
        if item.get("basis", "source") == "source" and not item.get("source_ids"):
            continue
        items.append(item)
    return items


def has_needed_content(kind: str, record: dict) -> bool:
    if kind == "profile":
        return bool(usable_items(record))
    if kind == "link":
        return bool(record.get("url")) and bool(record.get("brands"))
    if kind == "passage":
        return bool(record.get("text")) and bool(record.get("source_id"))
    if kind == "scenario":
        return bool(record.get("condition")) and bool(record.get("go_to_text"))
    if kind == "category":
        return bool(record.get("synonyms"))
    return True


def is_visible(kind: str, record: dict, today: date) -> bool:
    return is_reviewed(record, today) and has_needed_content(kind, record)


@dataclass
class Content:
    """All stored records plus today's date; the gate is applied on every read."""
    today: date
    sources: dict[str, dict] = field(default_factory=dict)
    categories: dict[str, dict] = field(default_factory=dict)
    profiles: dict[str, dict] = field(default_factory=dict)  # category id, "_common" or "_general"
    maker_links: list[dict] = field(default_factory=list)
    scenarios: list[dict] = field(default_factory=list)  # file order
    passages: dict[str, dict] = field(default_factory=dict)
    sources_hash: str = ""

    def descriptions(self) -> dict[str, str]:
        return {cid: self.categories.get(cid, {}).get("description") or config.DEFAULT_DESCRIPTIONS[cid]
                for cid in config.CATEGORY_IDS}

    def synonym_map(self) -> dict[str, str]:
        """Cleaned reviewed synonym to category ID."""
        found: dict[str, str] = {}
        for cid, record in self.categories.items():
            if is_visible("category", record, self.today):
                for term in [*(record.get("synonyms") or []), *_EXTRA_SYNONYMS.get(cid, ())]:
                    found[clean_label(str(term))] = cid
        return found

    def profile(self, key: str) -> dict | None:
        """The profile with only its usable items, or None if it is hidden."""
        record = self.profiles.get(key)
        if record is None or not is_visible("profile", record, self.today):
            return None
        return {**record, "items": usable_items(record)}

    def maker_link(self, brand_clean: str | None, category: str) -> dict | None:
        if not brand_clean:
            return None
        for record in self.maker_links:
            if (record.get("category") == category and is_visible("link", record, self.today)
                    and brand_clean in {clean_label(str(b)) for b in record.get("brands") or []}):
                return record
        return None

    def scenarios_for(self, category: str) -> list[dict]:
        """Reviewed scenarios for the category in file order. Not for not_electronic."""
        if category == "not_electronic":
            return []
        shown = []
        for record in self.scenarios:
            if not is_visible("scenario", record, self.today):
                continue
            scope = record.get("scope")
            if scope == "any" or (scope == "battery" and category != "bare_storage") \
                    or (scope == "category" and category in (record.get("categories") or [])):
                shown.append(record)
        return shown

    def visible_passage(self, passage_id: str) -> dict | None:
        record = self.passages.get(passage_id)
        return record if record and is_visible("passage", record, self.today) else None

    def visible_hashes(self) -> list[str]:
        records = [("profile", r) for r in self.profiles.values()] + [("link", r) for r in self.maker_links] \
            + [("scenario", r) for r in self.scenarios] + [("category", r) for r in self.categories.values()] \
            + [("passage", r) for r in self.passages.values()]
        return sorted(r["review"]["hash"] for kind, r in records if is_visible(kind, r, self.today))

    def versions(self) -> dict:
        digest = hashlib.sha256("\n".join(self.visible_hashes()).encode()).hexdigest()
        return {"checklists": digest, "sources": self.sources_hash}


# ---------------------------------------------------------------- fixed texts (from the plan's tables)

NOTICE_CLOUD = "Erasing a device does not delete cloud copies."
NOTICE_MAKER = "Back up and sign out of accounts before following the maker's reset page."
NOTICE_PROVIDER = ("Check certification and services before choosing a provider. Do not share account passwords. "
                   "A factory reset may not stop a determined expert.")
NOTICE_NO_CHECKLIST = ("No reviewed checklist is available yet. Use a certified recycler, or a sanitization "
                       "service if it may hold data.")
NOTICE_COOLING = "Use a recycler that recovers refrigerant. Do not remove parts yourself."
NOTICE_APPLIANCE = "Contact the maker's support or a local appliance recycler."
NOTICE_NOT_ELECTRONIC = "This does not appear to be an electronic item, so there is no data checklist."
NOTICE_MODEL_UNAVAILABLE = "The local model was unavailable; label matching may be limited."
NOTICE_GENERATED = "Generated text. Check it against the sources."
DISCLAIMER = "This advice reduces risk but cannot guarantee all personal information is removed."

# (field, assumed value, prompt used for both correct_it and the question, allowed answers)
ASSUMPTIONS = (
    ("state.battery", "ok", "Check the battery. Is it swollen, damaged, punctured, leaking or hot?",
     ["ok", "swollen_or_damaged"]),
    ("state.ownership", "personal", "Is this a work or school device?", ["personal", "work_school"]),
    ("state.powers_on", "yes", "Does the device power on?", ["yes", "no"]),
    ("state.can_unlock", "yes", "Can you unlock it?", ["yes", "no"]),
    ("state.disk_encryption", "unknown", "Is disk encryption on? A reset may leave data on an unencrypted drive.",
     ["on", "off"]),
    ("state.stuck_part", "no", "Is a card or drive stuck?", ["yes", "no"]),
    ("intent.disposal_route", "recycle", "Will you recycle, sell, donate or trade it in?",
     ["recycle", "sell", "donate", "trade_in"]),
    ("intent.backup_status", "not_done", "Have you backed up what you want to keep?",
     ["done", "not_done", "not_needed"]),
    ("intent.data_sensitivity", "personal",
     "Does it hold highly sensitive business, health or financial records?", ["personal", "high"]),
    ("intent.erase_result", "not_tried", "Have you tried erasing it, and did that fail?",
     ["not_tried", "done", "failed"]),
)
CONFIRM_PROMPT = "Confirm the detected category, or choose the right one."

# ---------------------------------------------------------------- checklist selection

# "prepare" is physical work (unplug, remove wires, ink or doors), so it follows the reset.
TYPE_ORDER = ("handling", "backup", "account", "remove_media", "erase", "prepare", "final_check", "recycle")
_PREPARE_BEFORE_ERASE = frozenset({"computer-encryption"})  # checks that only make sense before a reset
_NO_CARD_SLOT = frozenset({"smartwatch", "tv_streaming", "router", "home_printer", "bare_storage"})
_RESELL = ("sell", "donate", "trade_in")


def _common_items(common: dict, category: str, profile: dict) -> list[dict]:
    """Common items that apply to this category and do not repeat one of its own."""
    skip = set()
    if category in _NO_CARD_SLOT or any(i["type"] == "remove_media" for i in profile["items"]):
        skip.add("common-remove-cards")
    if category == "bare_storage":  # no accounts or battery of its own
        skip |= {"common-sign-out", "common-battery"}
    return [i for i in common["items"] if i["id"] not in skip]


def _position(item: dict) -> float:
    if item["id"] in _PREPARE_BEFORE_ERASE:
        return TYPE_ORDER.index("erase") - 0.5
    return TYPE_ORDER.index(item["type"]) if item["type"] in TYPE_ORDER else len(TYPE_ORDER)


def select_checklist(content: Content, category: str, intent: dict, escalated: bool,
                     maker_shown: bool = False) -> tuple[str, list[dict]]:
    """(checklist_source, items) for a category that may show a data checklist.

    Appliance categories use only their own reviewed profile. Others use common plus category items when
    both are reviewed, else the general checklist, else nothing.
    """
    if category in config.APPLIANCE_CATEGORIES:
        profile = content.profile(category)
        source, items = ("category", profile["items"]) if profile else ("none", [])
    else:
        common, profile = content.profile("_common"), content.profile(category)
        general = content.profile("_general")
        if common and profile:
            source, items = "category", _common_items(common, category, profile) + profile["items"]
        elif general:
            source, items = "general", general["items"]
        else:
            source, items = "none", []
    if escalated:
        # Backup and account removal must come with any pointer to the maker's reset page.
        items = [i for i in items if i.get("show_when_escalated") is True
                 or (maker_shown and i["type"] in ("backup", "account"))]
    if intent.get("backup_status") in ("done", "not_needed"):
        items = [i for i in items if i["type"] != "backup"]
    if intent.get("erase_result") != "done":
        items = [i for i in items if i["type"] != "final_check"]
    items = sorted(items, key=_position)  # stable: file order within a type
    resell = intent.get("disposal_route") in _RESELL
    return source, [{**i, "emphasize": resell and i["type"] == "account"} for i in items]
