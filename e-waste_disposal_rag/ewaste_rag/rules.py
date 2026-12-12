"""Escalation rules and their next_steps rows. Code decides escalation; no model is involved.

An answer that is missing or unknown counts as not sent. Assumed values are never used here.
"""
from __future__ import annotations

from . import config

BATTERY, ADMIN, SHOP, SANITIZE = "battery_handling", "administrator", "device_shop", "sanitization_service"
DESTINATIONS = (BATTERY, ADMIN, SHOP, SANITIZE)

# (order, condition, go_to, what_to_do) - text comes from the plan's "When to get help" table.
RULES = (
    (1, "Battery swollen, damaged, punctured, leaking, hot or smoking", BATTERY,
     "If it is smoking or hot, or fire is imminent, move away from it and call 911. Otherwise stop using and "
     "charging it, and contact the maker, retailer or local household hazardous waste program before moving it"),
    (2, "Work or school device", ADMIN, "Contact the IT team before changing anything"),
    (3, "High-sensitivity data", SANITIZE, "Ask for a certificate of sanitization"),
    (4, "Bare drive, USB stick or memory card being disposed of", SANITIZE, "Hand it over intact"),
    (5, "Office copier or multifunction printer", SANITIZE, "Ask how stored data will be cleared"),
    (6, "Locked, dead or failed erase, and you will sell, donate or trade it in, or you report that it is not backed up",
     SHOP, "Bring proof of purchase and say you need the data protected"),
    (7, "Locked, dead or failed erase, otherwise", SANITIZE, "Say it could not be erased"),
    (8, "Computer with encryption off", SANITIZE, "Say the drive was not encrypted"),
    (9, "Card or drive cannot be removed", SHOP, "Ask for removal or advice"),
)
_LOCK_RULES = (6, 7)  # left out for appliances
# The one answer each of the other rules waits for. Rules 4 and 5 depend on the category only.
_RULE_FIELD = {1: "state.battery", 2: "state.ownership", 3: "intent.data_sensitivity",
               8: "state.disk_encryption", 9: "state.stuck_part"}


def _row(rule: tuple, applies: str) -> dict:
    order, condition, go_to, what_to_do = rule
    return {"kind": "rule", "order": order, "condition": condition, "applies": applies,
            "go_to": go_to, "what_to_do": what_to_do}


def not_checked_rules() -> list[dict]:
    """All nine rules, none checked (invalid object, or invalid whole request)."""
    return [_row(rule, "not_checked") for rule in RULES]


def _locked(state: dict, intent: dict) -> str:
    if state.get("powers_on") == "no" or state.get("can_unlock") == "no" or intent.get("erase_result") == "failed":
        return "yes"
    if state.get("powers_on") == "yes" and state.get("can_unlock") == "yes":
        return "no"
    return "open"


def _at_risk(intent: dict) -> str:
    if intent.get("disposal_route") in ("sell", "donate", "trade_in") or intent.get("backup_status") == "not_done":
        return "yes"
    if intent.get("disposal_route") == "recycle" and intent.get("backup_status") in ("done", "not_needed"):
        return "no"
    return "open"


def _answer_rule(value: str | None, yes: str, no: str) -> str:
    if value == yes:
        return "yes"
    return "no" if value == no else "not_checked"


def missing_answers(order: int, state: dict, intent: dict) -> list[str]:
    """The answers not yet sent that could still decide a rule whose applies is not_checked."""
    if order not in _LOCK_RULES:
        return [_RULE_FIELD[order]]
    fields: list[str] = []
    if _locked(state, intent) == "open":
        fields += ["state.powers_on", "state.can_unlock", "intent.erase_result"]
    if order == 6 and _at_risk(intent) == "open":
        fields += ["intent.disposal_route", "intent.backup_status"]
    sent = {*(f"state.{key}" for key in state), *(f"intent.{key}" for key in intent)}
    return [field for field in fields if field not in sent]


def evaluate_rules(category: str, state: dict, intent: dict) -> list[dict]:
    """The ordered rule rows with applies set to yes, no or not_checked."""
    locked, at_risk = _locked(state, intent), _at_risk(intent)
    if locked == "yes" and at_risk == "yes":
        r6 = "yes"
    elif locked == "no" or at_risk == "no":
        r6 = "no"
    else:
        r6 = "not_checked"
    if locked == "yes" and r6 != "yes":
        r7 = "yes"
    elif locked == "no" or r6 == "yes":
        r7 = "no"
    else:
        r7 = "not_checked"
    if category == "computer":
        r8 = _answer_rule(state.get("disk_encryption"), "off", "on")
    else:
        r8 = "no"
    applies = {
        1: _answer_rule(state.get("battery"), "swollen_or_damaged", "ok"),
        2: _answer_rule(state.get("ownership"), "work_school", "personal"),
        3: _answer_rule(intent.get("data_sensitivity"), "high", "personal"),
        4: "yes" if category == "bare_storage" else "no",
        5: "yes" if category == "copier" else "no",
        6: r6, 7: r7, 8: r8,
        9: _answer_rule(state.get("stuck_part"), "yes", "no"),
    }
    skip = _LOCK_RULES if category in config.APPLIANCE_CATEGORIES else ()
    return [_row(rule, applies[rule[0]]) for rule in RULES if rule[0] not in skip]


def decide_escalation(rows: list[dict]) -> dict | None:
    """The first yes sets the destination; every yes is listed as a reason."""
    matched = [row for row in rows if row["kind"] == "rule" and row["applies"] == "yes"]
    if not matched:
        return None
    return {
        "destination": matched[0]["go_to"],
        "reasons": [{"order": r["order"], "condition": r["condition"], "go_to": r["go_to"],
                     "what_to_do": r["what_to_do"]} for r in matched],
        "what_to_do": matched[0]["what_to_do"],
    }
