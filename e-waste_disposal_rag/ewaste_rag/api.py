"""assess(request, deps) -> response: the order of steps and the assembly of each result."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import config, generate, profiles, retrieve, rules, store
from .mapping import clean_label, map_label
from .profiles import Content
from .schemas import ObjectInput, ParsedRequest, error, parse_request

logger = logging.getLogger("ewaste_rag")


@dataclass
class Deps:
    """Everything tests may replace: the model client, the database path and today's date."""
    model: object  # ModelClient: chat(system, user, images, schema) -> str
    db_path: str | Path | None
    today: date
    embedder: object | None = None  # Embedder: model, embed(texts); None means keyword-only retrieval
    explanation_enabled: bool = config.EXPLANATION_ENABLED


def assess(request: object, deps: Deps, invalid_json: bool = False) -> dict:
    content = store.load_content(deps.db_path, deps.today)
    versions = {**content.versions(), "model": config.VLM_MODEL,
                "embed_model": deps.embedder.model if deps.embedder is not None else None}
    if invalid_json:
        return _whole_failure(None, [error("invalid_json")], versions)
    parsed = parse_request(request)
    if parsed.errors:
        return _whole_failure(parsed.request_id, parsed.errors, versions)
    results = [_assess_object(obj, parsed, content, deps, versions) for obj in parsed.objects]
    for result in results:
        logger.info("request %s object %s status %s", parsed.request_id, result["object_id"], result["status"])
    return {"request_id": parsed.request_id, "results": results, "errors": [], "next_steps": [],
            "disclaimer": profiles.DISCLAIMER, "versions": versions}


def _whole_failure(request_id: str | None, errors: list[dict], versions: dict) -> dict:
    return {"request_id": request_id, "results": [], "errors": errors, "next_steps": rules.not_checked_rules(),
            "disclaimer": profiles.DISCLAIMER, "versions": versions}


def _invalid_result(obj: ObjectInput) -> dict:
    return {"object_id": obj.display_id, "status": "needs_info", "errors": obj.errors, "device": None,
            "assumptions": [], "questions": [], "checklist_source": "none", "checklist": [], "maker_link": None,
            "next_steps": rules.not_checked_rules(), "escalation": None, "explanation": [], "notices": [],
            "sources": []}


def _assess_object(obj: ObjectInput, parsed: ParsedRequest, content: Content, deps: Deps, versions: dict) -> dict:
    if not obj.valid:
        result = _invalid_result(obj)
        store.record_audit(deps.db_path, parsed.request_id, obj.display_id, "needs_info", None, [], versions)
        return result

    images = [parsed.full.model_bytes, parsed.annotated.model_bytes]
    mapping = map_label(obj.object_id, obj.label, obj.category_choice, content.synonym_map(),
                        content.descriptions(), deps.model, images)
    if mapping.method in ("vlm", "unmapped"):
        store.record_unmatched(deps.db_path, clean_label(obj.label))
    category = mapping.category

    rows = rules.evaluate_rules(category, obj.state, obj.intent)
    escalation = rules.decide_escalation(rows)
    if mapping.method == "user_choice" or obj.category_confirmed:
        confirmation = "confirmed"
    elif obj.confidence < config.CONFIRM_BELOW or category == "not_electronic":
        confirmation = "needed"
    else:
        confirmation = "not_needed"
    status = "escalate" if escalation else "needs_info" if confirmation == "needed" else "guidance"

    brand = clean_label(obj.brand) if obj.brand else ""
    brand = None if brand in ("", "unknown") else brand
    shown = status in ("guidance", "escalate")
    destination = escalation["destination"] if escalation else None

    # checklist
    if status == "needs_info" or category == "not_electronic":
        checklist_source, items = "none", []
    else:
        checklist_source, items = profiles.select_checklist(content, category, obj.intent, status == "escalate")

    # maker link: not for battery handling, administrator, needs_info or unmapped objects
    maker = None
    if shown and mapping.method != "unmapped" and destination not in (rules.BATTERY, rules.ADMIN):
        record = content.maker_link(brand, category)
        maker = record["url"] if record else None

    explanation, passage_ids, passage_sources = _explain(obj, content, deps, status, category, brand, items, images)

    result = {
        "object_id": obj.object_id,
        "status": status,
        "errors": [],
        "device": {
            "label": {"value": obj.label, "origin": "classifier"},
            "category": {"value": category, "mapping_method": mapping.method, "confirmation": confirmation},
            "brand": {"value": brand, "origin": "user" if brand else "none"},
        },
        "assumptions": _assumptions(obj, category),
        "questions": _questions(obj, category, confirmation) if status in ("needs_info", "guidance") else [],
        "checklist_source": checklist_source,
        "checklist": [_checklist_item(i, content) for i in items],
        "maker_link": maker,
        "next_steps": rows + _scenario_rows(content, category),
        "escalation": _escalation(escalation, content, maker) if escalation else None,
        "explanation": explanation,
        "notices": _notices(status, category, confirmation, checklist_source, maker, mapping.model_unavailable,
                            bool(explanation)),
        "sources": [],
    }
    result["sources"] = _sources(content, items, passage_sources, result)
    store.record_audit(deps.db_path, parsed.request_id, obj.object_id, status, destination, passage_ids, versions)
    return result


def _explain(obj, content, deps, status, category, brand, items, images):
    """(explanation, cited passage IDs, source IDs of those passages).

    Only for guidance with a non-empty checklist and at least one retrieved passage. Escalations never
    call the explanation model.
    """
    if status != "guidance" or not items or not deps.explanation_enabled:
        return [], [], []
    route = obj.intent.get("disposal_route", "recycle")
    text = retrieve.query_text(obj.question, content.descriptions()[category], route)
    passages = retrieve.retrieve(deps.db_path, content, category, text, deps.embedder)
    if not passages:
        return [], [], []
    # The checklist is not sent: given it, the model restated checklist items under unrelated passage IDs.
    sentences = generate.explain(deps.model, images, obj.object_id, category, brand, route, passages)
    if not sentences:
        return [], [], []
    cited = {pid for s in sentences for pid in s["passage_ids"]}
    used = [p for p in passages if p["id"] in cited]
    return sentences, [p["id"] for p in used], [p["source_id"] for p in used]


def _assumptions(obj: ObjectInput, category: str) -> list[dict]:
    out = []
    for field, value, prompt, _allowed in profiles.ASSUMPTIONS:
        block, key = field.split(".")
        if key == "disk_encryption" and category != "computer":
            continue
        if key not in (obj.state if block == "state" else obj.intent):
            out.append({"field": field, "value": value, "correct_it": prompt})
    return out


def _questions(obj: ObjectInput, category: str, confirmation: str) -> list[dict]:
    questions = []
    if confirmation == "needed":
        questions.append({"field": "category_choice", "prompt": profiles.CONFIRM_PROMPT,
                          "allowed_values": list(config.CATEGORY_IDS), "suggested": category})
    for field, _value, prompt, allowed in profiles.ASSUMPTIONS:
        block, key = field.split(".")
        if key == "disk_encryption" and category != "computer":
            continue
        if key not in (obj.state if block == "state" else obj.intent):
            questions.append({"field": field, "prompt": prompt, "allowed_values": allowed, "suggested": None})
    return questions


def _source_urls(content: Content, source_ids: list[str]) -> list[str]:
    return [content.sources[s]["url"] for s in source_ids if s in content.sources and content.sources[s]["url"]]


def _checklist_item(item: dict, content: Content) -> dict:
    return {"id": item["id"], "text": item["text"], "source_urls": _source_urls(content, item.get("source_ids") or []),
            "basis": item.get("basis", "source"), "emphasize": item["emphasize"]}


def _scenario_rows(content: Content, category: str) -> list[dict]:
    return [{"kind": "scenario", "condition": s["condition"], "go_to_text": s["go_to_text"],
             "handled_by": s.get("handled_by", "warning")} for s in content.scenarios_for(category)]


def _referral(content: Content, source_id: str) -> dict | None:
    source = content.sources.get(source_id)
    return {"title": source["title"], "url": source["url"]} if source and source["url"] else None


def _escalation(decision: dict, content: Content, maker: str | None) -> dict:
    links = []
    destination = decision["destination"]
    if destination == rules.BATTERY:
        links.append(_referral(content, "epa_battery"))
    elif destination == rules.SANITIZE:
        links.append(_referral(content, "epa_recyclers"))
    elif destination == rules.SHOP and maker:
        links.append({"title": "Official page from the maker", "url": maker})
    return {**decision, "links": [link for link in links if link]}


def _notices(status: str, category: str, confirmation: str, checklist_source: str, maker: str | None,
             model_unavailable: bool, explained: bool) -> list[str]:
    notices = []
    shown = status in ("guidance", "escalate")
    confirmed_not_electronic = category == "not_electronic" and confirmation == "confirmed" and shown
    if shown and not confirmed_not_electronic:
        notices.append(profiles.NOTICE_CLOUD)
    if maker:
        notices.append(profiles.NOTICE_MAKER)
    if status == "escalate":
        notices.append(profiles.NOTICE_PROVIDER)
    if shown and category == "cooling_appliance":
        notices.append(profiles.NOTICE_COOLING)
    elif shown and category == "appliance":
        notices.append(profiles.NOTICE_APPLIANCE)
    elif shown and checklist_source == "none" and category != "not_electronic":
        notices.append(profiles.NOTICE_NO_CHECKLIST)
    if confirmed_not_electronic:
        notices.append(profiles.NOTICE_NOT_ELECTRONIC)
    if model_unavailable:
        notices.append(profiles.NOTICE_MODEL_UNAVAILABLE)
    if explained:
        notices.append(profiles.NOTICE_GENERATED)
    return notices


def _sources(content: Content, items: list[dict], passage_sources: list[str], result: dict) -> list[dict]:
    """Every source behind shown items, used passages and the referrals the response points to."""
    if result["status"] == "needs_info":
        return []
    ids: list[str] = []
    for item in items:
        ids += item.get("source_ids") or []
    ids += passage_sources
    escalation = result["escalation"]
    category = result["device"]["category"]["value"]
    if escalation and escalation["destination"] == rules.BATTERY:
        ids.append("epa_battery")
    if (escalation and escalation["destination"] == rules.SANITIZE) or (
            result["checklist_source"] == "none" and category not in (*config.APPLIANCE_CATEGORIES, "not_electronic")):
        ids.append("epa_recyclers")
    if category == "cooling_appliance":
        ids.append("epa_rad")
    seen: set[str] = set()
    entries = []
    for sid in ids:
        if sid in seen or sid not in content.sources:
            continue
        seen.add(sid)
        s = content.sources[sid]
        entries.append({"title": s["title"], "url": s["url"], "license": s["license"], "checked_on": s["last_checked"]})
    return entries
