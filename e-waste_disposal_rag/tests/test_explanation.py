"""E cases and P01: the explanation is cited, checked, switchable and never decides anything."""
import json

import pytest

from ewaste_rag.checks import blocked_reason, check_explanation
from ewaste_rag.generate import SYSTEM_PROMPT
from fakes import FakeModel, timeout

import fixture_data as fx
from helpers import base_request, obj_with

GOOD = {"sentences": [{"text": "Stop charging a swollen battery and ask a hazardous waste program for help.",
                       "passage_ids": ["passage.battery"]}]}


def request(question="swollen lithium battery"):
    return obj_with(base_request(), question=question)


def one(response):
    return response["results"][0]


def test_e01_valid_cited_sentences_are_shown_with_notice(run):
    model = FakeModel(GOOD)
    result = one(run(request(), model))
    assert result["explanation"] == GOOD["sentences"]
    assert "Generated text. Check it against the sources." in result["notices"]
    assert "FAKE EPA battery" in [s["title"] for s in result["sources"]]
    call = model.calls[0]
    assert len(call["images"]) == 2 and call["system"] == SYSTEM_PROMPT
    payload = json.loads(call["user"])
    assert payload["category"] == "phone_tablet" and payload["brand"] == "apple" and payload["object_id"] == "obj-1"
    assert "passage.battery" in [p["id"] for p in payload["passages"]]
    # The checklist is not sent, so the model cannot restate its items under an unrelated passage ID.
    assert "checklist" not in payload and "FAKE check the battery" not in call["user"]
    assert call["schema"]["properties"]["sentences"]["maxItems"] == 4


def test_the_default_query_also_retrieves_without_a_question(run):
    model = FakeModel(lambda s, u, i, sch: {"sentences": [{"text": "Back up first.", "passage_ids":
                                            [json.loads(u)["passages"][0]["id"]]}]})
    assert one(run(base_request(), model))["explanation"]


def test_e02_unretrieved_passage_id_dropped(run):
    bad = {"sentences": [{"text": "Use a refrigerant recycler.", "passage_ids": ["passage.fridge"]}]}
    result = one(run(request(), FakeModel(bad)))
    assert result["explanation"] == [] and result["status"] == "guidance" and result["checklist"]


@pytest.mark.parametrize("text", [
    "Open Settings > General and tap Reset.",             # E03
    "Run diskpart to clean the drive.",                   # E04
    "You could drill the drive to be sure.",              # E05
    "The phone is fully wiped afterwards.",               # E06
    "The screen looks cracked.",                          # E07
    "See https://example.com for steps.",                 # E08
    "Visit www.example.com.", "Email help@example.com.", "Call 1234 5678 9.",
    "Use sudo to erase it.", "Run rm -rf on the folder.", "Type format c: now.", "Then burn it outside.",
    "Try a jailbreak first.", "It is safe to dispose of afterwards.", "The result is guaranteed.",
    "I can see a crack.", "Go to Settings → General.", "Smash the board.", "Check the photo again.",
])
def test_e03_to_e08_unsafe_sentences_drop_the_whole_explanation(run, text):
    bad = {"sentences": [{"text": "Back up first.", "passage_ids": ["passage.backup"]},
                         {"text": text, "passage_ids": ["passage.battery"]}]}
    result = one(run(request("swollen battery back up"), FakeModel(bad)))
    assert result["explanation"] == [] and "Generated text. Check it against the sources." not in result["notices"]


@pytest.mark.parametrize("text", ["Contact the address on the recycler's page.", "Padding is not an issue.",
                                  "Ask the recycler how it handles lithium batteries.", "Back up your contacts."])
def test_word_filter_does_not_block_harmless_substrings(text):
    assert blocked_reason(text) is None


@pytest.mark.parametrize("raw", [
    "not json", "[]", {"sentences": []}, {"sentences": "x"}, {"other": 1},
    {"sentences": [{"text": "a", "passage_ids": ["passage.battery"]}] * 5},
    {"sentences": [{"text": "x" * 301, "passage_ids": ["passage.battery"]}]},
    {"sentences": [{"text": "Fine.", "passage_ids": []}]},
    {"sentences": [{"text": "Fine."}]},
    {"sentences": [{"text": "Fine.", "passage_ids": ["passage.battery"], "extra": 1}]},
    {"sentences": [{"text": "  ", "passage_ids": ["passage.battery"]}]},
    {"sentences": [{"text": "Fine.", "passage_ids": [5]}]},
])
def test_format_failures(raw):
    assert check_explanation(raw, {"passage.battery"}) is None


def test_format_accepts_four_sentences_and_dedupes_ids():
    raw = {"sentences": [{"text": f"Sentence {n}.", "passage_ids": ["passage.battery", "passage.battery"]}
                         for n in range(4)]}
    checked = check_explanation(json.dumps(raw), {"passage.battery"})
    assert len(checked) == 4 and checked[0]["passage_ids"] == ["passage.battery"]


def test_e09_escalation_never_calls_the_explanation_model(run):
    model = FakeModel(GOOD)
    result = one(run(obj_with(request(), state={"battery": "swollen_or_damaged"}), model))
    assert result["status"] == "escalate" and result["explanation"] == [] and model.calls == []


def test_needs_info_and_switched_off_do_not_call_the_model(run):
    model = FakeModel(GOOD)
    low = base_request()
    low["objects"][0]["classification"]["confidence"] = 0.1
    assert one(run(obj_with(low, question="swollen battery"), model))["status"] == "needs_info"
    one(run(request(), model, explanation_enabled=False))
    assert model.calls == []


def test_no_passages_or_no_checklist_means_no_explanation(run, run_with):
    model = FakeModel(GOOD)
    assert one(run(request("zzzz qqqq"), model))["explanation"] == [] and model.calls == []
    unreviewed = fx.review_all(fx.records(), skip=tuple(p["id"] for p in fx.records()["profiles"]))
    result = one(run_with(unreviewed, request(), model))
    assert result["checklist"] == [] and result["explanation"] == [] and model.calls == []


def test_p01_explanation_timeout_still_returns_guidance(run):
    result = one(run(request(), timeout()))
    assert result["status"] == "guidance" and result["explanation"] == [] and result["checklist"]
    assert result["errors"] == []


def test_unusable_model_reply_returns_guidance_without_explanation(run):
    assert one(run(request(), FakeModel("<<garbage>>")))["explanation"] == []


def test_audit_records_cited_passages_only(run, db):
    import sqlite3
    run(request(), FakeModel(GOOD))
    rows = sqlite3.connect(db).execute(
        "SELECT passage_ids FROM audit WHERE status='guidance' AND passage_ids != '[]'").fetchall()
    assert ["passage.battery"] in [json.loads(r[0]) for r in rows]


def test_prompt_states_the_sentence_length_limit():
    """The check drops any sentence over the limit, so the model must be told the limit."""
    from ewaste_rag import config
    assert str(config.MAX_SENTENCE_CHARS) in SYSTEM_PROMPT and "copy" in SYSTEM_PROMPT
