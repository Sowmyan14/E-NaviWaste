"""Each question lists what every allowed answer leads to; it must match the real follow-up request."""
import copy
import itertools
import sqlite3

import pytest

import fixture_data as fx
from ewaste_rag import config, profiles, rules
from ewaste_rag.api import Deps, assess
from ewaste_rag.schemas import INTENT_VALUES, STATE_VALUES
from fakes import FakeModel, offline
from helpers import base_request, obj_with

# name: (label, confidence, answers already sent, fields of the object, model reply)
SCENARIOS = {
    "phone": ("smartphone", 0.94, {}, {}, None),
    "phone low confidence": ("smartphone", 0.10, {}, {}, None),
    "phone selling": ("smartphone", 0.94, {"intent": {"disposal_route": "sell"}}, {}, None),
    "phone powers on": ("smartphone", 0.94, {"state": {"powers_on": "yes"}}, {}, None),
    "phone recycle, backed up": ("smartphone", 0.94, {"intent": {"disposal_route": "recycle",
                                                                 "backup_status": "done"}}, {}, None),
    "phone erased": ("smartphone", 0.94, {"intent": {"erase_result": "done"}}, {}, None),
    "phone unknown answers": ("smartphone", 0.94, {"state": {"battery": "unknown"}}, {}, None),
    "computer": ("laptop", 0.94, {}, {}, None),
    "computer low confidence": ("laptop", 0.10, {"intent": {"disposal_route": "donate"}}, {}, None),
    "washer": ("washer", 0.94, {}, {}, None),
    "general checklist": ("gadget", 0.94, {}, {}, {"category": "no_match"}),
    "model mapped": ("handset", 0.94, {}, {}, {"category": "phone_tablet"}),
    "model says not electronic": ("banana", 0.94, {}, {}, {"category": "not_electronic"}),
    "model offline": ("gadget", 0.94, {}, {}, "offline"),
    "chosen category": ("gadget", 0.10, {}, {"category_choice": "router"}, None),
}


def _request(name):
    label, confidence, answers, fields, reply = SCENARIOS[name]
    req = base_request()
    req["objects"][0]["classification"] = {"label": label, "confidence": confidence}
    req["objects"][0].update(copy.deepcopy({**answers, **fields}))
    return req, lambda: offline() if reply == "offline" else FakeModel(reply or {"category": "no_match"})


def _answer(req, field, value):
    follow = copy.deepcopy(req)
    if field == "category_choice":
        return obj_with(follow, category_choice=value)
    block, key = field.split(".")
    follow["objects"][0].setdefault(block, {})[key] = value
    return follow


def _scenarios(result):
    return [row for row in result["next_steps"] if row["kind"] == "scenario"]


def _check(now, outcome, real):
    """The outcome, applied to the current result, gives what the real follow-up returned."""
    assert outcome["status"] == real["status"]
    assert outcome["escalates"] == (real["escalation"] is not None)
    assert outcome["escalation"] == real["escalation"]
    assert outcome["maker_link"] == real["maker_link"]
    assert (outcome["maker_link_change"] is None) == (now["maker_link"] == real["maker_link"])
    assert outcome["checklist_source"] == real["checklist_source"]
    assert outcome["checklist_step_count"] == len(real["checklist"])
    if outcome["checklist_added"] is None:
        assert outcome["checklist_removed"] is None and outcome["checklist_emphasized"] is None
    else:
        steps = {item["id"]: item for item in now["checklist"]}
        for item in outcome["checklist_removed"]:
            del steps[item["id"]]
        for item in outcome["checklist_emphasized"]:
            steps[item["id"]] = {**steps[item["id"]], "emphasize": True}
        for item in outcome["checklist_added"]:
            assert item["id"] not in steps
            steps[item["id"]] = item
        assert steps == {item["id"]: item for item in real["checklist"]}

    generated = {profiles.NOTICE_GENERATED}  # the explanation is model text and is never simulated
    notices = (set(now["notices"]) - set(outcome["notices_removed"])) | set(outcome["notices_added"])
    assert notices - generated == set(real["notices"]) - generated

    scenarios = [row for row in _scenarios(now) if row not in outcome["scenarios_removed"]]
    scenarios += outcome["scenarios_added"]
    assert sorted(scenarios, key=str) == sorted(_scenarios(real), key=str)

    unchecked = [row["order"] for row in real["next_steps"] if row.get("applies") == "not_checked"]
    assert [entry["order"] for entry in outcome["still_to_check"]] == unchecked


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_answer_matches_the_real_follow_up_request(run, name):
    req, model = _request(name)
    now = run(req, model=model())["results"][0]
    assert now["questions"], "the scenario should ask something"
    for question in now["questions"]:
        assert [o["answer"] for o in question["outcomes"]] == question["allowed_values"]
        for outcome in question["outcomes"]:
            real = run(_answer(req, question["field"], outcome["answer"]), model=model())["results"][0]
            _check(now, outcome, real)


def _outcome(result, field, answer):
    question = next(q for q in result["questions"] if q["field"] == field)
    return next(o for o in question["outcomes"] if o["answer"] == answer)


def test_an_answer_that_decides_nothing_alone_says_what_else_is_needed(run):
    result = run(base_request())["results"][0]
    outcome = _outcome(result, "intent.disposal_route", "sell")
    assert not outcome["escalates"]
    needs = {entry["order"]: entry["needs"] for entry in outcome["still_to_check"]}
    assert needs[6] == ["state.powers_on", "state.can_unlock", "intent.erase_result"]
    assert needs[1] == ["state.battery"]


def test_answers_build_on_the_ones_already_sent(run):
    plain = run(base_request())["results"][0]
    alone = _outcome(plain, "state.powers_on", "no")
    assert alone["escalation"]["destination"] == "sanitization_service" and alone["destination_may_change"]

    selling = run(obj_with(base_request(), intent={"disposal_route": "sell"}))["results"][0]
    outcome = _outcome(selling, "state.powers_on", "no")
    assert outcome["escalation"]["destination"] == "device_shop"
    assert outcome["maker_link_change"] is None  # the shop keeps the maker page
    assert [item["id"] for item in outcome["checklist_removed"]]


def test_a_battery_answer_reports_the_removed_maker_link(run):
    outcome = _outcome(run(base_request())["results"][0], "state.battery", "swollen_or_damaged")
    assert outcome["escalation"]["destination"] == "battery_handling"
    assert outcome["maker_link_change"] == "removed" and outcome["maker_link"] is None
    assert profiles.NOTICE_MAKER in outcome["notices_removed"]
    assert profiles.NOTICE_PROVIDER in outcome["notices_added"]
    assert "phone-erase" in [item["id"] for item in outcome["checklist_removed"]]


def test_category_outcomes_count_steps_instead_of_listing_them(run):
    result = run(_request("phone low confidence")[0])["results"][0]
    question = result["questions"][0]
    assert question["field"] == "category_choice" and len(question["outcomes"]) == len(config.CATEGORY_IDS)
    phone = _outcome(result, "category_choice", "phone_tablet")
    assert phone["status"] == "guidance" and phone["checklist_step_count"] > 0 and phone["checklist_added"] is None
    assert _outcome(result, "category_choice", "copier")["escalation"]["destination"] == "sanitization_service"


def test_outcomes_make_no_extra_model_calls_or_database_writes(tmp_path):
    _, db = fx.build_db(tmp_path)
    model = FakeModel({"category": "phone_tablet"})
    req = base_request()
    req["objects"][0]["classification"] = {"label": "handset", "confidence": 0.10}
    result = assess(req, Deps(model=model, db_path=db, today=fx.TODAY))["results"][0]
    assert result["status"] == "needs_info" and result["questions"][0]["outcomes"]
    assert len(model.calls) == 1
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM audit").fetchone()[0] == 1
    assert con.execute("SELECT label, count FROM unmatched_labels").fetchall() == [("handset", 1)]
    con.close()


def test_missing_answers_can_always_decide_an_unchecked_rule():
    """For every partial set of answers: a not_checked rule names unsent answers, and sending them settles it."""
    fields = [("state", k, v) for k, v in STATE_VALUES.items()] + [("intent", k, v) for k, v in INTENT_VALUES.items()]
    lock = [f for f in fields if f[1] in ("powers_on", "can_unlock", "erase_result", "disposal_route", "backup_status")]
    for values in itertools.product(*[(None, *allowed) for _, _, allowed in lock]):
        sent = {"state": {}, "intent": {}}
        for (block, key, _), value in zip(lock, values):
            if value is not None:
                sent[block][key] = value
        for row in rules.evaluate_rules("computer", sent["state"], sent["intent"]):
            if row["applies"] != "not_checked":
                continue
            needed = rules.missing_answers(row["order"], sent["state"], sent["intent"])
            assert needed
            choices = [[(block, key, v) for v in allowed] for block, key, allowed in fields
                       if f"{block}.{key}" in needed]
            for combo in itertools.product(*choices):
                full = copy.deepcopy(sent)
                for block, key, value in combo:
                    assert key not in full[block]
                    full[block][key] = value
                after = {r["order"]: r["applies"] for r in
                         rules.evaluate_rules("computer", full["state"], full["intent"])}
                assert after[row["order"]] != "not_checked", (sent, row["order"], combo)
