"""R cases at module level (rule order, destinations and applies values)."""
import pytest

from ewaste_rag.rules import decide_escalation, evaluate_rules, not_checked_rules


def run(category="phone_tablet", state=None, intent=None):
    rows = evaluate_rules(category, state or {}, intent or {})
    return {r["order"]: r["applies"] for r in rows}, decide_escalation(rows)


def test_rules_are_listed_in_order():
    rows = evaluate_rules("phone_tablet", {}, {})
    assert [r["order"] for r in rows] == list(range(1, 11))


def test_r01_battery():
    applies, esc = run(state={"battery": "swollen_or_damaged"})
    assert applies[1] == "yes" and esc["destination"] == "battery_handling"


def test_r02_work_school():
    _, esc = run(state={"ownership": "work_school"})
    assert esc["destination"] == "administrator"


def test_r03_vehicle():
    applies, esc = run("vehicle")
    assert applies[3] == "yes" and esc["destination"] == "device_shop"


def test_r04_high_sensitivity():
    _, esc = run(intent={"data_sensitivity": "high"})
    assert esc["destination"] == "sanitization_service"


def test_r05_bare_storage_even_when_recycling():
    applies, esc = run("bare_storage", intent={"disposal_route": "recycle"})
    assert applies[5] == "yes" and esc["destination"] == "sanitization_service"


def test_r06_copier():
    applies, esc = run("copier")
    assert applies[6] == "yes" and esc["destination"] == "sanitization_service"


def test_r07_dead_and_selling():
    applies, esc = run(state={"powers_on": "no"}, intent={"disposal_route": "sell"})
    assert (applies[7], applies[8]) == ("yes", "no") and esc["destination"] == "device_shop"


def test_r08_dead_recycled_and_backed_up():
    applies, esc = run(state={"powers_on": "no"}, intent={"disposal_route": "recycle", "backup_status": "done"})
    assert (applies[7], applies[8]) == ("no", "yes") and esc["destination"] == "sanitization_service"


def test_r09_locked_and_not_backed_up():
    applies, esc = run(state={"can_unlock": "no"}, intent={"backup_status": "not_done"})
    assert applies[7] == "yes" and esc["destination"] == "device_shop"


def test_r10_dead_with_no_route_or_backup():
    applies, esc = run(state={"powers_on": "no"})
    assert (applies[7], applies[8]) == ("not_checked", "yes") and esc["destination"] == "sanitization_service"


def test_failed_erase_counts_as_locked():
    applies, _ = run(intent={"erase_result": "failed", "disposal_route": "donate"})
    assert applies[7] == "yes"


def test_r11_computer_encryption_off():
    applies, esc = run("computer", state={"disk_encryption": "off"})
    assert applies[9] == "yes" and esc["destination"] == "sanitization_service"
    assert run("computer", state={"disk_encryption": "on"})[0][9] == "no"
    assert run("computer")[0][9] == "not_checked"


def test_r12_phone_encryption_off_does_not_apply():
    applies, esc = run("phone_tablet", state={"disk_encryption": "off"})
    assert applies[9] == "no" and esc is None


def test_r13_stuck_part():
    applies, esc = run(state={"stuck_part": "yes"})
    assert applies[10] == "yes" and esc["destination"] == "device_shop"


def test_r14_two_reasons_first_sets_destination():
    _, esc = run(state={"battery": "swollen_or_damaged", "ownership": "work_school"})
    assert esc["destination"] == "battery_handling" and [r["order"] for r in esc["reasons"]] == [1, 2]


@pytest.mark.parametrize("category", ["appliance", "cooling_appliance"])
def test_r15_appliances_omit_rules_7_and_8(category):
    rows = evaluate_rules(category, {"powers_on": "no"}, {"disposal_route": "sell"})
    assert [r["order"] for r in rows] == [1, 2, 3, 4, 5, 6, 9, 10]
    assert decide_escalation(rows) is None


def test_r16_no_answers():
    applies, esc = run()
    assert {k for k, v in applies.items() if v == "not_checked"} == {1, 2, 4, 7, 8, 10} and esc is None


def test_r17_both_yes_means_rules_7_and_8_no():
    applies, _ = run(state={"powers_on": "yes", "can_unlock": "yes"})
    assert (applies[7], applies[8]) == ("no", "no")


def test_not_checked_list_has_ten_rows():
    rows = not_checked_rules()
    assert len(rows) == 10 and all(r["applies"] == "not_checked" for r in rows)
