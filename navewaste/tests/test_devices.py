from collections import Counter

import pytest
import yaml
from conftest import ROOT

from ewaste_locator.find_recyclers import DEVICES
from ewaste_rag import config
from ewaste_rag.mapping import clean_label
from navewaste.devices import BY_NAME, DEVICE_TABLE, match_device


def _yaml(path: str):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def test_names_and_match_words_are_unique_and_clean():
    assert len(BY_NAME) == len(DEVICE_TABLE)
    words = [word for device in DEVICE_TABLE for word in device.match]
    assert [word for word, count in Counter(words).items() if count > 1] == []
    assert [word for word in words if word != clean_label(word)] == []


def test_every_rag_category_exists_and_all_but_two_are_reachable():
    used = {device.rag for device in DEVICE_TABLE}
    assert used == set(config.CATEGORY_IDS) - {"not_electronic"}


def test_every_locator_column_is_used_exactly_once():
    assert sorted(d.locator for d in DEVICE_TABLE if d.locator) == sorted(DEVICES)


def test_every_classifier_category_matches_except_the_catch_all():
    categories = _yaml("electronics_classifier/config/pipeline.yaml")["vocabulary"]["categories"]
    assert [c for c in categories if not match_device(c) and c != "electronic device"] == []


def test_every_reviewed_rag_synonym_matches_a_device_in_the_same_category():
    wrong = [(word, record["category"]) for record in _yaml("e-waste_disposal_rag/data/categories.yaml")
             for word in record["synonyms"]
             if not (match := match_device(word)) or match.rag != record["category"]]
    assert wrong == []


@pytest.mark.parametrize("label, name", [("Wi-Fi Router", "Router"), ("E-Reader", "E-reader"),
                                         ("  MacBook ", "Laptop"), ("phone charger", "Charger")])
def test_matching_ignores_case_hyphens_and_spacing(label, name):
    assert match_device(label).name == name


@pytest.mark.parametrize("label", ["phone case", "notebook", "television antenna", "game controller",
                                   "electronic device", "unknown", ""])
def test_near_misses_are_left_for_the_user(label):
    assert match_device(label) is None
