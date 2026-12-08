"""Unit tests for NLU, date parsing and entity extraction."""
from datetime import date

import pytest

from film_assistant.dateparse import extract_date
from nlu_eval_set import EVAL_SET, EVAL_TODAY

TODAY = date.fromisoformat(EVAL_TODAY)  # a Sunday


@pytest.mark.parametrize("text,expected", [
    ("15 Jan 2027", "2027-01-15"),
    ("15th January 2027", "2027-01-15"),
    ("Jan 15, 2027", "2027-01-15"),
    ("2027-01-15", "2027-01-15"),
    ("15/01/2027", "2027-01-15"),
    ("15 Jan", "2027-01-15"),  # no year: next occurrence
    ("tomorrow", "2026-12-07"),
    ("day after tomorrow", "2026-12-08"),
    ("next friday", "2026-12-11"),
    ("in 2 weeks", "2026-12-20"),
    ("29 Feb 2028", "2028-02-29"),
])
def test_valid_dates(text, expected):
    assert extract_date(text, TODAY).date == expected


@pytest.mark.parametrize("text", ["31 Feb 2027", "2027-02-30", "32/01/2027", "29 Feb 2027"])
def test_invalid_dates_flagged_not_guessed(text):
    res = extract_date(text, TODAY)
    assert res.date is None and res.invalid


def test_no_date():
    res = extract_date("book the warehouse please", TODAY)
    assert res.date is None and res.invalid is None


def test_intent_accuracy_on_main_set(svc):
    prods = svc.tools.list_productions()
    wrong = [(t, i) for t, i, _ in EVAL_SET if svc.dialogue.nlu.parse(t, TODAY, prods).intent != i]
    assert not wrong, wrong


def test_ambiguous_location_returns_candidates(svc):
    ent = svc.dialogue.nlu.parse("the warehouse", TODAY, []).entities
    assert ent.location_id is None and sorted(ent.location_candidates) == ["L1", "L2"]


def test_typo_location_is_resolved(svc):
    assert svc.dialogue.nlu.parse("Harbor Warehose", TODAY, []).entities.location_id == "L1"


def test_negated_flag(svc):
    ent = svc.dialogue.nlu.parse("book the beach without a drone", TODAY, []).entities
    assert ent.flags == {"drone": False}


def test_unknown_location_detected(svc):
    ent = svc.dialogue.nlu.parse("Book the Eiffel Tower on 15 Jan 2027", TODAY, []).entities
    assert ent.unknown_location == "Eiffel Tower"
