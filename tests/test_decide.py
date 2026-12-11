"""Utility, expected utility and the MEU decision (decide.py, utility.csv)."""

import datetime as dt
from itertools import product

import pytest

from decide import (ACTION_HOURS, ACTIONS, UTIL, allocate, decide, expected_utilities,
                    group_exams, utility, utility_table)
from model import DAYS, READINESS, STRESS, infer


def test_utility_csv_is_complete():
    assert set(UTIL["gain"]) == set(product(READINESS, ACTIONS))
    assert set(UTIL["cost"]) == set(product(STRESS, ACTIONS))
    assert set(UTIL["urgency"]) == set(DAYS)
    assert all(reason.strip() for reason in UTIL["reasons"].values())


def test_utility_stays_in_range():
    for d in DAYS:
        for v in utility_table(d).values():
            assert -10 <= v <= 10


def test_utility_formula_by_hand():
    # urgency(few)=1.0, Gain(low, intense)=10, StressCost(high, intense)=4.5
    assert utility("low", "high", "intense", "few", lam=1.0) == pytest.approx(10 - 4.5)
    assert utility("low", "high", "intense", "few", lam=2.0) == pytest.approx(10 - 9)


def test_expected_utility_is_weighted_sum():
    joint = {(r, s): 0.0 for r in READINESS for s in STRESS}
    joint[("low", "high")], joint[("high", "low")] = 0.25, 0.75
    eu = expected_utilities(joint, 2)
    for a in ACTIONS:
        assert eu[a] == pytest.approx(0.25 * utility("low", "high", a, "few")
                                      + 0.75 * utility("high", "low", a, "few"))


def _result(ab, diffs, days, stress=None, name="Exam", concepts=("A", "B", "C")):
    return {"exam": {"name": name, "concepts": [{"name": c, "difficulty": d}
                                                for c, d in zip(concepts, diffs)]},
            "days_left": days, "inference": infer(ab, diffs, days, stress), "volumes": {}}


@pytest.mark.parametrize("ab,diffs,days,stress,action", [
    ("struggling", ["easy", "hard", "hard"], 3, None, "intense"),
    ("average", ["easy", "hard", "easy"], 6, None, "focused"),
    ("advanced", ["easy"] * 3, 3, None, "light"),
    ("advanced", ["easy"] * 3, 10, None, "rest"),
    ("average", ["easy", "hard", "easy"], 10, "high", "rest"),
])
def test_scenario_decisions(ab, diffs, days, stress, action):
    """The expected action for each student scenario in the report."""
    d = decide([_result(ab, diffs, days, stress)], dt.date(2026, 12, 7))
    assert d.action == action


def test_meu_picks_highest_eu():
    d = decide([_result("average", ["easy", "hard", "easy"], 6)], dt.date(2026, 12, 7))
    assert d.eu[d.action] == max(d.eu.values())


def test_infeasible_action_is_skipped():
    """busy_day scenario: intense is best but only 3.5 h are free."""
    r = [_result("struggling", ["easy", "hard", "hard"], 3)]
    d = decide(r, dt.date(2026, 12, 7), free_hours=3.5)
    assert not d.feasible["intense"]
    assert d.action == "focused"
    assert "intense" in d.note


def test_no_free_time_means_rest():
    d = decide([_result("struggling", ["easy", "hard", "hard"], 3)], dt.date(2026, 12, 7),
               free_hours=0)
    assert d.action == "rest" and d.allocation == []


def test_higher_lambda_never_adds_study():
    """Caring more about stress should never make the plan longer."""
    r = infer("average", ["easy", "hard", "hard"], 5)
    hours = []
    for lam in (0.25, 0.5, 1, 2, 3):
        eu = expected_utilities(r["joint_rs"], 5, lam)
        hours.append(ACTION_HOURS[max(eu, key=eu.get)])
    assert hours == sorted(hours, reverse=True)


@pytest.mark.parametrize("action", ["intense", "focused", "light"])
def test_allocation_uses_exactly_the_action_hours(action):
    rows = [("E", "A", 0.2), ("E", "B", 0.7), ("E", "C", 0.5)]
    alloc = allocate(action, rows)
    assert sum(h for _, _, h in alloc) == ACTION_HOURS[action]


def test_focused_goes_to_weakest_concept():
    assert allocate("focused", [("E", "A", 0.2), ("E", "B", 0.7), ("E", "C", 0.5)]) == [("E", "B", 2.5)]


def test_intense_split_is_whole_hours_and_proportional():
    alloc = allocate("intense", [("E", "A", 0.1), ("E", "B", 0.6), ("E", "C", 0.3)])
    assert all(h == int(h) for _, _, h in alloc)
    hours = {c: h for _, c, h in alloc}
    assert hours["B"] >= hours.get("C", 0) >= hours.get("A", 0)


def test_rest_allocates_nothing():
    assert allocate("rest", [("E", "A", 1.0)]) == []


def _exam(name, date):
    return {"name": name, "date": date, "concepts": []}


def test_group_exams_within_three_days():
    today = dt.date(2026, 12, 7)
    exams = [_exam("A", dt.date(2026, 12, 10)), _exam("B", dt.date(2026, 12, 13)),
             _exam("C", dt.date(2026, 12, 14)), _exam("Past", dt.date(2026, 12, 7))]
    assert [e["name"] for e in group_exams(exams, today)] == ["A", "B"]


def test_nearer_exam_gets_more_weight():
    today = dt.date(2026, 12, 7)
    r = [_result("average", ["easy", "hard", "easy"], 2, name="Soon"),
         _result("average", ["easy", "hard", "easy"], 4, name="Later", concepts=("D", "E", "F"))]
    d = decide(r, today)
    assert d.per_exam["Soon"]["weight"] == pytest.approx(2 / 3)
    assert sum(i["weight"] for i in d.per_exam.values()) == pytest.approx(1.0)
