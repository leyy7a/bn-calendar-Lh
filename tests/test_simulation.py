"""Multi-day simulation (simulate.py): the planner adapts to quiz evidence."""

import datetime as dt

from calendar_backend import ICSBackend
from conftest import MONDAY, make_cfg
from simulate import simulate_days


def run(ability, seed=7, days=10):
    cfg = make_cfg(ability=ability)
    cfg["exams"][0]["date"] = MONDAY + dt.timedelta(days=days)
    return simulate_days(cfg, MONDAY, ICSBackend("unused.ics", cfg["timezone"]), seed=seed)


def test_simulation_is_reproducible():
    assert [r["action"] for r in run("average", 3)] == [r["action"] for r in run("average", 3)]


def test_one_row_per_day_until_exam():
    assert len(run("average")) == 10


def test_struggling_student_studies_more_than_advanced():
    hours = {"intense": 5, "focused": 2.5, "light": 1, "rest": 0}
    total = lambda rows: sum(hours[r["action"]] for r in rows)  # noqa: E731
    seeds = range(5)
    assert sum(total(run("struggling", s)) for s in seeds) > sum(total(run("advanced", s)) for s in seeds)


def test_beliefs_end_closer_to_truth_than_they_start():
    """Over many simulated students, the final belief predicts the hidden mastery
    better than chance (Brier score below 0.25)."""
    sq_err, n = 0.0, 0
    for seed in range(20):
        last = run("average", seed)[-1]
        for c, p in last["belief"].items():
            truth = 1.0 if last["truth"][c] == "high" else 0.0
            sq_err += (p - truth) ** 2
            n += 1
    assert sq_err / n < 0.25
