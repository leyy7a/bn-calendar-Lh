"""Settings validation (config.py), including bugs found while testing on Windows."""

import datetime as dt

import pytest

from config import ConfigError, _parse_date, _parse_days, parse_blocked, resolve_timezone
from conftest import make_cfg


@pytest.mark.parametrize("spec,days", [
    ("daily", set(range(7))), ("weekdays", {0, 1, 2, 3, 4}), ("weekends", {5, 6}),
    ("Mon,Wed", {0, 2}), ("Mon-Fri", {0, 1, 2, 3, 4}),
    ("Mon-Sun", set(range(7))),          # regression: used to match Monday only
    ("Fri-Mon", {4, 5, 6, 0}),           # wraps past Sunday
    ("Mon-Wed,Sat", {0, 1, 2, 5}), ("monday", {0}),
])
def test_day_specs(spec, days):
    assert _parse_days(spec) == days


def test_bad_day_name():
    with pytest.raises(ConfigError):
        _parse_days("Funday")


def test_parse_blocked_with_label():
    days, s, e, label = parse_blocked("Mon,Wed 13:00-14:30 COSC class")
    assert days == {0, 2} and s == dt.time(13) and e == dt.time(14, 30) and label == "COSC class"


@pytest.mark.parametrize("bad", ["Mon", "Mon 1pm-2pm", "Mon 13:00-13:00 Same"])
def test_bad_blocked_entries(bad):
    with pytest.raises(ConfigError):
        parse_blocked(bad)


@pytest.mark.parametrize("name", ["America/Vancouver", "vancouver", "new york", "Europe/London"])
def test_timezones(name):
    """Regression: 'vancouver' used to crash."""
    assert "/" in resolve_timezone(name)


def test_unknown_timezone():
    with pytest.raises(ConfigError):
        resolve_timezone("atlantis")


def test_relative_and_bad_dates():
    today = dt.date(2026, 12, 7)
    assert _parse_date("+4", today) == dt.date(2026, 12, 11)
    assert _parse_date("in 2 days", today) == dt.date(2026, 12, 9)
    with pytest.raises(ConfigError):
        _parse_date("next tuesday")


def test_exam_needs_three_concepts():
    with pytest.raises(ConfigError):
        make_cfg(exams=[{"name": "X", "date": "2026-12-12",
                         "concepts": [{"name": "A", "difficulty": "easy"}]}])


@pytest.mark.parametrize("field,value", [("ability", "genius"), ("stress", "medium")])
def test_invalid_values(field, value):
    with pytest.raises(ConfigError):
        make_cfg(**{field: value})


def test_unknown_stress_becomes_none():
    assert make_cfg(stress="unknown")["stress"] is None


def test_example_settings_file_loads():
    import os
    from config import load_config
    from conftest import ROOT
    cfg = load_config(os.path.join(ROOT, "student.example.yaml"))
    assert len(cfg["exams"]) == 2
