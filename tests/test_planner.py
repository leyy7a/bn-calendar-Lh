"""End-to-end planning (planner.py): inference -> decision -> calendar events,
belief updates and skipped check-ins."""

import copy
import datetime as dt

import pytest

from calendar_backend import ICSBackend
from conftest import MONDAY, make_cfg
from planner import catch_up, plan_day, roll_forward


def _blocked_overlap(ev, start, end):
    return ev["start"] < end and start < ev["end"]


def test_plan_day_returns_decision_and_events(cfg, tmp_path):
    backend = ICSBackend(str(tmp_path / "p.ics"), cfg["timezone"])
    dec, events, free = plan_day(cfg, MONDAY, backend)
    assert dec.action in ("intense", "focused", "light", "rest")
    assert free > 0
    planned = sum(h for _, _, h in dec.allocation)
    scheduled = sum((e["end"] - e["start"]).total_seconds() / 3600 for e in events
                    if not e.get("all_day"))
    assert scheduled == pytest.approx(planned)
    assert backend.events == events


def test_events_avoid_blocked_times(tmp_path):
    cfg = make_cfg(ability="struggling")  # intense day -> lots of events
    backend = ICSBackend(str(tmp_path / "p.ics"), cfg["timezone"])
    dec, events, _ = plan_day(cfg, MONDAY, backend)
    tz = events[0]["start"].tzinfo
    lunch = (dt.datetime.combine(MONDAY, dt.time(12), tz), dt.datetime.combine(MONDAY, dt.time(13), tz))
    lecture = (dt.datetime.combine(MONDAY, dt.time(13), tz),
               dt.datetime.combine(MONDAY, dt.time(14, 30), tz))
    for ev in events:
        assert not _blocked_overlap(ev, *lunch)
        assert not _blocked_overlap(ev, *lecture)


def test_rest_day_is_one_all_day_event(tmp_path):
    cfg = make_cfg(ability="advanced", exams=[{
        "name": "Far exam", "date": "2026-12-20",
        "concepts": [{"name": n, "difficulty": "easy"} for n in "ABC"]}])
    dec, events, _ = plan_day(cfg, MONDAY, ICSBackend(str(tmp_path / "p.ics"), cfg["timezone"]))
    assert dec.action == "rest"
    assert len(events) == 1 and events[0]["all_day"]


def test_replanning_replaces_old_events(cfg, tmp_path):
    backend = ICSBackend(str(tmp_path / "p.ics"), cfg["timezone"])
    _, first, _ = plan_day(cfg, MONDAY, backend)
    plan_day(cfg, MONDAY, backend)
    assert len(backend.events) == len(first)  # no double-booking


def test_no_plan_after_last_exam(cfg, tmp_path):
    dec, events, _ = plan_day(cfg, dt.date(2026, 12, 20), ICSBackend(str(tmp_path / "p.ics"), cfg["timezone"]))
    assert dec is None and events == []


def test_ics_file_is_written_with_emoji(cfg, tmp_path):
    """Regression: writing the plan crashed on Windows (non-UTF-8 default encoding)."""
    from icalendar import Calendar
    path = tmp_path / "out" / "plan.ics"
    backend = ICSBackend(str(path), cfg["timezone"])
    _, events, _ = plan_day(cfg, MONDAY, backend)
    backend.save()
    cal = Calendar.from_ical(path.read_bytes())
    summaries = [str(c["summary"]) for c in cal.walk("VEVENT")]
    assert len(summaries) == len(events)
    assert all("📚" in s or "🌿" in s for s in summaries)


def test_quiz_results_change_next_days_beliefs(cfg):
    alloc = [("DATA310 Final", "Interactions", 2.5)]
    passed = roll_forward(cfg, {}, alloc, {("DATA310 Final", "Interactions"): "pass"}, MONDAY)
    failed = roll_forward(cfg, {}, alloc, {("DATA310 Final", "Interactions"): "fail"}, MONDAY)
    assert passed["DATA310 Final"]["Interactions"] > failed["DATA310 Final"]["Interactions"]


def test_failed_quiz_gets_more_time_next_day(cfg, tmp_path):
    """After a failed quiz, the next plan should still target that concept."""
    alloc = [("DATA310 Final", "Interactions", 2.5)]
    beliefs = roll_forward(cfg, {}, alloc, {("DATA310 Final", "Interactions"): "fail"}, MONDAY)
    dec, _, _ = plan_day(cfg, MONDAY + dt.timedelta(days=1),
                         ICSBackend(str(tmp_path / "p.ics"), cfg["timezone"]), beliefs=beliefs)
    assert dec.allocation and dec.allocation[0][1] == "Interactions"


def test_skipped_checkin_assumes_plan_was_followed(cfg):
    """Regression: planning the next day without a check-in used stale beliefs."""
    alloc = [("DATA310 Final", "Interactions", 2.5)]
    last = {"date": MONDAY.isoformat(), "allocation": alloc, "checked_in": False}
    beliefs, as_of, msgs, last = catch_up(cfg, {}, None, copy.deepcopy(last),
                                          MONDAY + dt.timedelta(days=1))
    expected = roll_forward(cfg, {}, alloc, {}, MONDAY)
    for c, p in expected["DATA310 Final"].items():
        assert beliefs["DATA310 Final"][c] == pytest.approx(p)
    assert as_of == MONDAY + dt.timedelta(days=1)
    assert last["checked_in"] and msgs


def test_catch_up_twice_does_not_double_apply(cfg):
    alloc = [("DATA310 Final", "Interactions", 2.5)]
    last = {"date": MONDAY.isoformat(), "allocation": alloc, "checked_in": False}
    target = MONDAY + dt.timedelta(days=1)
    b1, a1, _, l1 = catch_up(cfg, {}, None, last, target)
    b2, a2, msgs, _ = catch_up(cfg, copy.deepcopy(b1), a1, l1, target)
    assert b2 == b1 and a2 == a1 and msgs == []


def test_days_without_a_plan_count_as_no_study(cfg):
    start = roll_forward(cfg, {}, [], {}, MONDAY)
    b, as_of, msgs, _ = catch_up(cfg, copy.deepcopy(start), MONDAY + dt.timedelta(days=1), None,
                                 MONDAY + dt.timedelta(days=3))
    assert as_of == MONDAY + dt.timedelta(days=3)
    for c, p in b["DATA310 Final"].items():
        assert p < start["DATA310 Final"][c]  # a little forgetting
