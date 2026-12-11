"""Scheduling (scheduler.py): free time, blocked hours, packing sessions."""

import datetime as dt
from zoneinfo import ZoneInfo

from config import parse_blocked
from scheduler import capacity_hours, free_intervals, pack

TZ = "America/Vancouver"
Z = ZoneInfo(TZ)
DAY = dt.date(2026, 12, 7)  # a Monday


def av(window=("09:00", "22:00"), blocked=(), max_h=2.5, brk=15):
    t = lambda s: dt.time.fromisoformat(s)  # noqa: E731
    return {"window": (t(window[0]), t(window[1])), "blocked": [parse_blocked(b) for b in blocked],
            "max_block_hours": max_h, "break_minutes": brk}


def at(h, m=0, day=DAY):
    return dt.datetime.combine(day, dt.time(h, m), Z)


def overlaps(a_s, a_e, b_s, b_e):
    return a_s < b_e and b_s < a_e


def test_whole_window_free():
    assert free_intervals(DAY, av(), TZ) == [(at(9), at(22))]


def test_blocked_time_is_removed():
    iv = free_intervals(DAY, av(blocked=["daily 12:00-13:00 Lunch"]), TZ)
    assert iv == [(at(9), at(12)), (at(13), at(22))]


def test_blocked_only_on_listed_days():
    a = av(blocked=["Tue 12:00-13:00 Lab"])
    assert free_intervals(DAY, a, TZ) == [(at(9), at(22))]  # Monday: not blocked


def test_window_past_midnight():
    """Regression: an 11:00-02:00 window used to give no free time."""
    iv = free_intervals(DAY, av(window=("11:00", "02:00")), TZ)
    assert iv == [(at(11), at(2, day=DAY + dt.timedelta(days=1)))]


def test_overnight_block_from_previous_day():
    a = av(window=("06:00", "22:00"), blocked=["daily 23:00-07:00 Sleep"])
    assert free_intervals(DAY, a, TZ)[0][0] == at(7)


def test_calendar_busy_time_is_avoided():
    iv = free_intervals(DAY, av(), TZ, busy=[(at(15), at(16, 30))])
    assert iv == [(at(9), at(15)), (at(16, 30), at(22))]


def test_nothing_scheduled_in_the_past_today():
    iv = free_intervals(DAY, av(), TZ, now=at(14, 10))
    assert iv[0][0] == at(14, 30)  # rounded up to the next half hour


def test_sessions_respect_max_block_and_breaks():
    a = av(max_h=2.0, brk=15)
    iv = free_intervals(DAY, a, TZ)
    events, ok = pack([("A", 3.0), ("B", 2.0)], iv, a)
    assert ok
    for _, s, e in events:
        assert e - s <= dt.timedelta(hours=2)
    total = sum((e - s for _, s, e in events), dt.timedelta())
    assert total == dt.timedelta(hours=5)
    for (_, _, e1), (_, s2, _) in zip(events, events[1:]):
        assert s2 >= e1  # no overlaps


def test_sessions_never_land_in_blocked_time():
    blocked = ["daily 12:00-13:00 Lunch", "Mon 13:00-16:00 Class"]
    a = av(blocked=blocked)
    events, ok = pack([("A", 5.0)], free_intervals(DAY, a, TZ), a)
    assert ok
    for _, s, e in events:
        assert not overlaps(s, e, at(12), at(16))
        assert at(9) <= s and e <= at(22)


def test_unbroken_sitting_preferred():
    """A 2.5 h session should go into one gap that fits it, not around a class."""
    a = av(blocked=["daily 11:00-13:00 Class"])
    events, _ = pack([("A", 2.5)], free_intervals(DAY, a, TZ), a)
    assert len(events) == 1 and events[0][2] - events[0][1] == dt.timedelta(hours=2.5)


def test_not_enough_time_is_reported():
    a = av(window=("20:00", "21:00"))
    _, ok = pack([("A", 2.5)], free_intervals(DAY, a, TZ), a)
    assert not ok


def test_capacity_counts_breaks():
    a = av(window=("09:00", "14:00"), max_h=2.5, brk=30)
    # 2.5 h + 30 min break + 2.0 h left = 4.5 h of study
    assert capacity_hours(free_intervals(DAY, a, TZ), a) == 4.5
