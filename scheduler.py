"""
scheduler.py - Turn the chosen action into concrete calendar events.

Rules:
  * Only schedule inside the student's study window (e.g. 09:00-22:00), so
    sleep hours are never used.  A window may run past midnight
    (e.g. 11:00-01:00): the late part belongs to the same study day.
  * Skip the student's blocked times (classes, work, meals ...).
  * Skip anything already busy on their calendar (Google mode: free/busy lookup).
  * If planning for today, start no earlier than the next half hour from now.
  * No sitting longer than max_block_hours; a break is inserted between sittings.
Work is placed in 30-minute units; consecutive units of the same concept are
merged into one event.  Sittings are kept unbroken where possible (a 2.5 h
session goes into one gap that fits it rather than around a class).
"""

import datetime as dt
from zoneinfo import ZoneInfo

UNIT = dt.timedelta(minutes=30)


def _subtract(intervals, cut_start, cut_end):
    out = []
    for s, e in intervals:
        if cut_end <= s or cut_start >= e:
            out.append((s, e))
            continue
        if s < cut_start:
            out.append((s, cut_start))
        if cut_end < e:
            out.append((cut_end, e))
    return out


def free_intervals(date, availability, tz, busy=(), now=None):
    tzinfo = ZoneInfo(tz)
    ws, we = availability["window"]
    start = dt.datetime.combine(date, ws, tzinfo)
    end = dt.datetime.combine(date, we, tzinfo)
    if end <= start:  # window runs past midnight, e.g. 11:00-01:00
        end = dt.datetime.combine(date + dt.timedelta(days=1), we, tzinfo)
    intervals = [(start, end)]
    # The study day can run past midnight, so check blocked times on the day
    # before, the day itself and the day after; overnight blocks (23:00-07:00)
    # end on the following day.
    for days, bs, be, _label in availability["blocked"]:
        for d in (date - dt.timedelta(days=1), date, date + dt.timedelta(days=1)):
            if d.weekday() not in days:
                continue
            b_start = dt.datetime.combine(d, bs, tzinfo)
            b_end = dt.datetime.combine(d if be > bs else d + dt.timedelta(days=1), be, tzinfo)
            intervals = _subtract(intervals, b_start, b_end)
    for bs, be in busy:
        intervals = _subtract(intervals, bs, be)
    if now is not None and now.date() == date:
        # round up to the next half hour
        n = now.astimezone(tzinfo).replace(second=0, microsecond=0)
        n += dt.timedelta(minutes=(30 - n.minute % 30) % 30)
        intervals = _subtract(intervals, start - dt.timedelta(days=1), n)
    return [(s, e) for s, e in intervals if e - s >= UNIT]


def _units(work):
    units = []
    for label, hours in work:
        units += [label] * int(round(hours * 2))
    return units


def _merge(placed):
    events = []
    for label, s, e in placed:
        if events and events[-1][0] == label and events[-1][2] == s:
            events[-1] = (label, events[-1][1], e)
        else:
            events.append((label, s, e))
    return events


def _pack_whole_sittings(units, intervals, max_units, brk):
    """Place work as unbroken sittings (<= max length); a sitting is never cut by a
    class or other blocked time - it moves to the next gap that fits it."""
    placed, i = [], 0
    for s, e in intervals:
        t, first = s, True
        while i < len(units):
            n = min(max_units, len(units) - i)
            start = t if first else t + brk
            if start + n * UNIT > e:
                break
            for k in range(n):
                placed.append((units[i + k], start + k * UNIT, start + (k + 1) * UNIT))
            i += n
            t, first = start + n * UNIT, False
        if i >= len(units):
            break
    return placed, i >= len(units)


def _pack_greedy(units, intervals, max_units, brk):
    """Fill every free half hour in order (used when whole sittings don't fit)."""
    placed, i = [], 0
    for s, e in intervals:
        t, sitting = s, 0
        while i < len(units):
            if sitting >= max_units:
                t, sitting = t + brk, 0
            if t + UNIT > e:
                break
            placed.append((units[i], t, t + UNIT))
            t += UNIT
            sitting += 1
            i += 1
        if i >= len(units):
            break
    return placed, i >= len(units)


def pack(work, intervals, availability):
    """
    work: [(label, hours)] in priority order.
    Returns (events, placed_all) where events = [(label, start, end)].
    Prefers unbroken sittings; falls back to using every free gap.
    """
    units = _units(work)
    max_units = int(availability["max_block_hours"] * 2)
    brk = dt.timedelta(minutes=availability["break_minutes"])
    placed, ok = _pack_whole_sittings(units, intervals, max_units, brk)
    if not ok:
        placed, ok = _pack_greedy(units, intervals, max_units, brk)
    return _merge(placed), ok


def capacity_hours(intervals, availability):
    """How many study hours fit today (respecting breaks)."""
    max_units = int(availability["max_block_hours"] * 2)
    brk = dt.timedelta(minutes=availability["break_minutes"])
    placed, _ = _pack_greedy(["x"] * 48, intervals, max_units, brk)
    return len(placed) / 2
