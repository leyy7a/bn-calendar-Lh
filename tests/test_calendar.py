"""Google Calendar backend with a fake API (no account needed): the planner must
avoid the user's events and only ever delete events it created itself."""

import datetime as dt
from zoneinfo import ZoneInfo

from calendar_backend import TAG_KEY, TAG_VAL, GoogleCalendarBackend

TZ = "America/Vancouver"
DAY = dt.date(2026, 12, 7)


class FakeRequest:
    def __init__(self, result):
        self.result = result

    def execute(self):
        return self.result


class FakeEvents:
    def __init__(self, items):
        self.items, self.deleted, self.inserted = items, [], []

    def list(self, privateExtendedProperty=None, pageToken=None, **kw):
        items = self.items
        if privateExtendedProperty:
            items = [e for e in items
                     if e.get("extendedProperties", {}).get("private", {}).get(TAG_KEY) == TAG_VAL]
        return FakeRequest({"items": items})

    def delete(self, calendarId, eventId):
        self.deleted.append(eventId)
        return FakeRequest({})

    def insert(self, calendarId, body):
        self.inserted.append(body)
        return FakeRequest(body)


class FakeService:
    def __init__(self, items):
        self._events = FakeEvents(items)

    def events(self):
        return self._events


def backend_with(items):
    b = object.__new__(GoogleCalendarBackend)  # skip the OAuth sign-in
    b.tz, b.calendar_id, b.service = TZ, "primary", FakeService(items)
    return b


def timed(id_, start, end, **extra):
    return {"id": id_, "start": {"dateTime": f"2026-12-07T{start}:00-08:00"},
            "end": {"dateTime": f"2026-12-07T{end}:00-08:00"}, **extra}


ITEMS = [
    timed("class", "10:00", "11:00"),
    timed("free-event", "15:00", "16:00", transparency="transparent"),
    {"id": "holiday", "start": {"date": "2026-12-07"}, "end": {"date": "2026-12-08"}},
    timed("old-study", "18:00", "20:00", extendedProperties={"private": {TAG_KEY: TAG_VAL}}),
]


def test_busy_uses_only_the_users_timed_events():
    busy = backend_with(ITEMS).busy(DAY)
    assert len(busy) == 1 and busy[0][0].hour == 10


def test_clear_deletes_only_planner_events():
    b = backend_with(ITEMS)
    b.clear_planner_events(DAY)
    assert b.service.events().deleted == ["old-study"]


def test_added_events_are_tagged():
    b = backend_with([])
    z = ZoneInfo(TZ)
    b.add_event({"summary": "Study", "description": "", "date": DAY,
                 "start": dt.datetime(2026, 12, 7, 9, tzinfo=z), "end": dt.datetime(2026, 12, 7, 11, tzinfo=z)})
    b.add_event({"summary": "Rest", "description": "", "date": DAY, "all_day": True})
    ins = b.service.events().inserted
    assert all(e["extendedProperties"]["private"][TAG_KEY] == TAG_VAL for e in ins)
    assert ins[1]["transparency"] == "transparent"  # rest day doesn't block time
