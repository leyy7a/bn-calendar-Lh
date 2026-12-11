"""
calendar_backend.py - Where the plan goes.

Two backends with the same interface:

  ICSBackend (default)   - writes an .ics file you can import into Google,
                           Apple or Outlook Calendar.  No account needed, so
                           anyone (e.g. a TA) can run the project.
  GoogleCalendarBackend  - uses the Google Calendar API (OAuth):
                             * reads your existing events so busy times are avoided
                             * deletes study blocks THIS planner created earlier on
                               that day (so re-planning never double-books)
                             * inserts the new study blocks
                           Your own events are never modified or deleted: the
                           planner only touches events it tagged itself
                           (private extended property bnplanner=1).
"""

import datetime as dt
import os
import uuid
from zoneinfo import ZoneInfo

TAG_KEY, TAG_VAL = "bnplanner", "1"


class ICSBackend:
    name = "ics"

    def __init__(self, path, tz):
        self.path = path
        self.tz = tz
        self.events = []

    def busy(self, date):
        return []  # no calendar to read in file mode

    def clear_planner_events(self, date):
        self.events = [e for e in self.events if e["date"] != date]

    def add_event(self, ev):
        self.events.append(ev)

    def save(self):
        from icalendar import Calendar, Event

        cal = Calendar()
        cal.add("prodid", "-//Bayesian Study Planner//bn-calendar//EN")
        cal.add("version", "2.0")
        for ev in self.events:
            e = Event()
            e.add("uid", f"{uuid.uuid4()}@bn-calendar")
            e.add("summary", ev["summary"])
            e.add("description", ev["description"])
            e.add("dtstamp", dt.datetime.now(ZoneInfo("UTC")))
            if ev.get("all_day"):
                e.add("dtstart", ev["date"])
                e.add("dtend", ev["date"] + dt.timedelta(days=1))
                e.add("transp", "TRANSPARENT")
            else:
                e.add("dtstart", ev["start"])
                e.add("dtend", ev["end"])
            e.add("x-bnplanner", "1")
            cal.add_component(e)
        if hasattr(cal, "add_missing_timezones"):  # icalendar >= 6: embed VTIMEZONE
            cal.add_missing_timezones()
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(cal.to_ical())
        return self.path


class GoogleCalendarBackend:
    """Requires: pip install google-api-python-client google-auth-oauthlib"""

    name = "google"
    SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

    def __init__(self, tz, credentials="credentials.json", token="token.json",
                 calendar_id="primary"):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        self.tz = tz
        self.calendar_id = calendar_id
        from google.auth.exceptions import RefreshError

        creds = None
        if os.path.exists(token):
            try:
                creds = Credentials.from_authorized_user_file(token, self.SCOPES)
            except ValueError:  # corrupted / old token file
                creds = None
        if creds and not creds.valid and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError:
                # Apps in Google's "Testing" mode get sign-ins that expire after
                # 7 days (or the user revoked access): sign in again.
                print("Google sign-in expired - opening the browser to sign in again.")
                creds = None
        if not creds or not creds.valid:
            if not os.path.exists(credentials):
                raise FileNotFoundError(credentials)
            flow = InstalledAppFlow.from_client_secrets_file(credentials, self.SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token, "w", encoding="utf-8") as f:
            f.write(creds.to_json())
        self.service = build("calendar", "v3", credentials=creds)

    def _day_bounds(self, date):
        tzinfo = ZoneInfo(self.tz)
        start = dt.datetime.combine(date, dt.time(0, 0), tzinfo)
        return start.isoformat(), (start + dt.timedelta(days=1)).isoformat()

    def _list(self, date, **kw):
        tmin, tmax = self._day_bounds(date)
        items, page = [], None
        while True:
            resp = self.service.events().list(
                calendarId=self.calendar_id, timeMin=tmin, timeMax=tmax,
                singleEvents=True, orderBy="startTime", pageToken=page, **kw).execute()
            items += resp.get("items", [])
            page = resp.get("nextPageToken")
            if not page:
                return items

    def busy(self, date):
        """Busy intervals from the user's own timed, non-'free' events."""
        out = []
        for ev in self._list(date):
            if ev.get("transparency") == "transparent":
                continue
            if ev.get("extendedProperties", {}).get("private", {}).get(TAG_KEY) == TAG_VAL:
                continue  # our own study blocks are replaced, not avoided
            s, e = ev["start"].get("dateTime"), ev["end"].get("dateTime")
            if s and e:  # all-day events are ignored
                out.append((dt.datetime.fromisoformat(s), dt.datetime.fromisoformat(e)))
        return out

    def clear_planner_events(self, date):
        for ev in self._list(date, privateExtendedProperty=f"{TAG_KEY}={TAG_VAL}"):
            self.service.events().delete(calendarId=self.calendar_id, eventId=ev["id"]).execute()

    def add_event(self, ev):
        body = {
            "summary": ev["summary"],
            "description": ev["description"],
            "extendedProperties": {"private": {TAG_KEY: TAG_VAL}},
            "colorId": ev.get("color", "9"),
        }
        if ev.get("all_day"):
            body["start"] = {"date": ev["date"].isoformat()}
            body["end"] = {"date": (ev["date"] + dt.timedelta(days=1)).isoformat()}
            body["transparency"] = "transparent"
        else:
            body["start"] = {"dateTime": ev["start"].isoformat(), "timeZone": self.tz}
            body["end"] = {"dateTime": ev["end"].isoformat(), "timeZone": self.tz}
        self.service.events().insert(calendarId=self.calendar_id, body=body).execute()

    def save(self):
        return "Google Calendar (primary)"
