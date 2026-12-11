"""config.py - Load and validate the student's settings file (YAML)."""

import datetime as dt
import os

import yaml

from model import ABILITY, DIFFICULTY, N_CONCEPTS, STRESS

DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


class ConfigError(Exception):
    pass


TZ_REGIONS = ["America", "Europe", "Asia", "Africa", "Australia", "Pacific", "Atlantic"]


def resolve_timezone(name):
    """Accept 'America/Vancouver', or a city like 'vancouver' / 'new york'."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    name = str(name or "").strip()
    city = "_".join(w.capitalize() for w in name.replace("_", " ").split())
    for key in [name] + [f"{r}/{city}" for r in TZ_REGIONS]:
        try:
            ZoneInfo(key)
            return key
        except (ZoneInfoNotFoundError, ValueError):
            continue
    raise ConfigError(f"Unknown time zone '{name}'. Use a name like America/Vancouver.")


def _parse_date(v, today=None):
    """YYYY-MM-DD, or a date relative to today: '+5' / 'in 5 days' (handy for examples)."""
    if isinstance(v, dt.date):
        return v
    s = str(v).strip().lower()
    rel = s[1:] if s.startswith("+") else (s[3:].replace("days", "").replace("day", "")
                                            if s.startswith("in ") else None)
    if rel is not None:
        try:
            return (today or dt.date.today()) + dt.timedelta(days=int(rel.strip()))
        except ValueError:
            pass
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        raise ConfigError(f"Exam date '{v}' should be YYYY-MM-DD (or '+5' = in 5 days).")


def _parse_time(s):
    h, m = str(s).strip().split(":")
    return dt.time(int(h), int(m))


def _day_index(name, spec):
    d = name.strip().lower()[:3]
    if d not in DAY_NAMES:
        raise ConfigError(f"Unknown day '{name}' in '{spec}'. Use Mon, Tue, ... Sun, "
                          "ranges like Mon-Fri, or daily / weekdays / weekends.")
    return DAY_NAMES.index(d)


def _parse_days(spec):
    """'daily', 'weekdays', 'weekends', 'Mon,Wed', 'Mon-Fri', 'Fri-Mon', 'Mon-Wed,Sat'"""
    s = spec.strip().lower()
    if s in ("daily", "everyday", "all"):
        return set(range(7))
    if s == "weekdays":
        return set(range(5))
    if s == "weekends":
        return {5, 6}
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            i, j = _day_index(a, spec), _day_index(b, spec)
            k = i
            while True:  # walk forward, wrapping Sun -> Mon
                out.add(k)
                if k == j:
                    break
                k = (k + 1) % 7
        else:
            out.add(_day_index(part, spec))
    return out


def parse_blocked(entry):
    """'Mon,Wed 13:00-14:30 COSC class' -> (days, start, end, label).
    An end time earlier than the start (e.g. 23:00-07:00) runs past midnight."""
    parts = entry.split(None, 2)
    if len(parts) < 2:
        raise ConfigError(f"Blocked time must look like 'Mon,Wed 13:00-14:30 Label': {entry!r}")
    days = _parse_days(parts[0])
    try:
        start, end = parts[1].split("-")
        start, end = _parse_time(start), _parse_time(end)
    except ValueError:
        raise ConfigError(f"Times must be 24-hour HH:MM-HH:MM, e.g. 15:00-17:00: {entry!r}")
    if start == end:
        raise ConfigError(f"Start and end time are the same: {entry!r}")
    label = parts[2] if len(parts) > 2 else "Blocked"
    return days, start, end, label


def load_config(path):
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = parse_config(raw, os.path.dirname(os.path.abspath(path)))
    cfg["path"] = os.path.abspath(path)
    return cfg


def parse_config(cfg, base="."):
    """Validate a settings dict (from YAML or the web app) into the planner's format."""

    ability = cfg.get("ability")
    if ability is not None and ability not in ABILITY:
        raise ConfigError(f"ability must be one of {ABILITY} (or omitted)")
    stress = cfg.get("stress", "unknown")
    if stress not in STRESS + ["unknown", None]:
        raise ConfigError(f"stress must be one of {STRESS} or 'unknown'")

    exams = []
    for e in cfg.get("exams", []):
        concepts = e.get("concepts", [])
        if len(concepts) != N_CONCEPTS:
            raise ConfigError(f"Exam '{e.get('name')}' needs exactly {N_CONCEPTS} concepts "
                              f"(keeps the network at 10 variables); found {len(concepts)}.")
        for c in concepts:
            if c.get("difficulty") not in DIFFICULTY:
                raise ConfigError(f"Concept '{c.get('name')}' difficulty must be easy or hard")
            if c.get("file"):
                c["file"] = os.path.normpath(os.path.join(base, c["file"]))
        exams.append({"name": e["name"], "date": _parse_date(e["date"]), "concepts": concepts})
    if not exams:
        raise ConfigError("No exams listed in the settings file.")

    av = cfg.get("availability", {}) or {}
    win = av.get("study_window", "09:00-22:00")
    ws, we = win.split("-")
    availability = {
        "window": (_parse_time(ws), _parse_time(we)),
        "blocked": [parse_blocked(b) for b in av.get("blocked", []) or []],
        "max_block_hours": float(av.get("max_block_hours", 2.5)),
        "break_minutes": int(av.get("break_minutes", 15)),
    }

    return {
        "student": cfg.get("student", "Student"),
        "ability": ability,
        "stress": None if stress in ("unknown", None) else stress,
        "lambda": float(cfg.get("lambda", 1.0)),
        "timezone": resolve_timezone(cfg.get("timezone", "America/Vancouver")),
        "exams": exams,
        "availability": availability,
        "path": None,
    }
