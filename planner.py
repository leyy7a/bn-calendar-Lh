"""planner.py - Glue: settings + beliefs -> BN inference -> MEU decision -> calendar events."""

import datetime as dt
import json
import os

from decide import ACTION_HOURS, ACTION_LABEL, ACTIONS, decide, group_exams
from dbn import update_mastery
from materials import concept_volumes
from model import READINESS, STRESS, days_to_state, infer
from scheduler import capacity_hours, free_intervals, pack

SHORT = {"intense": "Intense study", "focused": "Focused study", "light": "Light review"}
COLOR = {"intense": "11", "focused": "5", "light": "2", "rest": "10"}  # Google colour ids


# ---------------------------------------------------------------- beliefs ---
def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def mastery_priors_for(exam, beliefs):
    """Yesterday's rolled-up marginals for this exam, or None (use the full BN)."""
    b = beliefs.get(exam["name"])
    if not b or any(c["name"] not in b for c in exam["concepts"]):
        return None
    return {i: b[c["name"]] for i, c in enumerate(exam["concepts"], start=1)}


def initial_beliefs(cfg, exam, today):
    days = max((exam["date"] - today).days, 1)
    r = infer(cfg["ability"], [c["difficulty"] for c in exam["concepts"]], days)
    return {c["name"]: r["mastery"][i] for i, c in enumerate(exam["concepts"], start=1)}


def roll_forward(cfg, beliefs, allocation, quiz_results, today):
    """
    DBN step for every concept of every exam that was planned:
    Pr(Mastery_t) from Pr(Mastery_{t-1}), hours studied and (optional) quiz result.
    """
    hours = {(e, c): h for e, c, h in allocation}
    for exam in cfg["exams"]:
        if exam["name"] not in beliefs:
            beliefs[exam["name"]] = initial_beliefs(cfg, exam, today)
        for c in exam["concepts"]:
            key = (exam["name"], c["name"])
            beliefs[exam["name"]][c["name"]] = update_mastery(
                beliefs[exam["name"]][c["name"]], hours.get(key, 0.0), c["difficulty"],
                quiz_results.get(key))
    return beliefs


def load_state(path):
    """Beliefs file -> (beliefs, as_of). as_of = the day these beliefs describe (start of day)."""
    data = load_json(path, {})
    if "beliefs" in data:
        as_of = data.get("as_of")
        return data["beliefs"], (dt.date.fromisoformat(as_of) if as_of else None)
    return data, None  # older format: no date stored


def save_state(path, beliefs, as_of):
    save_json(path, {"as_of": as_of.isoformat() if as_of else None, "beliefs": beliefs})


def catch_up(cfg, beliefs, as_of, last_plan, target):
    """
    Bring beliefs forward to the start of `target` so a skipped check-in or a
    skipped day doesn't leave the planner with stale beliefs:
      * a plan that was never checked in -> assume it was followed, no quiz evidence
      * days with no plan at all          -> assume no study (a little forgetting)
    Returns (beliefs, as_of, messages, last_plan).
    """
    msgs = []
    if last_plan and not last_plan.get("checked_in"):
        d = dt.date.fromisoformat(last_plan["date"])
        if d < target and (as_of is None or d >= as_of):
            if as_of is not None and as_of < d:  # gap before that plan
                n = (d - as_of).days
                for _ in range(n):
                    beliefs = roll_forward(cfg, beliefs, [], {}, as_of)
                    as_of += dt.timedelta(days=1)
                msgs.append(f"{n} day(s) with no plan before {d:%b %d}: assumed no study.")
            alloc = [tuple(a) for a in last_plan["allocation"]]
            beliefs = roll_forward(cfg, beliefs, alloc, {}, d)
            as_of = d + dt.timedelta(days=1)
            last_plan["checked_in"] = True
            msgs.append(f"No check-in for {d:%b %d}: assuming you followed that plan "
                        "(no quiz evidence).")
    if as_of is not None and as_of < target:
        n = (target - as_of).days
        for _ in range(n):
            beliefs = roll_forward(cfg, beliefs, [], {}, as_of)
            as_of += dt.timedelta(days=1)
        msgs.append(f"{n} day(s) with no plan before {target:%b %d}: assumed no study "
                    "(a little forgetting).")
    return beliefs, as_of, msgs, last_plan


# ----------------------------------------------------------------- planning ---
def run_inference(cfg, date, beliefs=None, stress=None):
    beliefs = beliefs or {}
    results = []
    for exam in group_exams(cfg["exams"], date):
        days_left = (exam["date"] - date).days
        inf = infer(cfg["ability"], [c["difficulty"] for c in exam["concepts"]], days_left,
                    stress=stress if stress is not None else cfg["stress"],
                    mastery_priors=mastery_priors_for(exam, beliefs))
        vols = {k: v[1] for k, v in concept_volumes(exam).items()}
        results.append({"exam": exam, "days_left": days_left, "inference": inf, "volumes": vols})
    return results


def describe(decision):
    lines = [f"Chosen action: {ACTION_LABEL[decision.action]}", "",
             "Expected utility (MEU picks the highest feasible):"]
    for a in ACTIONS:
        mark = "  <-- chosen" if a == decision.action else ""
        feas = "" if decision.feasible[a] else "  (does not fit today)"
        lines.append(f"  {a:8s} EU = {decision.eu[a]:6.2f}{feas}{mark}")
    for name, info in decision.per_exam.items():
        j = info["inference"]["joint_rs"]
        pr = {r: sum(p for (rr, _), p in j.items() if rr == r) for r in READINESS}
        ps = {s: sum(p for (_, ss), p in j.items() if ss == s) for s in STRESS}
        lines += ["", f"{name}: {info['days_left']} days left ({days_to_state(info['days_left'])}), "
                      f"weight {info['weight']:.2f}",
                  "  Pr(Readiness) = " + ", ".join(f"{r} {pr[r]:.2f}" for r in READINESS),
                  "  Pr(Stress)    = " + ", ".join(f"{s} {ps[s]:.2f}" for s in STRESS)]
    if decision.note:
        lines += ["", "Note: " + decision.note]
    return "\n".join(lines)


def build_events(cfg, date, decision, intervals, projected=False):
    footer = "\n\nCreated by the Bayesian Study Planner (bn-calendar)."
    head = ("PROJECTED plan: assumes you follow the earlier days' plan. It is re-planned "
            "after your practice-quiz check-in.\n\n") if projected else ""
    desc = head + describe(decision) + footer
    if decision.action == "rest":
        exams = ", ".join(decision.per_exam)
        return [{"all_day": True, "date": date, "summary": "🌿 Rest day (study planner)",
                 "description": f"Exams coming up: {exams}\n\n" + desc,
                 "color": COLOR["rest"]}]
    multi = len(decision.per_exam) > 1
    work = [(f"{c} ({e})" if multi else c, h) for e, c, h in decision.allocation]
    placed, ok = pack(work, intervals, cfg["availability"])
    events = []
    for label, s, e in placed:
        events.append({"start": s, "end": e, "date": date,
                       "summary": f"📚 {SHORT[decision.action]}: {label}",
                       "description": desc, "color": COLOR[decision.action]})
    if not ok:
        decision.note += " Not all planned hours fit into today's free time."
    return events


def plan_day(cfg, date, backend, beliefs=None, now=None, stress=None, write=True,
             projected=False):
    """Plan one day. Returns (decision, events, free_hours) or (None, [], 0)."""
    results = run_inference(cfg, date, beliefs, stress)
    if not results:
        return None, [], 0.0
    if write:
        backend.clear_planner_events(date)  # re-planning replaces our own old blocks
    busy = backend.busy(date)
    intervals = free_intervals(date, cfg["availability"], cfg["timezone"], busy, now)
    free = capacity_hours(intervals, cfg["availability"])
    decision = decide(results, date, cfg["lambda"], free_hours=free)
    events = build_events(cfg, date, decision, intervals, projected)
    if write:
        for ev in events:
            backend.add_event(ev)
    return decision, events, free


def hours_summary(decision):
    return ", ".join(f"{c} {h:g}h" for _, c, h in decision.allocation) or "-"


__all__ = ["plan_day", "roll_forward", "initial_beliefs", "describe", "load_json",
           "save_json", "hours_summary", "ACTION_HOURS"]
