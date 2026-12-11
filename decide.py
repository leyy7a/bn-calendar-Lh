"""
decide.py - Expected utility, the MEU choice, and splitting hours across concepts.

Utility (stored separately in utility.csv, as in the EU lecture):

    U(Readiness, Stress, Action | DaysLeft)
        = urgency(DaysLeft) * Gain(Readiness, Action)  -  lambda * StressCost(Stress, Action)

  Gain       - how much the action helps exam success, given readiness (query variable)
  StressCost - how much stress the action adds (negative = relieves), given stress (query variable)
  urgency    - how much today's gain counts, given days left (evidence)
  lambda     - the student's personal weight on stress vs. grades (default 1.0)

Expected utility of each action, using the BN posterior (decision query):

    EU(a) = sum_{r,s} Pr(Readiness=r, Stress=s | e) * U(r, s, a)

MEU principle: take the feasible action with the highest EU.
"""

import csv
import math
import os
from dataclasses import dataclass, field

from model import READINESS, STRESS, days_to_state

HERE = os.path.dirname(os.path.abspath(__file__))

ACTIONS = ["intense", "focused", "light", "rest"]
ACTION_HOURS = {"intense": 5.0, "focused": 2.5, "light": 1.0, "rest": 0.0}
ACTION_LABEL = {
    "intense": "Intense mandatory 5-hour study block",
    "focused": "Focused 2.5-hour session on the weakest concept",
    "light": "Light 1-hour review of the weakest concept",
    "rest": "Rest day (no study scheduled)",
}


def load_utility(path=os.path.join(HERE, "utility.csv")):
    gain, cost, urgency, reasons = {}, {}, {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            comp, state, action, value = row["component"], row["state"], row["action"], float(row["value"])
            if comp == "gain":
                gain[(state, action)] = value
            elif comp == "stress_cost":
                cost[(state, action)] = value
            elif comp == "urgency":
                urgency[state] = value
            reasons[(comp, state, action)] = row["reason"]
    return {"gain": gain, "cost": cost, "urgency": urgency, "reasons": reasons}


UTIL = load_utility()


def utility(r, s, a, days_state, lam=1.0, util=UTIL):
    return util["urgency"][days_state] * util["gain"][(r, a)] - lam * util["cost"][(s, a)]


def utility_table(days_state, lam=1.0):
    """Full U(r, s, a) table for one DaysLeft value (for the report)."""
    return {(r, s, a): utility(r, s, a, days_state, lam)
            for r in READINESS for s in STRESS for a in ACTIONS}


def expected_utilities(joint_rs, days_left, lam=1.0):
    ds = days_to_state(days_left)
    return {a: sum(p * utility(r, s, a, ds, lam) for (r, s), p in joint_rs.items())
            for a in ACTIONS}


@dataclass
class Decision:
    action: str
    eu: dict                     # combined EU per action
    feasible: dict               # action -> bool
    allocation: list = field(default_factory=list)  # [(exam, concept, hours)]
    per_exam: dict = field(default_factory=dict)    # exam -> {"eu":..., "weight":..., "inference":...}
    note: str = ""


def group_exams(exams, today):
    """
    Exams that compete for today's time: the nearest upcoming exam plus any
    other exam within 3 days of it.  Exams further out wait their turn.
    """
    upcoming = [e for e in exams if (e["date"] - today).days >= 1]
    if not upcoming:
        return []
    upcoming.sort(key=lambda e: e["date"])
    first = upcoming[0]["date"]
    return [e for e in upcoming if (e["date"] - first).days <= 3]


def allocate(action, concept_rows):
    """
    Split the action's hours across concepts.

    concept_rows: [(exam_name, concept_name, weight)] where
        weight = exam_weight * Pr(Mastery = low) * volume
    focused, light -> all hours on the single highest-weight concept
    intense        -> split proportionally in whole-hour pieces (so no choppy
                      30-minute fragments); the largest remainders get the
                      leftover hours
    """
    hours = ACTION_HOURS[action]
    if hours == 0 or not concept_rows:
        return []
    rows = sorted(concept_rows, key=lambda x: -x[2])
    if action in ("focused", "light"):
        e, c, _ = rows[0]
        return [(e, c, hours)]
    units = int(hours)  # 1-hour pieces
    total_w = sum(w for _, _, w in rows) or 1.0
    raw = [(e, c, units * w / total_w) for e, c, w in rows]
    alloc = [[e, c, math.floor(x)] for e, c, x in raw]
    left = units - sum(a[2] for a in alloc)
    order = sorted(range(len(raw)), key=lambda i: -(raw[i][2] - math.floor(raw[i][2])))
    for i in order[:left]:
        alloc[i][2] += 1
    return [(e, c, float(h)) for e, c, h in alloc if h > 0]


def decide(exam_results, today, lam=1.0, free_hours=None):
    """
    exam_results: list of dicts {exam, days_left, inference, volumes}
        inference = model.infer(...) output for that exam
        volumes   = {concept_name: volume factor}
    free_hours: hours available today (None = unlimited); actions that do not fit
        are infeasible and skipped (MEU over the feasible actions).
    """
    if not exam_results:
        return None

    # Nearer exams get more weight when several compete for the same day.
    inv = {r["exam"]["name"]: 1.0 / r["days_left"] for r in exam_results}
    tot = sum(inv.values())
    weights = {k: v / tot for k, v in inv.items()}

    combined = {a: 0.0 for a in ACTIONS}
    per_exam = {}
    concept_rows = []
    for r in exam_results:
        name = r["exam"]["name"]
        eu = expected_utilities(r["inference"]["joint_rs"], r["days_left"], lam)
        per_exam[name] = {"eu": eu, "weight": weights[name], "inference": r["inference"],
                          "days_left": r["days_left"]}
        for a in ACTIONS:
            combined[a] += weights[name] * eu[a]
        for i, concept in enumerate(r["exam"]["concepts"], start=1):
            p_low = 1 - r["inference"]["mastery"][i]
            vol = r["volumes"].get(concept["name"], 1.0)
            concept_rows.append((name, concept["name"], weights[name] * p_low * vol))

    feasible = {a: (free_hours is None or ACTION_HOURS[a] <= free_hours + 1e-9) for a in ACTIONS}
    candidates = [a for a in ACTIONS if feasible[a]]
    best = max(candidates, key=lambda a: combined[a])
    note = ""
    unconstrained = max(ACTIONS, key=lambda a: combined[a])
    if unconstrained != best:
        note = (f"'{unconstrained}' had the highest EU but only {free_hours:.1f} h are free "
                f"today, so the best feasible action was chosen.")
    return Decision(best, combined, feasible, allocate(best, concept_rows), per_exam, note)
