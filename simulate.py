"""
simulate.py - Simulated students, to show the system adapts.

1. Scenario table: different students / concept difficulties on one day ->
   which action does the planner pick, and why (EU of every action).
2. Multi-day run: a simulated student with HIDDEN true mastery studies according
   to the plan every day until the exam.  After each session they take a short
   practice quiz on what they studied; the result is evidence for the DBN update
   (dbn.py), and the next day is re-planned with the new beliefs.
"""

import copy
import datetime as dt
import random

from dbn import P_NOW_HIGH, P_PASS, hours_to_study
from model import P_MASTERY_HIGH, days_to_state
from planner import describe, hours_summary, plan_day, roll_forward


def run_scenario(cfg, date, backend):
    decision, events, free = plan_day(cfg, date, backend)
    return decision, events, free


def simulate_days(cfg, start, backend, seed=7, verbose=False):
    rng = random.Random(seed)
    ability = cfg["ability"] or "average"
    # hidden ground truth for the simulated student
    truth = {(e["name"], c["name"]): rng.random() < P_MASTERY_HIGH[(c["difficulty"], ability)]
             for e in cfg["exams"] for c in e["concepts"]}
    diff = {(e["name"], c["name"]): c["difficulty"] for e in cfg["exams"] for c in e["concepts"]}
    last_exam = max(e["date"] for e in cfg["exams"])

    beliefs, rows = {}, []
    day = start
    while day < last_exam:
        decision, events, free = plan_day(cfg, day, backend, beliefs=copy.deepcopy(beliefs))
        if decision is None:
            day += dt.timedelta(days=1)
            continue
        studied = {(e, c): h for e, c, h in decision.allocation}
        # student studies -> true mastery changes (sampled from the DBN transition CPT)
        for key in truth:
            state = "high" if truth[key] else "low"
            p = P_NOW_HIGH[(state, hours_to_study(studied.get(key, 0)), diff[key])]
            truth[key] = rng.random() < p
        # practice quiz on what was studied today
        quiz = {key: ("pass" if rng.random() < P_PASS["high" if truth[key] else "low"] else "fail")
                for key in studied}
        beliefs = roll_forward(cfg, beliefs, decision.allocation, quiz, day)
        exam_names = list(decision.per_exam)
        rows.append({
            "date": day,
            "days_left": {n: decision.per_exam[n]["days_left"] for n in exam_names},
            "action": decision.action,
            "eu": decision.eu,
            "hours": hours_summary(decision),
            "quiz": ", ".join(f"{c}:{r}" for (e, c), r in quiz.items()) or "-",
            "belief": {c: round(p, 2) for e in exam_names for c, p in beliefs[e].items()},
            "truth": {c: ("high" if v else "low") for (e, c), v in truth.items() if e in exam_names},
        })
        if verbose:
            print(day, decision.action, hours_summary(decision))
        day += dt.timedelta(days=1)
    return rows
