"""
experiments.py - Experiments for the report's Results / Discussion section.

    python experiments.py            (about 1-2 minutes; writes examples/experiments.md)
    python experiments.py --seeds 10 (faster, fewer simulated students)

1. Planner vs. fixed study habits: simulated students (hidden true mastery, sampled
   quizzes, see simulate.py) follow either the Bayesian planner or a fixed rule
   ("always focused", "always intense", ...).  Compared on how many concepts are
   truly mastered on exam day and how many hours it took.
2. Sensitivity to lambda (stress weight): which action is chosen as lambda changes.
3. Robustness of the hand-crafted utilities: every utility value is randomly
   perturbed by up to +/-20%; how often does the decision change?
4. Value of the practice quiz: how well the planner's beliefs track the hidden
   truth with and without quiz evidence (Brier score; lower = better).
"""

import argparse
import copy
import datetime as dt
import os
import random
import statistics
import sys
import time
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import decide as decide_mod  # noqa: E402
from calendar_backend import ICSBackend  # noqa: E402
from config import parse_config  # noqa: E402
from dbn import P_NOW_HIGH, P_PASS, hours_to_study  # noqa: E402
from decide import ACTION_HOURS, ACTIONS, allocate, expected_utilities  # noqa: E402
from model import P_MASTERY_HIGH, infer  # noqa: E402
from planner import plan_day, roll_forward  # noqa: E402

START = dt.date(2026, 12, 7)
DAYS_BEFORE = 10

STUDENT = {
    "student": "Simulated student", "stress": "unknown", "lambda": 1.0,
    "timezone": "America/Vancouver",
    "exams": [{"name": "Final", "date": (START + dt.timedelta(days=DAYS_BEFORE)).isoformat(),
               "concepts": [{"name": "C1", "difficulty": "easy"},
                            {"name": "C2", "difficulty": "hard"},
                            {"name": "C3", "difficulty": "hard"}]}],
    "availability": {"study_window": "09:00-22:00", "blocked": ["daily 12:00-13:00 Lunch"],
                     "max_block_hours": 2.5, "break_minutes": 15},
}

POLICIES = ["planner", "always intense", "always focused", "always light", "rest until 3 days left"]


def make_cfg(ability):
    raw = copy.deepcopy(STUDENT)
    raw["ability"] = ability
    return parse_config(raw, HERE)


# ------------------------------------------------------------ 1. simulation ---
def run_student(cfg, policy, seed, use_quiz=True):
    """One simulated student until the exam. Returns metrics."""
    rng = random.Random(seed)
    exam = cfg["exams"][0]
    keys = [(exam["name"], c["name"]) for c in exam["concepts"]]
    diff = {(exam["name"], c["name"]): c["difficulty"] for c in exam["concepts"]}
    truth = {k: rng.random() < P_MASTERY_HIGH[(diff[k], cfg["ability"])] for k in keys}
    backend = ICSBackend(os.devnull, cfg["timezone"])
    beliefs, hours_total, day = {}, 0.0, START
    sq = []
    while day < exam["date"]:
        dec, _, _ = plan_day(cfg, day, backend, beliefs=copy.deepcopy(beliefs), write=False)
        days_left = (exam["date"] - day).days
        if policy == "planner":
            alloc = dec.allocation
        else:
            action = {"always intense": "intense", "always focused": "focused",
                      "always light": "light"}.get(policy)
            if policy == "rest until 3 days left":
                action = "rest" if days_left > 3 else "intense"
            info = dec.per_exam[exam["name"]]
            rows = [(exam["name"], c["name"], 1 - info["inference"]["mastery"][i])
                    for i, c in enumerate(exam["concepts"], start=1)]
            alloc = allocate(action, rows)
        studied = {(e, c): h for e, c, h in alloc}
        hours_total += sum(studied.values())
        for k in keys:  # true mastery moves according to the DBN transition
            p = P_NOW_HIGH[("high" if truth[k] else "low", hours_to_study(studied.get(k, 0)), diff[k])]
            truth[k] = rng.random() < p
        quiz = {}
        if use_quiz:
            quiz = {k: ("pass" if rng.random() < P_PASS["high" if truth[k] else "low"] else "fail")
                    for k in studied}
        beliefs = roll_forward(cfg, beliefs, alloc, quiz, day)
        day += dt.timedelta(days=1)
    for k in keys:
        sq.append((beliefs[k[0]][k[1]] - (1.0 if truth[k] else 0.0)) ** 2)
    return {"mastered": sum(truth.values()), "hours": hours_total, "brier": statistics.mean(sq)}


def compare_policies(seeds):
    lines = ["## 1. Planner vs. fixed study habits", "",
             f"{seeds} simulated students per row; each starts {DAYS_BEFORE} days before an exam with "
             "one easy and two hard concepts. *Mastered* = concepts truly mastered on exam day (out "
             "of 3, hidden from the planner). *Hours* = total study hours. *Mastered per 10 h* = "
             "how efficiently the hours were used.", "",
             "| Ability | Policy | Mastered (of 3) | Hours | Mastered per 10 h |",
             "|---|---|---|---|---|"]
    raw = {}
    for ability in ("struggling", "average", "advanced"):
        cfg = make_cfg(ability)
        for policy in POLICIES:
            res = [run_student(cfg, policy, s) for s in range(seeds)]
            m = statistics.mean(r["mastered"] for r in res)
            h = statistics.mean(r["hours"] for r in res)
            raw[(ability, policy)] = (m, h)
            eff = f"{10 * m / h:.2f}" if h else "-"
            name = f"**{policy}**" if policy == "planner" else policy
            lines.append(f"| {ability} | {name} | {m:.2f} | {h:.1f} | {eff} |")
            print(f"  {ability:10s} {policy:24s} mastered {m:.2f}  hours {h:5.1f}")
    lines.append("")
    return lines, raw


# --------------------------------------------------------- 2. lambda sweep ---
SCENARIOS = [
    ("Struggling, easy/hard/hard, 3 days", "struggling", ["easy", "hard", "hard"], 3, None),
    ("Average, easy/hard/easy, 6 days", "average", ["easy", "hard", "easy"], 6, None),
    ("Average, easy/hard/hard, 5 days", "average", ["easy", "hard", "hard"], 5, None),
    ("Advanced, all easy, 3 days", "advanced", ["easy"] * 3, 3, None),
    ("Advanced, all easy, 10 days", "advanced", ["easy"] * 3, 10, None),
    ("Average, reports high stress, 10 days", "average", ["easy", "hard", "easy"], 10, "high"),
]
LAMBDAS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def lambda_sweep():
    lines = ["## 2. Sensitivity to λ (how much the student cares about stress)", "",
             "Chosen action for each λ. λ = 1 is the default used everywhere else.", "",
             "| Scenario | " + " | ".join(f"λ={l:g}" for l in LAMBDAS) + " |",
             "|---|" + "---|" * len(LAMBDAS)]
    for name, ab, diffs, days, stress in SCENARIOS:
        r = infer(ab, diffs, days, stress)
        picks = []
        for lam in LAMBDAS:
            eu = expected_utilities(r["joint_rs"], days, lam)
            picks.append(max(eu, key=eu.get))
        lines.append(f"| {name} | " + " | ".join(picks) + " |")
    lines.append("")
    return lines


# -------------------------------------------------- 3. utility robustness ---
def utility_robustness(trials=500, spread=0.20, seed=1):
    rng = random.Random(seed)
    base = decide_mod.UTIL
    lines = ["## 3. How robust are the hand-crafted utilities?", "",
             f"Every value in utility.csv was multiplied by a random factor in "
             f"[{1 - spread:.1f}, {1 + spread:.1f}] ({trials} trials). The table shows how often the "
             "decision stayed the same and the margin between the best and second-best EU with the "
             "original values.", "",
             "| Scenario | Default action | EU margin to 2nd best | Same decision |",
             "|---|---|---|---|"]
    inf = {s[0]: infer(s[1], s[2], s[3], s[4]) for s in SCENARIOS}
    for name, _, _, days, _ in SCENARIOS:
        eu = expected_utilities(inf[name]["joint_rs"], days)
        ranked = sorted(eu.values(), reverse=True)
        default = max(eu, key=eu.get)
        same = 0
        for _ in range(trials):
            jitter = lambda d: {k: v * rng.uniform(1 - spread, 1 + spread) for k, v in d.items()}  # noqa: E731
            util = {"gain": jitter(base["gain"]), "cost": jitter(base["cost"]),
                    "urgency": jitter(base["urgency"]), "reasons": base["reasons"]}
            from model import days_to_state
            ds = days_to_state(days)
            eu2 = {a: sum(p * decide_mod.utility(r, s, a, ds, 1.0, util)
                          for (r, s), p in inf[name]["joint_rs"].items()) for a in ACTIONS}
            same += max(eu2, key=eu2.get) == default
        lines.append(f"| {name} | {default} | {ranked[0] - ranked[1]:.2f} | {same / trials:.0%} |")
    lines.append("")
    return lines


# ------------------------------------------------------- 4. value of quiz ---
def quiz_value(seeds):
    lines = ["## 4. Value of the practice-quiz check-in", "",
             "Brier score of the planner's final Pr(Mastery = high) against the simulated student's "
             "hidden mastery (0 = perfect, 0.25 = no better than always saying 50%). Same students "
             "and plans; the only difference is whether quiz results are entered.", "",
             "| Ability | With quizzes | Without quizzes | Mastered with / without |",
             "|---|---|---|---|"]
    for ability in ("struggling", "average", "advanced"):
        cfg = make_cfg(ability)
        w = [run_student(cfg, "planner", s, use_quiz=True) for s in range(seeds)]
        wo = [run_student(cfg, "planner", s, use_quiz=False) for s in range(seeds)]
        lines.append(f"| {ability} | {statistics.mean(r['brier'] for r in w):.3f} | "
                     f"{statistics.mean(r['brier'] for r in wo):.3f} | "
                     f"{statistics.mean(r['mastered'] for r in w):.2f} / "
                     f"{statistics.mean(r['mastered'] for r in wo):.2f} |")
    lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    md = ["# Experiments", "",
          f"Generated by `python experiments.py --seeds {args.seeds}`. Seeds are fixed, so "
          "re-running gives the same numbers.", ""]
    print("1. policies")
    lines, _ = compare_policies(args.seeds)
    md += lines
    print("2. lambda sweep")
    md += lambda_sweep()
    print("3. utility robustness")
    md += utility_robustness()
    print("4. quiz value")
    md += quiz_value(args.seeds)
    os.makedirs(os.path.join(HERE, "examples"), exist_ok=True)
    path = os.path.join(HERE, "examples", "experiments.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWrote {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
