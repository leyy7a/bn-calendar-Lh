"""
Bayesian Study Planner - command line entry point.

  python main.py selftest                     check the installation (30 seconds)
  python main.py demo                         run every simulated scenario (no account needed)
  python main.py setup                        answer a few questions -> writes student.yaml
  python main.py plan                         plan today from student.yaml -> output/study_plan.ics
  python main.py plan --google                ... and put it in your Google Calendar
  python main.py plan --days 7                plan a week (later days are projections)
  python main.py checkin                      enter practice-quiz results after studying
  python main.py simulate --config FILE       multi-day simulation for one settings file
  python main.py reset                        forget saved beliefs
"""

import argparse
import copy
import datetime as dt
import glob
import os
import sys
import warnings
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")  # pgmpy prints deprecation warnings we don't need

# Windows terminals may not use UTF-8; make printing emoji/accents safe everywhere.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import yaml  # noqa: E402

from calendar_backend import GoogleCalendarBackend, ICSBackend  # noqa: E402
from config import ConfigError, load_config, parse_blocked, resolve_timezone  # noqa: E402
from decide import ACTIONS, ACTION_LABEL  # noqa: E402
from materials import concept_volumes, page_count  # noqa: E402
from model import parameter_count  # noqa: E402
from planner import (catch_up, describe, hours_summary, load_json,  # noqa: E402
                     load_state, plan_day, roll_forward, save_json, save_state)
from simulate import simulate_days  # noqa: E402

STATE_DIR = os.path.join(HERE, "state")
BELIEFS = os.path.join(STATE_DIR, "beliefs.json")
LAST_PLAN = os.path.join(STATE_DIR, "last_plan.json")


def get_backend(args, cfg, ics_path):
    """Google Calendar if asked for and possible; otherwise an .ics file (never crashes)."""
    if getattr(args, "google", False):
        try:
            return GoogleCalendarBackend(cfg["timezone"],
                                         credentials=os.path.join(HERE, "credentials.json"),
                                         token=os.path.join(HERE, "token.json"))
        except ImportError:
            print("! Google libraries not installed: pip install google-api-python-client "
                  "google-auth-oauthlib")
        except FileNotFoundError:
            print("! credentials.json not found (see README: 'Google Calendar setup').")
        except Exception as e:  # noqa: BLE001 - any sign-in/network problem
            print(f"! Could not connect to Google Calendar ({type(e).__name__}: {e}).\n"
                  "  If this keeps happening, delete token.json and try again.")
        print("  Falling back to an .ics file.")
    return ICSBackend(ics_path, cfg["timezone"])


def print_events(events):
    for ev in events:
        if ev.get("all_day"):
            print(f"  {ev['date']}  (all day)     {ev['summary']}")
        else:
            print(f"  {ev['start']:%Y-%m-%d %H:%M}-{ev['end']:%H:%M}  {ev['summary']}")


# ------------------------------------------------------------------- plan ---
def cmd_plan(args):
    cfg = load_config(args.config)
    tz = ZoneInfo(cfg["timezone"])
    now = dt.datetime.now(tz)
    first = dt.date.fromisoformat(args.date) if args.date else now.date()
    backend = get_backend(args, cfg, os.path.join(HERE, "output", "study_plan.ics"))
    beliefs, as_of = load_state(BELIEFS)
    last = load_json(LAST_PLAN, None)
    beliefs, as_of, msgs, last = catch_up(cfg, beliefs, as_of, last, first)
    if msgs:
        print("Updating beliefs first:\n  " + "\n  ".join(msgs))
        save_state(BELIEFS, beliefs, as_of)
    if as_of is not None and first < as_of:
        print(f"Note: beliefs already include check-ins up to {as_of - dt.timedelta(days=1):%b %d}; "
              "planning an earlier day uses those newer beliefs.")
    week = []
    for i in range(max(args.days, 1)):
        date = first + dt.timedelta(days=i)
        decision, events, free = plan_day(cfg, date, backend, beliefs=copy.deepcopy(beliefs),
                                          now=now if date == now.date() else None,
                                          stress=args.stress, projected=i > 0)
        if decision is None:
            if i == 0:
                print("No upcoming exams after this date - nothing to plan.")
            break
        if i == 0:
            save_json(LAST_PLAN, {"date": date.isoformat(), "config": cfg["path"],
                                  "allocation": decision.allocation, "checked_in": False})
        if args.days == 1:
            print(f"\nPlan for {date:%A %B %d, %Y}  ({cfg['student']}),  "
                  f"free study time: {free:.1f} h\n")
            print(describe(decision))
            print("\nHours per concept:", hours_summary(decision))
            print("\nEvents:")
            print_events(events)
        week.append((date, decision, events))
        # Projection: assume this day's plan is followed (no quiz result yet) and
        # roll the beliefs forward one DBN step for the next day. Not saved.
        beliefs = roll_forward(cfg, beliefs, decision.allocation, {}, date)

    if args.days > 1 and week:
        print(f"\nPlan for {week[0][0]:%a %b %d} - {week[-1][0]:%a %b %d}  ({cfg['student']})")
        print("Day 1 is the real plan; later days are PROJECTED assuming you follow it,\n"
              "and change after each `checkin` + `plan`.\n")
        for date, decision, events in week:
            tag = "" if date == week[0][0] else "  (projected)"
            print(f"  {date:%a %b %d}  {decision.action:8s} {hours_summary(decision)}{tag}")
        print("\nEvents:")
        for _, _, events in week:
            print_events(events)
    if week:
        print(f"\nSaved to: {backend.save()}")


def cmd_selftest(args):
    """Quick check that everything is installed and working (for testers / TAs)."""
    import tempfile
    steps = []

    def step(name, fn):
        try:
            detail = fn()
            steps.append(True)
            print(f"  OK    {name}" + (f"  ({detail})" if detail else ""))
        except Exception as e:  # noqa: BLE001
            steps.append(False)
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")

    print("Self-test\n")
    step("Python version", lambda: sys.version.split()[0])

    def bn():
        from model import build_model
        build_model()  # runs check_model()
        n, full = parameter_count()
        return f"10 variables, {n} CPT entries vs {full} in the full joint"
    step("Bayes net builds and passes check_model()", bn)

    def query():
        from model import infer
        r = infer("struggling", ["easy", "hard", "hard"], 3)
        assert abs(sum(r["joint_rs"].values()) - 1) < 1e-6
        return "Pr(Readiness, Stress | e) sums to 1"
    step("BeliefPropagation query", query)

    def dbn():
        from dbn import update_mastery
        up, down = update_mastery(0.3, 2.5, "hard", "pass"), update_mastery(0.3, 2.5, "hard", "fail")
        assert up > 0.3 > down
        return f"quiz pass -> {up:.2f}, fail -> {down:.2f}"
    step("DBN mastery update", dbn)

    def utility():
        from decide import UTIL
        assert len(UTIL["gain"]) == 12 and len(UTIL["cost"]) == 8 and len(UTIL["urgency"]) == 3
        return "utility.csv loaded"
    step("Utility table", utility)

    def plan():
        cfg = load_config(os.path.join(HERE, "student.example.yaml"))
        path = os.path.join(tempfile.mkdtemp(), "selftest.ics")
        backend = ICSBackend(path, cfg["timezone"])
        decision, events, _ = plan_day(cfg, dt.date.today(), backend)
        backend.save()
        assert os.path.getsize(path) > 0
        return f"example plan -> {decision.action}, {len(events)} event(s) written to .ics"
    step("Plan + calendar file from student.example.yaml", plan)

    def pdfs():
        from materials import page_count
        n = page_count(os.path.join(HERE, "materials", "sample", "interaction_terms.pdf"))
        assert n
        return f"sample PDF has {n} pages"
    step("PDF reading", pdfs)

    def google():
        import googleapiclient  # noqa: F401
        has = os.path.exists(os.path.join(HERE, "credentials.json"))
        return "libraries installed; credentials.json " + ("found" if has else "not found (optional)")
    try:
        step("Google Calendar (optional)", google)
    finally:
        if not steps[-1]:
            steps[-1] = True  # optional: not a failure
            print("        -> optional; everything else works without it")

    print("\nAll good!" if all(steps) else "\nSome checks failed - see above.")


def cmd_reset(args):
    for f in (BELIEFS, LAST_PLAN):
        if os.path.exists(f):
            os.remove(f)
    print("Cleared saved beliefs and last plan (next plan starts from the full Bayes net).")


# ---------------------------------------------------------------- checkin ---
def cmd_checkin(args):
    cfg = load_config(args.config)
    last = load_json(LAST_PLAN, None)
    if not last:
        print("No plan found yet. Run `python main.py plan` first.")
        return
    day = dt.date.fromisoformat(last["date"])
    if last.get("checked_in"):
        print(f"The plan for {day:%b %d} has already been recorded. "
              "Run `python main.py plan` for the next day first.")
        return
    beliefs, as_of = load_state(BELIEFS)
    beliefs, as_of, msgs, _ = catch_up(cfg, beliefs, as_of, None, day)
    if msgs:
        print("\n".join(msgs))
    alloc = [tuple(a) for a in last["allocation"]]
    quiz = {}
    print(f"Check-in for {day:%A %b %d}")
    if not alloc:
        print("That was a rest day - updating beliefs without new quiz evidence.")
    for exam, concept, hours in alloc:
        ans = ask(f"Practice quiz on '{concept}' ({hours:g} h planned): pass / fail / skip",
                  "skip", ["pass", "fail", "skip"])
        if ans in ("pass", "fail"):
            quiz[(exam, concept)] = ans
    beliefs = roll_forward(cfg, beliefs, alloc, quiz, day)
    save_state(BELIEFS, beliefs, day + dt.timedelta(days=1))
    last["checked_in"] = True
    save_json(LAST_PLAN, last)
    print("\nUpdated Pr(Mastery = high):")
    for exam, b in beliefs.items():
        for c, p in b.items():
            print(f"  {exam:28s} {c:28s} {p:.2f}")
    print(f"\nNext: python main.py plan --date {day + dt.timedelta(days=1)}")


# ------------------------------------------------------------------ setup ---
def ask(prompt, default=None, choices=None, check=None):
    """Ask until the answer is valid. check(ans) returns the cleaned value or raises ValueError."""
    while True:
        d = f" [{default}]" if default else ""
        ans = input(f"{prompt}{d}: ").strip() or (default or "")
        if choices and ans not in choices:
            print(f"  please answer one of: {', '.join(choices)}")
            continue
        if check:
            try:
                return check(ans)
            except (ValueError, ConfigError) as e:
                print(f"  {e}")
                continue
        return ans


def _check_date(s):
    try:
        return dt.date.fromisoformat(s).isoformat()
    except ValueError:
        raise ValueError("please use the format YYYY-MM-DD, e.g. 2026-12-14")


def _check_time(s):
    try:
        h, m = s.split(":")
        return dt.time(int(h), int(m)).strftime("%H:%M")
    except ValueError:
        raise ValueError("please use 24-hour HH:MM, e.g. 09:00 or 23:30")


def _check_blocked(s):
    if s.lower() in ("done", "finish", "none", "no", "n"):
        return ""
    if s:
        days, bs, be, label = parse_blocked(s)
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        over = " (ends the next day)" if be < bs else ""
        print(f"    OK: {label} on {', '.join(names[d] for d in sorted(days))}, "
              f"{bs:%H:%M}-{be:%H:%M}{over}")
    return s


def _check_number(s):
    v = float(s)
    if v <= 0:
        raise ValueError("please enter a positive number")
    return v


def _find_pdfs(folder):
    """Look for PDFs in the folder as typed, then inside materials/."""
    for cand in (folder, os.path.join(HERE, folder), os.path.join(HERE, "materials", folder)):
        if os.path.isdir(cand):
            files = sorted(glob.glob(os.path.join(cand, "*.pdf")))
            if files:
                return cand, files
    return None, []


def cmd_setup(args):
    print("Bayesian Study Planner setup - press Enter to accept [defaults].\n")
    doc = {"student": ask("Your name", "Student"),
           "ability": ask("How do you usually do in this kind of course? "
                          "(struggling/average/advanced)", "average",
                          ["struggling", "average", "advanced"]),
           "stress": ask("How stressed are you right now? (low/high/unknown)", "unknown",
                         ["low", "high", "unknown"]),
           "lambda": ask("How much do you care about stress vs. grades? "
                         "(0.5 = grades first, 1 = balanced, 2 = stress first)", "1",
                         check=_check_number),
           "timezone": ask("Time zone (e.g. America/Vancouver, or just a city)",
                           "America/Vancouver", check=resolve_timezone),
           "exams": []}
    while True:
        exam = {"name": ask("\nExam name", "DATA310 Final"),
                "date": ask("Exam date (YYYY-MM-DD)", check=_check_date), "concepts": []}
        files = []
        while True:
            folder = ask("Folder with this exam's materials (one PDF per concept, "
                         "blank to type names)", "")
            if not folder:
                break
            found, files = _find_pdfs(folder)
            if files:
                print(f"  Found {len(files)} PDF(s) in {found}"
                      + (" - using the first 3" if len(files) > 3 else ""))
                files = files[:3]
                break
            print(f"  No PDFs found in '{folder}' (also checked materials/{folder}). "
                  "Try again, or press Enter to type concept names.")
        for i in range(3):
            if i < len(files):
                f = files[i]
                pages = page_count(f)
                name = ask(f"  Concept name for {os.path.basename(f)} ({pages} pages)",
                           os.path.splitext(os.path.basename(f))[0].replace("_", " ").title())
                c = {"name": name, "file": os.path.abspath(f)}
            else:
                c = {"name": ask(f"  Concept {i + 1} name")}
            c["difficulty"] = ask(f"  Is '{c['name']}' easy or hard for you?", "hard", ["easy", "hard"])
            exam["concepts"].append(c)
        doc["exams"].append(exam)
        if ask("Add another exam? (y/n)", "n", ["y", "n"]) == "n":
            break
    win = f"{ask('Earliest time you would study (HH:MM)', '09:00', check=_check_time)}-" \
          f"{ask('Latest time you would study (HH:MM, can be after midnight e.g. 01:00)', '22:00', check=_check_time)}"
    blocked = []
    print("Times you never study, in 24-hour time. Examples:\n"
          "  Mon,Wed 13:00-14:30 Class     Mon-Fri 15:00-17:00 Work     daily 00:30-01:00 Wind down")
    print("Press Enter (or type done) when finished.")
    while True:
        b = ask("  Blocked time", "", check=_check_blocked)
        if not b:
            break
        blocked.append(b)
    doc["availability"] = {"study_window": win, "blocked": blocked,
                           "max_block_hours": ask("Longest sitting before a break (hours)", "2.5",
                                                  check=_check_number),
                           "break_minutes": 15}
    path = args.output
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    load_config(path)  # validate
    print(f"\nSaved {path}. Next: python main.py plan --config {path}")


# --------------------------------------------------------------- simulate ---
def sim_table(rows):
    out = ["| Day | Days left | Action | Hours | Quiz | Pr(Mastery=high) after | True mastery |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        dl = ", ".join(str(v) for v in r["days_left"].values())
        bel = ", ".join(f"{c} {p:.2f}" for c, p in r["belief"].items())
        tru = ", ".join(f"{c} {v}" for c, v in r["truth"].items())
        out.append(f"| {r['date']:%a %b %d} | {dl} | **{r['action']}** | {r['hours']} | "
                   f"{r['quiz']} | {bel} | {tru} |")
    return "\n".join(out)


def cmd_simulate(args):
    cfg = load_config(args.config)
    start = dt.date.fromisoformat(args.start) if args.start else min(
        e["date"] for e in cfg["exams"]) - dt.timedelta(days=args.days)
    ics = os.path.join(HERE, "output", "simulation.ics")
    backend = ICSBackend(ics, cfg["timezone"])
    rows = simulate_days(cfg, start, backend, seed=args.seed)
    print(sim_table(rows))
    backend.save()
    print(f"\nAll simulated days written to {ics}")


# ------------------------------------------------------------------- demo ---
def cmd_demo(args):
    out_dir = os.path.join(HERE, "examples")
    os.makedirs(out_dir, exist_ok=True)
    md = ["# Demo results", "",
          "Generated by `python main.py demo`. Every scenario is planned for the same day "
          "(Mon Dec 7, 2026) so the only differences are the student inputs.", ""]
    bn, full = parameter_count()
    md += [f"Network size: 10 variables, {bn} CPT entries (the full joint table would need {full}).", ""]

    # 1. scenario comparison -------------------------------------------------
    rows, details = [], []
    for path in sorted(glob.glob(os.path.join(HERE, "scenarios", "*.yaml"))):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        cfg = load_config(path)
        day = dt.date.fromisoformat(str(raw["demo_today"]))
        backend = ICSBackend(os.path.join(out_dir, f"{name}.ics"), cfg["timezone"])
        decision, events, free = plan_day(cfg, day, backend)
        backend.save()
        diffs = "; ".join("/".join(c["difficulty"] for c in e["concepts"]) for e in cfg["exams"])
        eus = " / ".join(f"{decision.eu[a]:.2f}" for a in ACTIONS)
        rows.append(f"| {name} | {cfg['ability']} | {diffs} | {cfg['stress'] or 'inferred'} | "
                    f"{', '.join(str(i['days_left']) for i in decision.per_exam.values())} | "
                    f"{free:.1f} | {eus} | **{decision.action}** | {hours_summary(decision)} |")
        details += [f"### {name}", "", raw.get("description", ""), "", "```", describe(decision),
                    "", "Events:"]
        for ev in events:
            details.append(f"  {ev['date']} all day  {ev['summary']}" if ev.get("all_day") else
                           f"  {ev['start']:%H:%M}-{ev['end']:%H:%M}  {ev['summary']}")
        details += ["```", ""]
        print(f"{name:20s} -> {decision.action:8s} {hours_summary(decision)}")

    md += ["## 1. Scenario comparison", "",
           "EU columns are intense / focused / light / rest. Difficulty is listed in concept order.",
           "",
           "| Scenario | Ability | Difficulty | Stress | Days left | Free h | EU (I/F/L/R) | Action | Hours |",
           "|---|---|---|---|---|---|---|---|---|"] + rows + [""]

    # 2. difficulty sweep: same student, same day, only difficulty changes ----
    md += ["## 2. Same student, only concept difficulty changes", "",
           "Stress is inferred. Nothing else changes between rows of a table.", ""]
    day = dt.date(2026, 12, 7)
    for ability, days in (("average", 10), ("struggling", 5)):
        base = load_config(os.path.join(HERE, "scenarios", "average_student.yaml"))
        base["ability"] = ability
        base["exams"][0]["date"] = day + dt.timedelta(days=days)
        md += [f"**{ability.title()} student, exam in {days} days**", "",
               "| Difficulties | Pr(Readiness=low) | EU (I/F/L/R) | Action |", "|---|---|---|---|"]
        for diffs in (["easy"] * 3, ["easy", "hard", "easy"], ["easy", "hard", "hard"], ["hard"] * 3):
            for c, d in zip(base["exams"][0]["concepts"], diffs):
                c["difficulty"] = d
            dec, _, _ = plan_day(base, day, ICSBackend(os.devnull, base["timezone"]), write=False)
            info = next(iter(dec.per_exam.values()))
            plow = sum(p for (r, _), p in info["inference"]["joint_rs"].items() if r == "low")
            md.append(f"| {'/'.join(diffs)} | {plow:.2f} | "
                      f"{' / '.join(f'{dec.eu[a]:.2f}' for a in ACTIONS)} | **{dec.action}** |")
            print(f"sweep {ability:10s} {days:2d}d {'/'.join(diffs):16s} -> {dec.action}")
        md.append("")

    # 3. multi-day simulations ----------------------------------------------
    md += ["## 3. Multi-day simulation (DBN roll-forward with practice quizzes)", "",
           "Each student starts 10 days before the exam. Every evening they take a practice quiz "
           "on what they studied; the result updates Pr(Mastery) and the next day is re-planned. "
           "'True mastery' is the simulated student's hidden state (the planner never sees it).", ""]
    for name in ("struggling_student", "advanced_student"):
        cfg = load_config(os.path.join(HERE, "scenarios", f"{name}.yaml"))
        start = dt.date(2026, 12, 7)
        cfg["exams"][0]["date"] = start + dt.timedelta(days=10)
        backend = ICSBackend(os.path.join(out_dir, f"{name}_10_days.ics"), cfg["timezone"])
        sim = simulate_days(cfg, start, backend, seed=args.seed)
        backend.save()
        md += [f"### {name} ({cfg['ability']}; difficulties "
               f"{'/'.join(c['difficulty'] for c in cfg['exams'][0]['concepts'])})", "",
               sim_table(sim), ""]
        print(f"simulated {name}: " + " ".join(r["action"][0].upper() for r in sim))

    md += ["## 4. Scenario details", ""] + details
    path = os.path.join(out_dir, "demo_results.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nFull results: {path}\nCalendar files: {out_dir}/*.ics")


def main():
    p = argparse.ArgumentParser(description="Bayesian Study Planner")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run all scenarios (no account needed)")
    d.add_argument("--seed", type=int, default=7)

    pl = sub.add_parser("plan", help="plan one day")
    pl.add_argument("--config", default=os.path.join(HERE, "student.yaml"))
    pl.add_argument("--date", help="YYYY-MM-DD (default: today)")
    pl.add_argument("--stress", choices=["low", "high"], help="how stressed you feel today")
    pl.add_argument("--google", action="store_true", help="write to Google Calendar")
    pl.add_argument("--days", type=int, default=1,
                    help="plan this many days (day 1 real, the rest projected)")

    ci = sub.add_parser("checkin", help="enter quiz results after studying")
    ci.add_argument("--config", default=os.path.join(HERE, "student.yaml"))

    su = sub.add_parser("setup", help="create student.yaml interactively")
    su.add_argument("--output", default=os.path.join(HERE, "student.yaml"))

    sub.add_parser("reset", help="forget saved beliefs (start fresh)")
    sub.add_parser("selftest", help="check that everything is installed and working")

    si = sub.add_parser("simulate", help="multi-day simulation for one settings file")
    si.add_argument("--config", required=True)
    si.add_argument("--start", help="YYYY-MM-DD (default: --days before the first exam)")
    si.add_argument("--days", type=int, default=10)
    si.add_argument("--seed", type=int, default=7)

    args = p.parse_args()
    try:
        {"demo": cmd_demo, "plan": cmd_plan, "checkin": cmd_checkin,
         "setup": cmd_setup, "simulate": cmd_simulate, "reset": cmd_reset,
         "selftest": cmd_selftest}[args.cmd](args)
    except ConfigError as e:
        print(f"Settings problem: {e}")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        if "student.yaml" in str(e):
            print("Run `python main.py setup`, or copy student.example.yaml to student.yaml.")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "HttpError":  # Google API refused a request
            print(f"Google Calendar error: {e}\nSome events may not have been written. Re-run the same "
                  "command (it replaces its own events), or run without --google.")
            sys.exit(1)
        raise


if __name__ == "__main__":
    main()
