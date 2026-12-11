# Bayesian Study Planner (bn-calendar)

**Leyla Huseynova** — Learning Analytics course project, Option 3 (Bayesian Calendar, 1-person option)

Give the planner your upcoming exams, the material for each concept, and the hours you never study.
Each day it:

1. **infers** how ready and how stressed you probably are, using a hand-built Bayesian network;
2. **decides** what to do today by maximum expected utility: an intense 5 h block, a focused 2.5 h
   session on your weakest concept, a light 1 h review, or a rest day;
3. **splits** the chosen hours across concepts, giving more time to the ones you most likely haven't mastered;
4. **writes** the sessions to Google Calendar (or an `.ics` file), only inside your free time;
5. **updates** its beliefs from a short practice quiz after each session and re-plans the next day.

---

## Quick start (no account or credentials needed)

Requires Python 3.10+ (tested on 3.13 Linux and 3.14 Windows).

```bash
pip install -r requirements.txt
python main.py selftest      # 30-second check that everything works
python -m pytest             # 111 automated tests (about 10 seconds), see Tests below
python main.py demo          # all student scenarios
python experiments.py        # experiments for the report (about 2 minutes)
```

---

## Project status

| Feature from the original plan | Status | Shown by |
|---|---|---|
| Bayes net with 3+ concepts, hand-crafted CPTs | ✅ Done | `model.py`, `tests/test_model.py`, "How it works" tab |
| Built-in inference algorithm | ✅ Done (pgmpy `BeliefPropagation`, cross-checked with `VariableElimination`) | `tests/test_model.py` |
| 3+ actions (intense / focused / light / rest) | ✅ Done (4 actions) | `decide.py`, `tests/test_decide.py` |
| Utility balancing exam success vs. stress, MEU choice | ✅ Done | `utility.csv`, `decide.py`, What-if explorer |
| Calendar API integration | ✅ Done (Google Calendar + `.ics` fallback) | `calendar_backend.py`, `tests/test_calendar.py` (mocked API) |
| Different student scenarios | ✅ Done (7 scenarios + simulations) | `scenarios/`, `examples/demo_results.md`, `examples/experiments.md` |
| Updating from new evidence (practice quizzes) | ✅ Done (2-stage DBN) | `dbn.py`, `tests/test_dbn.py`, check-in in the app |
| Learning CPTs from real student data | ❌ Not done (no data available) | see Known issues |

**Bug status:** all 111 tests pass (`examples/test_results.txt`). Bugs found while testing on Windows
(UTF-8 file writes, city time zones, study window past midnight, `Mon-Sun` day ranges, `finish` in setup,
expired Google sign-in, stale beliefs after a skipped check-in) are fixed, and most have a regression test.
Remaining limitations are listed under **Known issues and limitations** below.

`demo` runs every student scenario in `scenarios/` and writes:
- `examples/demo_results.md`: all result tables (scenario comparison, difficulty sweeps, 10-day simulations)
- `examples/*.ics`: the calendar each scenario produced (import into any calendar app to view)

Saved copies of these outputs are already committed in `examples/`, so you can see the results without running anything.

### Web app (recommended for trying it out)

```bash
pip install -r requirements.txt
streamlit run app.py
```

A page opens in your browser (http://localhost:8501) with three tabs:
- **My plan:** enter yourself, your exams (with optional PDF upload per concept) and your free hours; get the
  plan with charts of the expected utilities and the Bayes-net probabilities; download the `.ics` file or add it to
  Google Calendar; then do the practice-quiz check-in and watch the next day re-plan.
- **What-if explorer:** change ability, difficulty, days left, stress and λ, and see the posterior and expected
  utilities update live (plus every difficulty combination for the same student).
- **How it works:** the network, the CPTs and the full utility table.

The app runs locally and uses the same code as the command line. Its check-in history lives in the browser session
(reset with the button); the command line keeps its own history in `state/`.

### All commands

| Command | What it does |
|---|---|
| `python main.py selftest` | Check the installation |
| `python main.py demo` | Run all scenarios + simulations (no account needed) |
| `python main.py setup` | Answer a few questions → creates `student.yaml` |
| `python main.py plan` | Plan today from `student.yaml` → `output/study_plan.ics` |
| `python main.py plan --google` | Same, but put the events in your Google Calendar |
| `python main.py plan --days 7` | Plan a week: day 1 is the real plan, later days are **projections** (assumes you follow the plan; they change after each check-in) |
| `python main.py plan --date 2026-12-08 --stress high` | Plan a specific day / tell it how stressed you feel |
| `python main.py checkin` | After studying: enter practice-quiz results (pass/fail/skip) |
| `python main.py simulate --config scenarios/struggling_student.yaml` | Multi-day simulation for one student |
| `python main.py reset` | Forget saved beliefs and start fresh |

To try `plan` without running setup: `cp student.example.yaml student.yaml` (Windows: `copy`).
The example's exam dates are relative to today (`"+4"` = in 4 days), so it always has upcoming exams.

### Testing it yourself (TAs and classmates)

Everything except Google Calendar works without an account:

```bash
pip install -r requirements.txt
python main.py selftest
python main.py demo                                        # compare students
python main.py plan --config student.example.yaml --days 7 # a week for the example student
python main.py checkin --config student.example.yaml       # pretend you studied: pass/fail
python main.py plan --config student.example.yaml          # re-planned with your answers
python main.py setup                                       # make your own student.yaml
```

Plans are written to `output/study_plan.ics`; double-click it (or import it into Google/Outlook/Apple Calendar) to see the events.
To use Google Calendar directly, create your own `credentials.json` (steps below) - credentials are personal and are not shared in this repo.

### Google Calendar setup (optional)

1. Go to <https://console.cloud.google.com/>, create a project, and enable the **Google Calendar API**.
2. Under **APIs & Services → OAuth consent screen**, choose *External*, fill in the app name and
   your email, and add your Gmail address as a **test user**.
3. Under **Credentials → Create credentials → OAuth client ID**, choose *Desktop app*, then download
   the JSON file and save it as `credentials.json` in this folder.
4. Install the libraries: `pip install google-api-python-client google-auth-oauthlib`
5. Run `python main.py plan --google`. A browser window opens once to sign in; a `token.json` is then saved.

What the planner does in your calendar:
- **Reads** your existing timed events and never schedules over them.
- **Deletes only the study blocks it created itself** (tagged with a private property). Re-planning the same day therefore replaces the old plan instead of double-booking; your own events are never changed.
- **Adds** the new study blocks (colour-coded by action) or an all-day "Rest day" marker that does not block your time.

If `credentials.json` or the libraries are missing, it says so and writes an `.ics` file instead.
`credentials.json` and `token.json` are in `.gitignore` and must never be committed.

---

## How it works

### 1. Bayesian network (`model.py`): 10 variables, built with pgmpy

```
Ability ──────┬────────────────┬────────────────┐
              ▼                ▼                ▼
Difficulty_1 → Mastery_1   Difficulty_2 → Mastery_2   Difficulty_3 → Mastery_3
              └────────────────┼────────────────┘
                               ▼
                           Readiness        DaysLeft
                               └───────┬───────┘
                                       ▼
                                    Stress
```

| Variable | Values | Type | Where it comes from |
|---|---|---|---|
| Ability | struggling / average / advanced | observed | student's self-report |
| Difficulty_1..3 | easy / hard | observed | student's rating of each concept's material |
| DaysLeft | few (≤3) / some (4–7) / many (≥8) | observed | computed from the exam date |
| Mastery_1..3 | low / high | **hidden** | inferred |
| Readiness | low / medium / high | **hidden** | inferred |
| Stress | low / high | hidden, *or* observed | inferred, unless the student reports it |

The edges follow causal order: ability and difficulty cause mastery, mastery causes readiness, and readiness plus
time pressure cause stress. The network has **90 CPT entries**, compared with **3,456** for the full joint distribution.

**CPTs** (all hand-crafted; no 0s or 1s):

*Pr(Mastery_i = high | Difficulty_i, Ability)*

| | struggling | average | advanced |
|---|---|---|---|
| easy | 0.45 | 0.70 | 0.90 |
| hard | 0.10 | 0.35 | 0.65 |

Ability raises mastery at every level, and a hard concept lowers it by about 0.3. Even an advanced student may not have mastered a hard concept yet (0.35), and even a struggling student may already know an easy one (0.45).

*Pr(Readiness | k = number of concepts mastered)*. The table is the same for every concept, so only the count k matters.

| k | low | medium | high |
|---|---|---|---|
| 0 | 0.85 | 0.13 | 0.02 |
| 1 | 0.55 | 0.38 | 0.07 |
| 2 | 0.12 | 0.55 | 0.33 |
| 3 | 0.03 | 0.22 | 0.75 |

*Pr(Stress = high | Readiness, DaysLeft)*

| Readiness | few | some | many |
|---|---|---|---|
| low | 0.90 | 0.70 | 0.40 |
| medium | 0.65 | 0.40 | 0.20 |
| high | 0.30 | 0.15 | 0.08 |

Stress rises as the exam approaches and falls as readiness grows. (low, few) is the "last-minute cramming" state.

Priors used only when a variable is not observed: Ability 0.30 / 0.45 / 0.25; Difficulty and DaysLeft uniform.

### 2. Inference task

- **Type:** belief update, Pr(X | e). This is not MPE. All evidence is upstream of the query variables, so this is *prediction*.
- **Decision query:** **Pr(Readiness, Stress | Ability, Difficulty_1..3, DaysLeft)**. If the student reports their stress, Stress becomes evidence and the query is Pr(Readiness | e).
- **Allocation query:** **Pr(Mastery_i | same evidence)** for i = 1..3.
- **Algorithm:** pgmpy's built-in `BeliefPropagation` (junction-tree / clique inference), as in the course slides. `check_model()` validates every CPT.

### 3. Actions

| Action | Hours | Calendar result |
|---|---|---|
| intense | 5 | Mandatory 5 h of study, split across concepts |
| focused | 2.5 | 2.5 h on the single weakest concept |
| light | 1 | 1 h review of the weakest concept |
| rest | 0 | No study; all-day "Rest day" marker |

### 4. Utility function (`utility.csv`, stored separately as in the EU lecture)

```
U(Readiness, Stress, Action | DaysLeft) = urgency(DaysLeft) · Gain(Readiness, Action) − λ · StressCost(Stress, Action)
```

- **Gain** measures how much the action helps exam success at each readiness level.
- **StressCost** measures how much stress the action adds; a negative value means it relieves stress (rest).
- **urgency** = 1.0 / 0.7 / 0.45 for few / some / many days left. Today's study counts less when there is time to catch up later.
- **λ** is the student's own weight on stress vs. grades (default 1; set it in `student.yaml` or during `setup`).

Both Gain and StressCost depend on the query variables (Readiness, Stress). Each value has a one-line reason
in `utility.csv`. The resulting U stays within [−10, +10].

### 5. Expected utility and the MEU decision (`decide.py`)

```
EU(a) = Σ_{r,s} Pr(Readiness=r, Stress=s | e) · U(r, s, a)
```

The planner computes EU for all four actions and takes the highest **feasible** one. An action is infeasible if its hours
don't fit into today's free time (see `busy_day`).

**Several exams:** if another exam is within 3 days of the nearest one, both compete for today's time. EU is
combined with weights ∝ 1/days-left, so the nearer exam counts more. Exams further away are ignored until they become the nearest.

**Splitting hours:** concept weight = exam weight × Pr(Mastery = low) × volume. Volume compares each PDF's page count
with the median of that exam's materials (clipped to 0.67–1.5), so a 60-page deck next to 40- and 24-page decks gets
1.5 / 1.0 / 0.67. Focused and light sessions go to the single weakest concept; intense days are split in whole hours.

### 6. Scheduling (`scheduler.py`)

Sessions are kept in one unbroken sitting where a free gap fits them (e.g. 16:00–18:30 rather than 11:00–13:00 +
16:00–16:30 around a class); only if that's impossible are they spread over smaller gaps. Study is placed only inside the study window (e.g. 09:00–22:00, so sleep hours are never used), around blocked
times (classes, meals, work) and existing calendar events. A sitting is never longer than `max_block_hours`, and
a break goes between sittings. When planning today, nothing is scheduled in the past.

### 7. Day-to-day updates: 2-stage dynamic Bayes net (`dbn.py`)

Each concept has a small 2-stage DBN, using the first-order Markov and stationarity assumptions:

```
Mastery_prev ─► Mastery_now ─► Quiz          Study = none / some (<2 h) / lots (≥2 h)
Study ────────┘
Difficulty ───┘
```

- Transition function: Pr(Mastery_now | Mastery_prev, Study, Difficulty). Studying moves "low" toward "high", and more slowly for hard material. A day without study allows a little forgetting.
- Observation function: Pr(Quiz = pass | Mastery) = 0.85 if mastered, 0.20 if not.

**Skipped check-ins:** if you plan a later day without checking in, the planner assumes you followed the last plan
(no quiz evidence), and any day with no plan at all counts as no study. Beliefs are stored with the date they describe,
so planning the same day twice never applies an update twice.

After `checkin`, the marginal Pr(Mastery_now) is entered as the prior of Mastery for the next day.
This is the roll-up procedure from the DBN lecture. That day's Bayes net uses these priors in place of the Ability/Difficulty CPT, because their effect is already included.

---

## Tests

```bash
pip install -r requirements.txt
python -m pytest            # 111 tests, about 10 seconds
python -m pytest -v         # list every test
```

No Google account, internet or real course material is needed: tests use small settings
dicts built in `conftest.py` and a fixed date (Mon Dec 7, 2026), so results never depend on today's date.
The last full run is saved in `examples/test_results.txt`.

### Testing criteria

A test passes when its `assert` holds. Three kinds of checks are used:

| Kind | Meaning | Example |
|---|---|---|
| **Exact** | Output equals a value worked out by hand from the CPTs or the utility table | Pr(Readiness = high) for an advanced student = Σₖ Binomial(3, 0.9) · Pr(high \| k) |
| **Behaviour** | Output moves in the direction the model is designed for | More days left → lower Pr(Stress = high) |
| **Rule** | A hard rule is never broken | No study block overlaps a blocked time |

### Test cases

| File | Feature (original plan) | # | What is checked |
|---|---|---|---|
| `test_model.py` | Bayes net + CPTs | 15 | 10 variables, `check_model()`, 90 vs 3,456 parameters, every CPT column sums to 1 with no 0s or 1s, DaysLeft boundaries, posterior sums to 1, Mastery = CPT row when parents observed, **BeliefPropagation = VariableElimination** on 3 cases, one hand-computed readiness value, ability / difficulty / days-left monotonicity, stress as evidence (incl. diagnostic reasoning), DBN priors replace Ability/Difficulty |
| `test_dbn.py` | Day-to-day updates (DBN) | 10 | Hours → none/some/lots, transition model valid, prediction step and quiz update equal hand calculation with Bayes' rule, pass > no quiz > fail, more study helps more, hard concepts improve slower, a rest day forgets a little, `skip` ignored, priors of 0 or 1 don't crash |
| `test_decide.py` | Actions, utility, EU / MEU | 15 | utility.csv has all 23 values with reasons, U within [−10, 10], U and EU by hand, **expected action for 5 scenarios**, MEU = highest EU, infeasible action skipped (busy day), no free time → rest, higher λ never adds study, hours split exactly, weakest concept first, whole-hour split, exam grouping within 3 days, nearer exam weighted more |
| `test_scheduler.py` | Scheduling | 12 | Free window, blocked times only on their days, **window past midnight** (regression), overnight blocks, busy calendar events avoided, nothing in the past, max sitting + breaks, no overlaps, never inside blocked time, unbroken sittings preferred, "doesn't fit" reported, capacity counts breaks |
| `test_config.py` | Settings file | 11 | Day specs incl. **Mon-Sun** and Fri-Mon (regression), bad day names, blocked-time format errors, **city time zones like "vancouver"** (regression), relative/invalid dates, exactly 3 concepts, invalid ability/stress, example file loads |
| `test_planner.py` | Calendar integration, end to end | 11 | Scheduled hours = planned hours, events avoid lunch and lecture, rest day = 1 all-day event, re-planning replaces events (no double-booking), nothing after the last exam, **.ics with emoji written and read back** (Windows UTF-8 regression), quiz result changes beliefs, failed concept targeted next day, **skipped check-in** handled (regression), catch-up never applied twice, unplanned days forget a little |
| `test_calendar.py` | Google Calendar API | 3 | With a fake API: busy time ignores all-day, "free" and the planner's own events; only planner-tagged events are deleted; inserted events are tagged and rest days don't block time |
| `test_simulation.py` | Student scenarios | 4 | Same seed → same result, one row per day, struggling students study more than advanced ones (5 seeds), final beliefs predict hidden mastery better than chance (Brier < 0.25 over 20 students) |

Tests marked **regression** cover bugs found while testing on Windows, so they can't come back unnoticed.

### Data used

- Settings: `tests/conftest.py` (`BASE`), `student.example.yaml` and `scenarios/*.yaml`.
- Parameters under test: the CPTs in `model.py` and `dbn.py` and the utilities in `utility.csv`.
- Simulated students: generated from fixed random seeds (`simulate.py`, `experiments.py`).
- No real student data is used.

---

## Results summary

Full tables are in `examples/demo_results.md`. All scenarios are planned for the same day (Mon Dec 7, 2026).

| Scenario | Inputs | Action |
|---|---|---|
| struggling_student | struggling, easy/hard/hard, 3 days | **intense** 5 h (Interaction Terms 2 h, Model Diagnostics 2 h, Simple Linear Regression 1 h) |
| busy_day | same student, but a work shift leaves 3.5 h free | **focused** (intense has the highest EU but doesn't fit) |
| average_student | average, easy/hard/easy, 6 days | **focused** 2.5 h on Interaction Terms |
| two_exams | DATA310 in 4 days + Architecture in 6 | **focused** on the weakest concept across both exams |
| advanced_exam_soon | advanced, all easy, 3 days | **light** 1 h on Interaction Terms (largest material) |
| advanced_student | advanced, all easy, 10 days | **rest** |
| stressed_student | average, reports high stress, 10 days | **rest** |

**Only concept difficulty changes** (average student, 10 days out): easy/easy/easy → rest, easy/hard/easy → rest,
easy/hard/hard → light, hard/hard/hard → focused. For a struggling student 5 days out: focused → focused → intense → intense.

**10-day simulations:** the struggling student studies almost every day: focused sessions on whichever concept the
quizzes show is weakest, easing to light reviews as quizzes start passing. The advanced student rests for the first few
days, then does light reviews as the exam approaches.

---

## Files

| File | Purpose |
|---|---|
| `model.py` | Bayes net structure, CPTs, inference queries |
| `dbn.py` | 2-stage DBN for day-to-day mastery updates |
| `utility.csv` | Utility components with reasons |
| `decide.py` | Expected utility, MEU, multi-exam weighting, hour split |
| `scheduler.py` | Free time, blocked hours, packing sessions into the day |
| `calendar_backend.py` | `.ics` and Google Calendar backends |
| `planner.py` | Connects inference → decision → calendar; stores beliefs |
| `simulate.py` | Simulated students (hidden true mastery, sampled quizzes) |
| `materials.py` | PDF page counts; generates the placeholder PDFs |
| `config.py` | Loads and validates `student.yaml` |
| `main.py` | Command-line interface |
| `app.py`, `ui_style.py` | Web app (Streamlit) and its styling |
| `experiments.py` | Experiments for the report: planner vs. fixed habits, λ sweep, utility robustness, value of quizzes |
| `tests/` | 111 pytest tests (test plan and criteria: see **Tests** above) |
| `scenarios/` | Student scenarios used in the demo |
| `materials/sample/` | Placeholder PDFs (no real course material is included) |
| `examples/` | Saved outputs: `demo_results.md`, `experiments.md`, `test_results.txt`, `.ics` files |

**How the files map to the original plan** (starter repo layout → final file):

| Original plan | Final file(s) |
|---|---|
| `src/bayes_net.py` (network + CPTs) | `model.py`, plus `dbn.py` for day-to-day updates |
| `src/decision.py` (actions + utility) | `decide.py`, `utility.csv` |
| `src/calendar_api.py` | `calendar_backend.py`, `scheduler.py` |
| `src/scenarios.py` | `scenarios/*.yaml`, `simulate.py`, `experiments.py` |
| `src/main.py` | `main.py` (CLI), `app.py` (web app), `planner.py` (glue) |
| `docs/model.md` | the "How it works" section of this README |

The files were moved out of `src/` into the top folder so that `python main.py` and
`streamlit run app.py` work without extra setup.

---

## Known issues and limitations

- **CPTs and utilities are hand-crafted guesses**, not learned from data. Several decisions are close calls (e.g. intense 4.53 vs. focused 3.96), so small changes to the numbers can flip them.
- **Week view is a projection.** `--days 7` rolls the DBN forward assuming each day's plan is followed with no quiz evidence; only day 1 is a real decision. Nothing is scheduled on an exam's own day.
- **One decision per day (myopic).** The planner doesn't plan a whole sequence of days (that would need dynamic programming). It re-plans daily with new evidence instead.
- **Exactly 3 concepts per exam.** This keeps the network at 10 variables. The setup wizard uses only the first 3 PDFs in a folder.
- **Page count is a crude measure of workload,** and difficulty is self-rated. Neither reads the material's content.
- **Ability and stress are self-reported,** so they are subjective.
- **Beliefs are stored in one `state/` folder.** Switching between settings files without `python main.py reset` mixes them.
- **Unbroken sittings can leave short gaps unused** (e.g. a 2 h morning gap before a class) when a longer gap later fits the whole session.
- **Google mode ignores all-day events** when finding busy time.
- **The `checkin` assumes you studied what was planned.** It doesn't ask how many hours you actually studied; a skipped check-in is treated the same way.
- **Google sign-in expires after 7 days** for apps in Google's "Testing" mode. The planner then opens the browser to sign in again.
- The Google Calendar path was tested against a mocked API locally. Real use requires your own OAuth credentials.