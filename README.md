# Bayesian Study Planner (bn-calendar)

Leyla Huseynova, Learning Analytics project (Option 3: Bayesian Calendar, 1-person option)

The project contains 4 outcomes: intense 5-hour day, a focused 2.5-hour session on your weakest topic,
a light 1-hour review, or a rest day.

## Running it
```bash
pip install -r requirements.txt
python main.py selftest     # quick check that everything installed
python -m pytest            # run all 111 tests
python main.py demo         # run every student scenario
python experiments.py       # the experiments from my report
streamlit run app.py        # the web app, opens in your browser

The demo and experiments save their results in `examples/`, so you can also just read those files.
To try out the project:

```bash
python main.py plan --config student.example.yaml --days 7   # a week of study
python main.py checkin --config student.example.yaml         # enter quiz results (pass/fail/skip)
python main.py plan --config student.example.yaml            # the plan changes based on your answers
```
The plan is saved as `output/study_plan.ics`. You can open that file in any calendar app.
To make your own settings file, run `python main.py setup` and answer the questions.

### Setting up Google Calendar (optional)

1. In the Google Cloud Console, create a project and turn on the Google Calendar API.
2. Set up the OAuth consent screen as "External" and add your Gmail as a test user.
3. Create an OAuth client ID of type "Desktop app", download it, and save it as `credentials.json` in this folder.
4. Run `pip install google-api-python-client google-auth-oauthlib`.
5. Run `python main.py plan --google`. A browser window asks you to sign in once.

The planner works around the events already in your calendar, and it only ever deletes study blocks
it created itself, so re-planning a day never double-books and never touches your own events.
`credentials.json` and `token.json` are personal information and therefore I didn't include them.

## Project status
Everything from my original plan is done.
I also added a web app with a "what if" tab for trying different students.
The one thing I didn't do is learn the probabilities from real student data, because I didn't have any.

**Bugs:** all 111 tests pass. While testing on my Windows laptop I found and fixed these bugs:
files crashing on emoji (encoding), typing a city like "vancouver" as the time zone, a study window
ending after midnight, "Mon-Sun" only counting Monday, "finish" not ending a list in setup, the Google
sign-in expiring after 7 days, and old beliefs being used after a skipped check-in. Limitations are losted at the end.

## Files

| File | What it does |
|---|---|
| `model.py` | The Bayesian network and its probability tables |
| `dbn.py` | Updates each topic's mastery from day to day |
| `utility.csv`, `decide.py` | The utility values and choosing the best action |
| `scheduler.py` | Finds free time and fits study sessions into it |
| `calendar_backend.py` | Writes to Google Calendar or an `.ics` file |
| `planner.py` | Connects the pieces together |
| `config.py`, `materials.py` | Reads the settings file and the PDF page counts |
| `main.py`, `app.py`, `ui_style.py` | Command line and web app |
| `simulate.py`, `experiments.py` | Simulated students and the report's experiments |
| `scenarios/` | The 7 student scenarios |
| `tests/` | All the tests |
| `examples/` | Saved results: demo, experiments, test run, calendar files |
| `materials/sample/` | Placeholder PDFs (no real course material) |

In my first plan the code lived in `src/` (`bayes_net.py`, `decision.py`, `calendar_api.py`, `scenarios.py`).
As the project grew these became `model.py` + `dbn.py`, `decide.py`, `calendar_backend.py` + `scheduler.py`,
and `scenarios/` + `simulate.py`. I moved everything to the top folder so the commands work without extra setup.

## How it works

The student tells it their Ability (struggling / average / advanced), how hard each topic is (easy / hard),
and the exam date, which becomes DaysLeft (3 or fewer, 4 to 7, or 8+). Mastery and Readiness are hidden and
get inferred. Stress is inferred too, unless the student says how stressed they are.

The arrows follow cause and effect: ability and difficulty affect whether you've mastered a topic, the
topics together make up your readiness, and readiness plus time pressure affect stress.
The network needs 90 numbers, compared with 3,456 for a full joint table.

I chose all the probabilities by hand and avoided 0s and 1s:

Chance of having mastered a topic:

| | struggling | average | advanced |
|---|---|---|---|
| easy | 0.45 | 0.70 | 0.90 |
| hard | 0.10 | 0.35 | 0.65 |

Readiness, based on how many of the 3 topics are mastered:

| topics mastered | low | medium | high |
|---|---|---|---|
| 0 | 0.85 | 0.13 | 0.02 |
| 1 | 0.55 | 0.38 | 0.07 |
| 2 | 0.12 | 0.55 | 0.33 |
| 3 | 0.03 | 0.22 | 0.75 |

Chance of being stressed:

| readiness | 3 days or fewer | 4 to 7 days | 8+ days |
|---|---|---|---|
| low | 0.90 | 0.70 | 0.40 |
| medium | 0.65 | 0.40 | 0.20 |
| high | 0.30 | 0.15 | 0.08 |

The planner asks the network for Pr(Readiness, Stress | what the student told it) to make the decision, and for
Pr(Mastery) of each topic to decide which topic gets the time. It uses pgmpy's `BeliefPropagation`.

### Choosing what to do
Each action gets a utility:
```
U = urgency(DaysLeft) × Gain(Readiness, action) − λ × StressCost(Stress, action)
EU(action) = sum over readiness and stress of  Pr(readiness, stress) × U
```

Gain is how much the action helps your grade, StressCost is how much stress it adds (rest has a negative
cost, because it relieves stress), and urgency makes today count more when the exam is close
(1.0 / 0.7 / 0.45). λ is how much the student cares about stress compared to grades, 1 by default.
All the values and a reason for each one are in `utility.csv`.

The planner picks the action with the highest expected utility that fits in today's free time.
If two exams are within 3 days of each other, both count, and the nearer one matters more.
Study hours go to the topics you're least likely to know, with a bit more time for topics with more pages.

### Scheduling

Sessions only go inside your study hours, never over classes, meals or existing calendar events, and
never in the past. A sitting is never longer than your maximum, with a break in between, and the planner
tries to keep a session in one piece instead of splitting it around a class.

### Updating each day

Each topic has a small dynamic Bayes net: yesterday's mastery plus how much you studied gives today's
mastery, and the practice quiz is a noisy sign of it (you pass 85% of the time if you know it, 20% if you
don't). After the check-in, the new mastery becomes the starting point for the next day. If you skip a
check-in, it assumes you followed the plan, and a day with no plan counts as no studying.

## Tests

Run `python -m pytest` (add `-v` to see each test). The tests don't need a Google account or the internet,
and they use a fixed date so they give the same result any day. My last run is in `examples/test_results.txt`.

A test passes if its check holds. I used three kinds of checks:

- **Exact:** the answer matches a number I worked out by hand, e.g. a readiness probability or an expected utility.
- **Direction:** the answer moves the way the model should, e.g. stress goes up as the exam gets closer.
- **Rules:** something that must never happen doesn't, e.g. no study session during a class.

| Test file | What it checks | Tests |
|---|---|---|
| `test_model.py` | The network is valid, every probability column adds to 1, Belief Propagation gives the same answers as Variable Elimination, one result checked by hand, ability/difficulty/days left push results the right way | 15 |
| `test_dbn.py` | Daily updates match Bayes' rule by hand, passing raises belief and failing lowers it, more study helps more, hard topics improve slower, rest days forget a little | 10 |
| `test_decide.py` | Utility and expected utility by hand, the expected action for 5 different students, a busy day skips actions that don't fit, caring more about stress never adds study, hours are split correctly | 15 |
| `test_scheduler.py` | Blocked times, study windows past midnight, busy calendar events, no sessions in the past, breaks, no overlaps | 12 |
| `test_config.py` | Day ranges like Mon-Sun, city time zones, bad dates, wrong number of topics | 11 |
| `test_planner.py` | Full plans: hours add up, no double-booking when re-planning, the calendar file saves with emoji, quiz results change the next day, skipped check-ins | 11 |
| `test_calendar.py` | Google Calendar with a fake API: only the planner's own events are deleted | 3 |
| `test_simulation.py` | Simulated students: same seed gives the same result, struggling students study more, beliefs end up closer to the truth | 4 |

Several of these tests come from the Windows bugs listed above, so they can't come back unnoticed.
The test data is the settings in `tests/conftest.py`, `student.example.yaml` and `scenarios/`, plus simulated
students with fixed random seeds. No real student data is used.

## Results

All scenarios are planned for the same day (Mon Dec 7, 2026). Full tables are in `examples/demo_results.md`.

| Student | Situation | What the planner chose |
|---|---|---|
| Struggling | easy/hard/hard topics, 3 days left | intense 5 h, mostly on the two hard topics |
| Struggling, busy day | same, but only 3.5 h free | focused (intense was best but didn't fit) |
| Average | easy/hard/easy, 6 days | focused 2.5 h on the hard topic |
| Two exams | exams in 4 and 6 days | focused on the weakest topic across both |
| Advanced | all easy, 3 days | light 1 h review |
| Advanced | all easy, 10 days | rest |
| Stressed | says they're stressed, 10 days | rest |

In the 10-day simulations, the struggling student studies almost every day and eases off as quizzes start
passing, while the advanced student rests at first and reviews closer to the exam. My experiments
(`examples/experiments.md`) compare the planner with fixed study habits and test how sensitive it is to λ
and to my utility values. I discuss those results in my report.

## Known limitations

- The probabilities and utilities are my own guesses, not learned from data. Some decisions are close calls,
  so small changes to the numbers can flip them.
- It decides one day at a time and doesn't plan the whole week ahead. The 7-day view is just a preview.
- Each exam has exactly 3 topics, to keep the network at 10 variables.
- Page count is a rough measure of how much work a topic is, and difficulty, ability and stress are self-reported.
- The check-in assumes you studied what was planned and doesn't ask for actual hours.
- Saved beliefs live in one `state/` folder. Run `python main.py reset` when switching settings files.
- Google mode ignores all-day events, and the Google sign-in expires every 7 days while the app is in testing mode.
