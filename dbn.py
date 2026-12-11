"""
dbn.py - Day-to-day update of concept mastery (2-stage dynamic Bayes net).

Follows the DBN lecture: first-order Markov + stationary dynamics, with
  transition function   Pr(Mastery_t | Mastery_{t-1}, Study_{t-1}, Difficulty)
  observation function  Pr(Quiz_t | Mastery_t)
and "roll-up" inference: take the marginal of Mastery at stage t, keep it
aside, and enter it as the prior of stage t-1 for the next day.

One small 2-stage network per concept:

    Mastery_prev ---> Mastery_now ---> Quiz
    Study ----------^
    Difficulty -----^

Study (hours spent on THIS concept that day):
    none  = 0 h,  some = 0.5-1.5 h,  lots = >= 2 h
Quiz (end-of-session practice quiz, optional):
    pass / fail; omitted (no evidence) if the student skips it.
"""

from itertools import product

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import BeliefPropagation

from model import BayesNet, DIFFICULTY, MASTERY

STUDY = ["none", "some", "lots"]
QUIZ = ["fail", "pass"]

# Pr(Mastery_now = high | Mastery_prev, Study, Difficulty)
# - If already mastered, it mostly stays mastered; a day without study allows a
#   little forgetting (more for hard material).
# - If not mastered, studying is what moves it to "high"; more hours help more,
#   and hard concepts take longer.  A day off almost never produces mastery.
P_NOW_HIGH = {
    ("high", "none", "easy"): 0.95, ("high", "none", "hard"): 0.90,
    ("high", "some", "easy"): 0.97, ("high", "some", "hard"): 0.95,
    ("high", "lots", "easy"): 0.98, ("high", "lots", "hard"): 0.97,
    ("low", "none", "easy"): 0.03, ("low", "none", "hard"): 0.02,
    ("low", "some", "easy"): 0.35, ("low", "some", "hard"): 0.18,
    ("low", "lots", "easy"): 0.65, ("low", "lots", "hard"): 0.40,
}

# Pr(Quiz = pass | Mastery_now): a short practice quiz is a noisy signal.
# Someone who has mastered the concept usually passes (lucky guesses and slips
# make it imperfect in both directions).
P_PASS = {"high": 0.85, "low": 0.20}


def hours_to_study(hours: float) -> str:
    if hours <= 0:
        return "none"
    if hours < 2:
        return "some"
    return "lots"


def build_transition_model(prior_high: float):
    m = BayesNet([("Mastery_prev", "Mastery_now"), ("Study", "Mastery_now"),
                  ("Difficulty", "Mastery_now"), ("Mastery_now", "Quiz")])
    p = min(max(prior_high, 0.01), 0.99)
    cpds = [
        TabularCPD("Mastery_prev", 2, [[1 - p], [p]],
                   state_names={"Mastery_prev": MASTERY}),
        TabularCPD("Study", 3, [[1 / 3]] * 3, state_names={"Study": STUDY}),
        TabularCPD("Difficulty", 2, [[0.5], [0.5]],
                   state_names={"Difficulty": DIFFICULTY}),
    ]
    cols = list(product(MASTERY, STUDY, DIFFICULTY))
    high = [P_NOW_HIGH[c] for c in cols]
    cpds.append(TabularCPD(
        "Mastery_now", 2, [[1 - h for h in high], high],
        evidence=["Mastery_prev", "Study", "Difficulty"], evidence_card=[2, 3, 2],
        state_names={"Mastery_now": MASTERY, "Mastery_prev": MASTERY,
                     "Study": STUDY, "Difficulty": DIFFICULTY}))
    cpds.append(TabularCPD(
        "Quiz", 2, [[1 - P_PASS[m] for m in MASTERY], [P_PASS[m] for m in MASTERY]],
        evidence=["Mastery_now"], evidence_card=[2],
        state_names={"Quiz": QUIZ, "Mastery_now": MASTERY}))
    m.add_cpds(*cpds)
    assert m.check_model()
    return m


def update_mastery(prior_high: float, hours: float, difficulty: str, quiz=None) -> float:
    """
    One DBN time step for one concept.
    Returns Pr(Mastery_now = high | Mastery_prev prior, Study, Difficulty [, Quiz]).
    """
    engine = BeliefPropagation(build_transition_model(prior_high))
    ev = {"Study": hours_to_study(hours), "Difficulty": difficulty}
    if quiz in QUIZ:
        ev["Quiz"] = quiz
    q = engine.query(["Mastery_now"], evidence=ev, show_progress=False)
    return float(q.get_value(Mastery_now="high"))


if __name__ == "__main__":
    for quiz in (None, "pass", "fail"):
        print(quiz, round(update_mastery(0.10, 2.5, "hard", quiz), 3))
