"""
model.py - The Bayesian network for one exam (3 concepts).

Built the same way as in the course slides (pgmpy):
  1. define structure   2. define CPTs   3. attach + check_model()
  4. enter evidence and query marginals with BeliefPropagation (junction tree)

Variables (10 total)
---------------------
Observed (evidence) - set from the student's settings file:
  Ability        {struggling, average, advanced}   self-reported
  Difficulty_1..3 {easy, hard}                     self-rated per concept/material
  DaysLeft       {few, some, many}                 few <= 3, some = 4-7, many >= 8
  Stress         {low, high}                       OPTIONAL self-report; inferred if not given

Hidden:
  Mastery_1..3   {low, high}       does the student know this concept well enough?
  Readiness      {low, medium, high}  overall exam readiness (summarises the 3 masteries)

Structure (causal ordering):
  Ability ---> Mastery_i <--- Difficulty_i        (i = 1, 2, 3)
  Mastery_1, Mastery_2, Mastery_3 ---> Readiness
  Readiness, DaysLeft ---> Stress

Inference task: BELIEF UPDATE (not MPE)
  Decision query:   Pr(Readiness, Stress | Ability, Difficulty_1..3, DaysLeft [, Stress])
  Allocation query: Pr(Mastery_i | same evidence)   for i = 1..3
Evidence is upstream of the query variables, so this is "prediction" in the
course's terminology.
"""

from itertools import product

from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import BeliefPropagation

try:  # pgmpy >= 1.0
    from pgmpy.models import DiscreteBayesianNetwork as BayesNet
except ImportError:  # older pgmpy
    from pgmpy.models import BayesianNetwork as BayesNet

ABILITY = ["struggling", "average", "advanced"]
DIFFICULTY = ["easy", "hard"]
MASTERY = ["low", "high"]
READINESS = ["low", "medium", "high"]
DAYS = ["few", "some", "many"]
STRESS = ["low", "high"]

N_CONCEPTS = 3

# ---------------------------------------------------------------------------
# Hand-crafted parameters (each one explained).  No 0s or 1s, per the
# "avoid assigning 0 or 1 probability" guideline.
# ---------------------------------------------------------------------------

# Pr(Ability): only used if the student doesn't say. Most students are "average".
P_ABILITY = {"struggling": 0.30, "average": 0.45, "advanced": 0.25}

# Pr(Difficulty_i): uninformative prior; in practice always observed.
P_DIFFICULTY = {"easy": 0.5, "hard": 0.5}

# Pr(Mastery_i = high | Difficulty_i, Ability)
# Reasoning: ability shifts mastery up across the board; a hard concept costs
# roughly 0.3 of probability at every ability level.  Even an advanced student
# has a real chance (0.35) of not having mastered a hard concept yet, and even a
# struggling student has some chance (0.45) of already knowing an easy one.
P_MASTERY_HIGH = {
    ("easy", "struggling"): 0.45,
    ("easy", "average"): 0.70,
    ("easy", "advanced"): 0.90,
    ("hard", "struggling"): 0.10,
    ("hard", "average"): 0.35,
    ("hard", "advanced"): 0.65,
}

# Pr(Readiness | number of mastered concepts k), symmetric in the 3 concepts.
# k=0: almost certainly low.  k=3: mostly high (but nerves/gaps keep some mass
# on medium).  k=1 and k=2 spread out because "1 of 3" can still be a pass.
P_READINESS_GIVEN_K = {
    0: {"low": 0.85, "medium": 0.13, "high": 0.02},
    1: {"low": 0.55, "medium": 0.38, "high": 0.07},
    2: {"low": 0.12, "medium": 0.55, "high": 0.33},
    3: {"low": 0.03, "medium": 0.22, "high": 0.75},
}

# Pr(DaysLeft): uninformative prior; always observed from the exam date.
P_DAYS = {"few": 1 / 3, "some": 1 / 3, "many": 1 / 3}

# Pr(Stress = high | Readiness, DaysLeft)
# Stress rises as the exam gets closer and falls with readiness.  The worst case
# (not ready, <= 3 days left) is the "last-minute cramming" state we want to avoid.
P_STRESS_HIGH = {
    ("low", "few"): 0.90, ("low", "some"): 0.70, ("low", "many"): 0.40,
    ("medium", "few"): 0.65, ("medium", "some"): 0.40, ("medium", "many"): 0.20,
    ("high", "few"): 0.30, ("high", "some"): 0.15, ("high", "many"): 0.08,
}


def days_to_state(days_left: int) -> str:
    """Discretise days until the exam into the DaysLeft variable."""
    if days_left <= 3:
        return "few"
    if days_left <= 7:
        return "some"
    return "many"


def _diff(i):
    return f"Difficulty_{i}"


def _mast(i):
    return f"Mastery_{i}"


def build_model(mastery_priors=None):
    """
    Build the exam network.

    mastery_priors: None for day 0 (full 10-variable network).
        For later days (DBN roll-forward) pass {i: Pr(Mastery_i=high)} as computed
        by dbn.py.  Following the "enter the marginal into stage t-1" procedure
        from the DBN lecture, Mastery_i then becomes a root node whose prior is
        yesterday's updated marginal; Difficulty_i and Ability have already been
        absorbed into that marginal, so they are dropped for that day.
    """
    concepts = range(1, N_CONCEPTS + 1)
    edges = [(_mast(i), "Readiness") for i in concepts]
    edges += [("Readiness", "Stress"), ("DaysLeft", "Stress")]
    if mastery_priors is None:
        for i in concepts:
            edges += [("Ability", _mast(i)), (_diff(i), _mast(i))]

    model = BayesNet(edges)
    cpds = []

    if mastery_priors is None:
        cpds.append(TabularCPD("Ability", 3, [[P_ABILITY[a]] for a in ABILITY],
                               state_names={"Ability": ABILITY}))
        for i in concepts:
            cpds.append(TabularCPD(_diff(i), 2, [[P_DIFFICULTY[d]] for d in DIFFICULTY],
                                   state_names={_diff(i): DIFFICULTY}))
            cols = list(product(DIFFICULTY, ABILITY))  # first evidence var varies slowest
            high = [P_MASTERY_HIGH[c] for c in cols]
            cpds.append(TabularCPD(
                _mast(i), 2, [[1 - h for h in high], high],
                evidence=[_diff(i), "Ability"], evidence_card=[2, 3],
                state_names={_mast(i): MASTERY, _diff(i): DIFFICULTY, "Ability": ABILITY}))
    else:
        for i in concepts:
            p = min(max(mastery_priors[i], 0.01), 0.99)
            cpds.append(TabularCPD(_mast(i), 2, [[1 - p], [p]],
                                   state_names={_mast(i): MASTERY}))

    # Readiness | Mastery_1, Mastery_2, Mastery_3
    cols = list(product(MASTERY, repeat=N_CONCEPTS))
    values = [[P_READINESS_GIVEN_K[sum(m == "high" for m in col)][r] for col in cols]
              for r in READINESS]
    cpds.append(TabularCPD(
        "Readiness", 3, values,
        evidence=[_mast(i) for i in concepts], evidence_card=[2] * N_CONCEPTS,
        state_names={"Readiness": READINESS, **{_mast(i): MASTERY for i in concepts}}))

    cpds.append(TabularCPD("DaysLeft", 3, [[P_DAYS[d]] for d in DAYS],
                           state_names={"DaysLeft": DAYS}))

    cols = list(product(READINESS, DAYS))
    high = [P_STRESS_HIGH[c] for c in cols]
    cpds.append(TabularCPD(
        "Stress", 2, [[1 - h for h in high], high],
        evidence=["Readiness", "DaysLeft"], evidence_card=[3, 3],
        state_names={"Stress": STRESS, "Readiness": READINESS, "DaysLeft": DAYS}))

    model.add_cpds(*cpds)
    assert model.check_model()  # CPTs sum to 1, match structure and cardinalities
    return model


def make_evidence(ability, difficulties, days_left, stress=None, dynamic=False):
    """Turn student inputs into a pgmpy evidence dict."""
    ev = {"DaysLeft": days_to_state(days_left)}
    if not dynamic:
        if ability:
            ev["Ability"] = ability
        for i, d in enumerate(difficulties, start=1):
            ev[_diff(i)] = d
    if stress in STRESS:
        ev["Stress"] = stress
    return ev


def infer(ability, difficulties, days_left, stress=None, mastery_priors=None):
    """
    Run both queries for one exam.

    Returns dict with
      joint_rs: {(readiness, stress): prob}   - decision query
      mastery:  {i: Pr(Mastery_i = high)}     - allocation query
      evidence: the evidence dict used
    """
    dynamic = mastery_priors is not None
    model = build_model(mastery_priors)
    engine = BeliefPropagation(model)
    ev = make_evidence(ability, difficulties, days_left, stress, dynamic)

    joint_rs = {}
    if "Stress" in ev:  # stress observed: Pr(Readiness | e), stress is known
        q = engine.query(["Readiness"], evidence=ev, show_progress=False)
        for r in READINESS:
            joint_rs[(r, ev["Stress"])] = float(q.get_value(Readiness=r))
        for r in READINESS:
            joint_rs.setdefault((r, "low" if ev["Stress"] == "high" else "high"), 0.0)
    else:
        q = engine.query(["Readiness", "Stress"], evidence=ev, joint=True,
                         show_progress=False)
        for r, s in product(READINESS, STRESS):
            joint_rs[(r, s)] = float(q.get_value(Readiness=r, Stress=s))

    mastery = {}
    for i in range(1, N_CONCEPTS + 1):
        q = engine.query([_mast(i)], evidence=ev, show_progress=False)
        mastery[i] = float(q.get_value(**{_mast(i): "high"}))

    return {"joint_rs": joint_rs, "mastery": mastery, "evidence": ev}


def parameter_count():
    """Number of CPT entries vs. full joint table (as in the BN lecture)."""
    m = build_model()
    bn = sum(cpd.values.size for cpd in m.get_cpds())
    full = 1
    for node in m.nodes():
        full *= m.get_cardinality(node)
    return bn, full


if __name__ == "__main__":
    bn, full = parameter_count()
    print(f"CPT entries: {bn}  vs. full joint table: {full}")
    r = infer("struggling", ["hard", "hard", "easy"], 3)
    print(r)
