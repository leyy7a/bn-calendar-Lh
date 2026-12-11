"""Bayesian network (model.py): structure, CPTs and inference results."""

from itertools import product

import pytest
from pgmpy.inference import VariableElimination

from model import (ABILITY, DAYS, DIFFICULTY, P_MASTERY_HIGH, P_READINESS_GIVEN_K,
                   P_STRESS_HIGH, READINESS, STRESS, build_model, days_to_state, infer,
                   make_evidence, parameter_count)


def test_model_has_10_variables_and_passes_check_model():
    m = build_model()
    assert len(m.nodes()) == 10
    assert m.check_model()


def test_parameter_count_matches_report():
    assert parameter_count() == (90, 3456)


def test_every_cpt_column_sums_to_one_and_has_no_0_or_1():
    for cpd in build_model().get_cpds():
        cols = cpd.get_values()
        assert cols.sum(axis=0) == pytest.approx(1.0)
        assert ((cols > 0) & (cols < 1)).all(), cpd.variable


@pytest.mark.parametrize("days,state", [(1, "few"), (3, "few"), (4, "some"), (7, "some"),
                                        (8, "many"), (30, "many")])
def test_days_to_state_boundaries(days, state):
    assert days_to_state(days) == state


def test_posterior_is_a_distribution():
    r = infer("struggling", ["easy", "hard", "hard"], 3)
    assert sum(r["joint_rs"].values()) == pytest.approx(1.0)
    assert set(r["joint_rs"]) == set(product(READINESS, STRESS))


def test_mastery_equals_cpt_when_parents_observed():
    # Ability and Difficulty are both observed, so Pr(Mastery_i) is just the CPT row.
    for ab, d in product(ABILITY, DIFFICULTY):
        r = infer(ab, [d, d, d], 5)
        assert r["mastery"][1] == pytest.approx(P_MASTERY_HIGH[(d, ab)], abs=1e-6)


def test_belief_propagation_matches_variable_elimination():
    """Cross-check the junction-tree answer with a second exact algorithm."""
    m = build_model()
    ve = VariableElimination(m)
    for ab, days in (("struggling", 2), ("average", 6), ("advanced", 12)):
        ev = make_evidence(ab, ["easy", "hard", "hard"], days)
        q = ve.query(["Readiness", "Stress"], evidence=ev, joint=True, show_progress=False)
        r = infer(ab, ["easy", "hard", "hard"], days)
        for rr, s in product(READINESS, STRESS):
            assert r["joint_rs"][(rr, s)] == pytest.approx(
                float(q.get_value(Readiness=rr, Stress=s)), abs=1e-9)


def test_readiness_by_hand_for_one_case():
    """Advanced student, all easy: each concept mastered with p = 0.9 independently,
    so k ~ Binomial(3, 0.9).  Pr(Readiness=high) = sum_k Pr(k) * Pr(high | k)."""
    from math import comb
    p = 0.9
    expected = sum(comb(3, k) * p ** k * (1 - p) ** (3 - k) * P_READINESS_GIVEN_K[k]["high"]
                   for k in range(4))
    r = infer("advanced", ["easy"] * 3, 10)
    got = sum(v for (rr, _), v in r["joint_rs"].items() if rr == "high")
    assert got == pytest.approx(expected, abs=1e-9)


def _p_ready_low(ab, diffs, days=5):
    r = infer(ab, diffs, days)
    return sum(v for (rr, _), v in r["joint_rs"].items() if rr == "low")


def _p_stress_high(ab, diffs, days):
    r = infer(ab, diffs, days)
    return sum(v for (_, s), v in r["joint_rs"].items() if s == "high")


def test_higher_ability_means_less_likely_unready():
    a = [_p_ready_low(ab, ["easy", "hard", "hard"]) for ab in ABILITY]
    assert a[0] > a[1] > a[2]


def test_harder_concepts_mean_more_likely_unready():
    vals = [_p_ready_low("average", d) for d in (["easy"] * 3, ["easy", "hard", "easy"],
                                                  ["easy", "hard", "hard"], ["hard"] * 3)]
    assert vals == sorted(vals)


def test_stress_rises_as_exam_gets_closer():
    many, some, few = (_p_stress_high("average", ["easy", "hard", "easy"], d) for d in (10, 5, 2))
    assert few > some > many


def test_reported_stress_is_used_as_evidence():
    r = infer("average", ["easy", "hard", "easy"], 10, stress="high")
    assert r["evidence"]["Stress"] == "high"
    assert sum(v for (_, s), v in r["joint_rs"].items() if s == "low") == 0.0
    assert sum(r["joint_rs"].values()) == pytest.approx(1.0)


def test_high_stress_evidence_lowers_readiness_belief():
    # Diagnostic reasoning: stress is a child of readiness, so observing it flows back up.
    calm = _ready_high(infer("average", ["easy", "hard", "easy"], 5, stress="low"))
    tense = _ready_high(infer("average", ["easy", "hard", "easy"], 5, stress="high"))
    assert calm > tense


def _ready_high(r):
    return sum(v for (rr, _), v in r["joint_rs"].items() if rr == "high")


def test_dynamic_model_uses_mastery_priors():
    r = infer("average", ["easy", "hard", "easy"], 5, mastery_priors={1: 0.9, 2: 0.2, 3: 0.6})
    assert r["mastery"] == pytest.approx({1: 0.9, 2: 0.2, 3: 0.6}, abs=1e-9)
    assert "Ability" not in r["evidence"]


def test_stress_cpt_is_monotone():
    for d in DAYS:
        assert P_STRESS_HIGH[("low", d)] > P_STRESS_HIGH[("medium", d)] > P_STRESS_HIGH[("high", d)]
