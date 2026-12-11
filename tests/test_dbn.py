"""Dynamic Bayes net (dbn.py): day-to-day mastery updates."""

import pytest

from dbn import P_NOW_HIGH, P_PASS, build_transition_model, hours_to_study, update_mastery


@pytest.mark.parametrize("h,s", [(0, "none"), (0.5, "some"), (1.5, "some"), (2, "lots"), (5, "lots")])
def test_hours_to_study(h, s):
    assert hours_to_study(h) == s


def test_transition_model_is_valid():
    assert build_transition_model(0.4).check_model()


def test_no_quiz_matches_hand_calculation():
    prior = 0.3
    expected = prior * P_NOW_HIGH[("high", "lots", "hard")] + (1 - prior) * P_NOW_HIGH[("low", "lots", "hard")]
    assert update_mastery(prior, 2.5, "hard") == pytest.approx(expected, abs=1e-9)


def test_quiz_update_matches_bayes_rule():
    prior = 0.3
    pred = update_mastery(prior, 2.5, "hard")
    passed = pred * P_PASS["high"] / (pred * P_PASS["high"] + (1 - pred) * P_PASS["low"])
    assert update_mastery(prior, 2.5, "hard", "pass") == pytest.approx(passed, abs=1e-9)


def test_pass_raises_and_fail_lowers_belief():
    none = update_mastery(0.4, 2.5, "hard")
    assert update_mastery(0.4, 2.5, "hard", "pass") > none > update_mastery(0.4, 2.5, "hard", "fail")


def test_more_study_helps_more():
    vals = [update_mastery(0.2, h, "hard") for h in (0, 1, 3)]
    assert vals[0] < vals[1] < vals[2]


def test_hard_concepts_improve_more_slowly():
    assert update_mastery(0.2, 2.5, "easy") > update_mastery(0.2, 2.5, "hard")


def test_rest_day_allows_a_little_forgetting():
    after = update_mastery(0.9, 0, "hard")
    assert after < 0.9
    assert after > 0.75  # forgetting is small


def test_unknown_quiz_value_is_ignored():
    assert update_mastery(0.4, 1, "easy", "skip") == update_mastery(0.4, 1, "easy")


@pytest.mark.parametrize("prior", [0.0, 1.0])
def test_extreme_priors_are_clipped_not_crashing(prior):
    p = update_mastery(prior, 1, "easy", "fail")
    assert 0 < p < 1
