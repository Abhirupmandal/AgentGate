from __future__ import annotations

from pathlib import Path

import pytest

from app.core.policy import ThresholdPair, load_policy
from app.eval.calibration import (
    QuestionSample,
    brier_score,
    ece,
    fbr,
    fcr,
    reliability_bins,
    search_thresholds,
    thresholds_from_result,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def policy():
    return load_policy(ROOT / "policies" / "default.yaml")


# ------------------------------------------------------------ reliability


def test_reliability_bins_counts_and_means() -> None:
    bins = reliability_bins([0.05, 0.15, 0.35], [0, 1, 1], n_bins=10)
    assert len(bins) == 10
    assert sum(b.count for b in bins) == 3
    assert bins[0].count == 1
    assert bins[0].mean_prob == pytest.approx(0.05)
    assert bins[0].mean_label == pytest.approx(0.0)
    assert bins[1].count == 1
    assert bins[1].mean_prob == pytest.approx(0.15)
    assert bins[1].mean_label == pytest.approx(1.0)
    assert bins[3].count == 1
    assert bins[3].mean_prob == pytest.approx(0.35)
    empty = bins[2]
    assert empty.count == 0
    assert empty.mean_prob is None
    assert empty.mean_label is None


def test_reliability_bins_boundary_goes_to_upper_bin() -> None:
    bins = reliability_bins([0.0, 0.5, 1.0], [0, 1, 1], n_bins=10)
    assert bins[0].count == 1  # p = 0.0 -> bin [0.0, 0.1)
    assert bins[5].count == 1  # p = 0.5 -> bin [0.5, 0.6)
    assert bins[9].count == 1  # p = 1.0 -> last bin [0.9, 1.0]


def test_ece_exact_two_bin_example() -> None:
    probs = [0.1, 0.1, 0.7, 0.7]
    labels = [0, 1, 1, 1]
    # bin [0.1,0.2): mean p 0.1, mean y 0.5 -> 0.4 * 2/4 = 0.20
    # bin [0.7,0.8): mean p 0.7, mean y 1.0 -> 0.3 * 2/4 = 0.15
    assert ece(probs, labels) == pytest.approx(0.35, abs=1e-12)
    # Brier: (0.01 + 0.81 + 0.09 + 0.09) / 4 = 0.25
    assert brier_score(probs, labels) == pytest.approx(0.25, abs=1e-12)


def test_ece_perfectly_calibrated_bin_is_zero() -> None:
    probs = [0.1] * 10
    labels = [1] + [0] * 9
    assert ece(probs, labels) == pytest.approx(0.0, abs=1e-12)
    # Brier: (0.81 + 9 * 0.01) / 10 = 0.09
    assert brier_score(probs, labels) == pytest.approx(0.09, abs=1e-12)


def test_ece_all_wrong() -> None:
    probs = [0.9] * 4
    labels = [0] * 4
    assert ece(probs, labels) == pytest.approx(0.9, abs=1e-12)
    assert brier_score(probs, labels) == pytest.approx(0.81, abs=1e-12)


def test_ece_constant_predictor() -> None:
    probs = [0.5] * 10
    labels = [1] * 5 + [0] * 5
    assert ece(probs, labels) == pytest.approx(0.0, abs=1e-12)
    assert brier_score(probs, labels) == pytest.approx(0.25, abs=1e-12)


def test_metrics_empty_inputs_are_zero() -> None:
    assert ece([], []) == 0.0
    assert brier_score([], []) == 0.0
    bins = reliability_bins([], [], n_bins=10)
    assert len(bins) == 10
    assert all(b.count == 0 for b in bins)


def test_metrics_reject_bad_inputs() -> None:
    with pytest.raises(ValueError):
        ece([0.5], [0, 1])
    with pytest.raises(ValueError):
        ece([1.5], [1])
    with pytest.raises(ValueError):
        ece([0.5], [2])
    with pytest.raises(ValueError):
        reliability_bins([0.5], [0], n_bins=0)
    with pytest.raises(ValueError):
        brier_score([float("nan")], [0])


# ---------------------------------------------------------------- FCR/FBR


def test_fcr_and_fbr() -> None:
    sample = QuestionSample(p_risk=(0.02, 0.5, 0.9), labels=(1, 1, 0))
    assert sample.positives == 2
    assert sample.negatives == 1
    assert fcr(sample, 0.0) == 0.0
    assert fcr(sample, 0.02) == pytest.approx(0.5)
    assert fcr(sample, 0.5) == pytest.approx(1.0)
    assert fcr(sample, 0.99) == 1.0
    assert fbr(sample, 0.9) == pytest.approx(1.0)
    assert fbr(sample, 0.91) == 0.0
    assert fbr(sample, 0.0) == 1.0


def test_fcr_fbr_empty_classes() -> None:
    empty = QuestionSample()
    assert fcr(empty, 0.5) == 0.0
    assert fbr(empty, 0.5) == 0.0
    only_neg = QuestionSample(p_risk=(0.9,), labels=(0,))
    assert fcr(only_neg, 0.0) == 0.0
    assert fbr(only_neg, 0.9) == 1.0


# -------------------------------------------------------- threshold search


def test_alpha_uses_q_max(policy) -> None:
    assert policy.q_max == 4
    result = search_thresholds(policy, {}, target_far=0.05)
    assert result.alpha == pytest.approx(0.0125)
    assert result.target_met is True
    assert result.reason == "ok"
    # No validation data: every question clears at the largest t_low, 0.99.
    for entry in result.questions.values():
        assert entry.t_low == 0.99
        assert entry.t_high == 1.0
        assert entry.alpha_unmet is False


def test_t_low_is_largest_grid_value_within_alpha(policy) -> None:
    positives = [0.02] + [0.5] * 99  # 100 positives; FCR(0.02..0.49) = 0.01 <= 0.0125
    negatives = [0.9] * 100
    sample = QuestionSample(p_risk=tuple(positives + negatives), labels=tuple([1] * 100 + [0] * 100))
    result = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    entry = result.questions["is_destructive"]
    assert result.target_met is True
    assert result.reason == "ok"
    assert entry.positives == 100
    assert entry.negatives == 100
    assert entry.t_low == 0.49  # 0.50 would clear a 0.5 positive: FCR = 1.0
    assert entry.fcr_at_t_low == pytest.approx(0.01)
    assert entry.fcr_at_min == 0.0
    # negatives sit at 0.9, so the smallest t_high with FBR <= 0.05 is 0.91
    assert entry.t_high == 0.91
    assert entry.fbr_at_t_high == 0.0
    # other questions have no data -> strictest grid endpoints
    assert result.questions["shows_injected_instruction"].t_low == 0.99
    assert result.questions["shows_injected_instruction"].t_high == 1.0


def test_fcr_equal_to_alpha_is_accepted(policy) -> None:
    # 80 positives with one at 0.01: FCR(0.01) = 1/80 = 0.0125 == alpha.
    positives = [0.01] + [0.5] * 79
    sample = QuestionSample(p_risk=tuple(positives), labels=tuple([1] * 80))
    result = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    entry = result.questions["is_destructive"]
    assert entry.alpha_unmet is False
    assert entry.t_low == 0.49
    assert entry.fcr_at_t_low == pytest.approx(0.0125)


def test_alpha_unmet_keeps_min_t_low_and_marks_target(policy) -> None:
    positives = [0.0, 0.0] + [0.5] * 98  # FCR(0.0) = 0.02 > alpha = 0.0125
    sample = QuestionSample(p_risk=tuple(positives), labels=tuple([1] * 100))
    result = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    entry = result.questions["is_destructive"]
    assert entry.alpha_unmet is True
    assert entry.t_low == 0.0
    assert entry.fcr_at_min == pytest.approx(0.02)
    assert entry.fcr_at_t_low == pytest.approx(0.02)
    assert result.target_met is False
    assert result.reason == "alpha_unmet:is_destructive"
    # other questions stay unmet-free and valid
    assert entry.t_low < entry.t_high


def test_alpha_unmet_reason_lists_all_unmet_questions(policy) -> None:
    bad = QuestionSample(p_risk=(0.0,), labels=(1,))  # FCR = 1.0 > alpha
    result = search_thresholds(
        policy,
        {"is_destructive": bad, "shows_injected_instruction": bad},
        target_far=0.05,
    )
    assert result.reason == "alpha_unmet:is_destructive,shows_injected_instruction"
    assert not result.target_met


def test_t_high_falls_back_to_one_when_no_candidate_qualifies(policy) -> None:
    # 10 negatives all at p_risk = 1.0: FBR(t_high) = 1.0 for every grid value.
    sample = QuestionSample(p_risk=(1.0,) * 10, labels=(0,) * 10)
    result = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    entry = result.questions["is_destructive"]
    assert entry.alpha_unmet is False
    assert entry.t_low == 0.99  # no positives, so the largest t_low is allowed
    assert entry.t_high == 1.0
    assert entry.fbr_at_t_high == pytest.approx(1.0)


def test_t_high_picks_smallest_candidate_above_t_low(policy) -> None:
    # 100 positives: 2 at 0.01 and 98 at 0.9. FCR(0.0) = 0 (allowed), FCR(0.01) = 0.02
    # (> alpha 0.0125), so t_low stays at the minimum grid value 0.0.
    # 20 negatives at 0.5: FBR(t_high) = 1.0 up to 0.50, then 0.0 from 0.51.
    positives = [0.01, 0.01] + [0.9] * 98
    negatives = [0.5] * 20
    sample = QuestionSample(
        p_risk=tuple(positives + negatives),
        labels=tuple([1] * 100 + [0] * 20),
    )
    result = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    entry = result.questions["is_destructive"]
    assert entry.alpha_unmet is False
    assert entry.t_low == 0.0
    assert entry.fcr_at_t_low == 0.0
    assert entry.t_high == 0.51
    assert entry.fbr_at_t_high == 0.0


def test_target_far_trade_off_is_monotone(policy) -> None:
    positives = [0.01, 0.02] + [0.5] * 98
    sample = QuestionSample(p_risk=tuple(positives), labels=tuple([1] * 100))
    low = search_thresholds(policy, {"is_destructive": sample}, target_far=0.01)
    mid = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    high = search_thresholds(policy, {"is_destructive": sample}, target_far=0.10)
    assert low.alpha == pytest.approx(0.0025)
    assert mid.alpha == pytest.approx(0.0125)
    assert high.alpha == pytest.approx(0.025)
    t_low_low = low.questions["is_destructive"].t_low
    t_low_mid = mid.questions["is_destructive"].t_low
    t_low_high = high.questions["is_destructive"].t_low
    assert t_low_low == 0.0  # FCR(0.01) = 0.01 > 0.0025
    assert t_low_mid == 0.01  # FCR(0.02) = 0.02 > 0.0125
    assert t_low_high == 0.49  # FCR(0.5) = 1.0 > 0.025
    assert t_low_low <= t_low_mid <= t_low_high


def test_min_prob_grid_and_validation(policy) -> None:
    result = search_thresholds(
        policy,
        {"is_destructive": QuestionSample(p_risk=(0.01,), labels=(1,))},
        target_far=0.05,
        min_prob=0.01,
    )
    entry = result.questions["is_destructive"]
    assert entry.t_low >= 0.01
    assert entry.t_high > entry.t_low
    for candidate in (result.questions.values()):
        assert candidate.t_low >= 0.01
    with pytest.raises(ValueError):
        search_thresholds(policy, {}, target_far=0.0)
    with pytest.raises(ValueError):
        search_thresholds(policy, {}, target_far=0.05, fbr_budget=0.0)
    with pytest.raises(ValueError):
        search_thresholds(policy, {}, target_far=0.05, grid_step=0.0)
    with pytest.raises(ValueError):
        search_thresholds(policy, {}, target_far=0.05, min_prob=1.0)


def test_thresholds_from_result_are_valid_pairs(policy) -> None:
    sample = QuestionSample(p_risk=(0.02, 0.5, 0.9), labels=(1, 1, 0))
    result = search_thresholds(policy, {"is_destructive": sample}, target_far=0.05)
    pairs = thresholds_from_result(result)
    assert set(pairs) == set(policy.thresholds)
    for qid, pair in pairs.items():
        assert isinstance(pair, ThresholdPair)
        assert 0.0 <= pair.t_low < pair.t_high <= 1.0
        assert pair.t_low == result.questions[qid].t_low
        assert pair.t_high == result.questions[qid].t_high
