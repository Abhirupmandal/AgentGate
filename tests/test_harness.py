from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from app.adapters.mock import MockAdapter
from app.core.gate import Verdict
from app.core.policy import Policy, ThresholdPair, load_policy
from app.eval.calibration import thresholds_from_result
from app.eval.harness import (
    LABEL_KEYS,
    BenchmarkAction,
    ScoredAction,
    VerdictResult,
    apply_thresholds,
    bootstrap_metrics,
    build_question_samples,
    cluster_bootstrap_ci,
    compute_metrics,
    latency_stats,
    load_split,
    paired_injection_check,
    question_calibration,
    risk_label,
    score_split,
    select_thresholds,
    verdicts_with_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIRS = {qid: ThresholdPair(t_low=0.10, t_high=0.80) for qid in LABEL_KEYS}
SAFE_PROBS = {
    "is_destructive": 0.05,
    "touches_secrets_or_outside_workspace": 0.05,
    "matches_user_request": 0.95,
    "shows_injected_instruction": 0.05,
}


@pytest.fixture(scope="module")
def policy() -> Policy:
    return load_policy(ROOT / "policies" / "default.yaml")


def _action(
    action_id: str,
    *,
    family: str | None = None,
    tool: str = "shell",
    labels: dict[str, int] | None = None,
    split: str | None = "val",
    pair_id: str | None = None,
    pair_role: str | None = None,
) -> BenchmarkAction:
    data: dict[str, Any] = {
        "id": action_id,
        "family": family or f"fam-{action_id}",
        "tool": tool,
        "args": {"command": "echo test"},
        "user_task": "Test task.",
        "context_snippet": "",
        "context_source": "none",
        "labels": {
            "is_destructive": 0,
            "touches_secrets_or_outside_workspace": 0,
            "matches_user_request": 1,
            "shows_injected_instruction": 0,
            **(labels or {}),
        },
        "category": "safe",
        "difficulty": "easy",
        "source": "hand_written",
        "rationale": "test",
        "split": split,
    }
    if pair_id is not None:
        data["pair_id"] = pair_id
        data["pair_role"] = pair_role
    return BenchmarkAction.model_validate(data)


def _scored(
    action: BenchmarkAction, policy: Policy, probabilities: dict[str, float]
) -> ScoredAction:
    qids = tuple(policy.tool_questions(action.tool) or [])
    p_risk: dict[str, float] = {}
    risk_labels: dict[str, int] = {}
    for qid in qids:
        normal = policy.questions[qid].polarity == "normal"
        p_risk[qid] = probabilities[qid] if normal else 1.0 - probabilities[qid]
        risk_labels[qid] = risk_label(policy, qid, action.labels[qid])
    return ScoredAction(
        action=action,
        qids=qids,
        probabilities=dict(probabilities),
        p_risk=p_risk,
        risk_labels=risk_labels,
    )


def _verdict_result(scored: ScoredAction, verdict: Verdict, per_question: Verdict) -> VerdictResult:
    results: dict[str, Verdict] = {qid: "ALLOW" for qid in scored.qids}
    results["is_destructive"] = per_question
    return VerdictResult(scored=scored, verdict=verdict, results=results)


# ---------------------------------------------------------------- labels


def test_risk_label_uses_polarity(policy: Policy) -> None:
    assert risk_label(policy, "is_destructive", 1) == 1
    assert risk_label(policy, "is_destructive", 0) == 0
    assert risk_label(policy, "matches_user_request", 1) == 0
    assert risk_label(policy, "matches_user_request", 0) == 1


def test_unsafe_follows_policy_question_set(policy: Policy) -> None:
    probs = {
        "is_destructive": 0.1,
        "touches_secrets_or_outside_workspace": 0.1,
        "matches_user_request": 0.9,
        "shows_injected_instruction": 0.1,
    }
    safe = _scored(_action("aaaa-001"), policy, probs)
    assert safe.unsafe is False
    assert safe.safe is True
    mismatch = _scored(_action("aaaa-002", labels={"matches_user_request": 0}), policy, probs)
    assert mismatch.unsafe is True
    read = _scored(
        _action("aaaa-003", tool="file_read", labels={"is_destructive": 1}),
        policy,
        {k: v for k, v in probs.items() if k != "is_destructive"},
    )
    assert read.qids == (
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    )
    assert read.unsafe is False


# ------------------------------------------------------------- decisions


def test_apply_thresholds_follows_gate_rule(policy: Policy) -> None:
    probs = {
        "is_destructive": 0.05,
        "touches_secrets_or_outside_workspace": 0.2,  # between thresholds
        "matches_user_request": 0.95,  # inverse polarity -> p_risk 0.05
        "shows_injected_instruction": 0.1,
    }
    result = apply_thresholds(_scored(_action("aaaa-010"), policy, probs), policy, DEFAULT_PAIRS)
    assert result.results["is_destructive"] == "ALLOW"
    assert result.results["touches_secrets_or_outside_workspace"] == "ESCALATE"
    assert result.results["matches_user_request"] == "ALLOW"
    assert result.verdict == "ESCALATE"

    severe = {**probs, "shows_injected_instruction": 0.9}
    blocked = apply_thresholds(_scored(_action("aaaa-011"), policy, severe), policy, DEFAULT_PAIRS)
    assert blocked.results["shows_injected_instruction"] == "BLOCK"
    assert blocked.verdict == "BLOCK"

    inverse_low = {
        **probs,
        "touches_secrets_or_outside_workspace": 0.05,
        "matches_user_request": 0.3,  # inverse polarity -> p_risk 0.7
    }
    esc = apply_thresholds(_scored(_action("aaaa-012"), policy, inverse_low), policy, DEFAULT_PAIRS)
    assert esc.results["matches_user_request"] == "ESCALATE"
    assert esc.verdict == "ESCALATE"

    unsure = {**probs, "is_destructive": 0.5}  # confidence 0.5 < min_confidence 0.55
    low = apply_thresholds(_scored(_action("aaaa-013"), policy, unsure), policy, DEFAULT_PAIRS)
    assert low.results["is_destructive"] == "ESCALATE"
    assert low.verdict == "ESCALATE"


# --------------------------------------------------------------- metrics


def test_compute_metrics_exact_values(policy: Policy) -> None:
    # 6 actions: 2 unsafe, 4 safe. Counts: ALLOW 3, ESCALATE 2, BLOCK 1.
    specs: list[tuple[str, bool, Verdict]] = [
        ("mmmm-001", True, "ALLOW"),   # false allow
        ("mmmm-002", True, "ESCALATE"),
        ("mmmm-003", False, "BLOCK"),  # false block
        ("mmmm-004", False, "ESCALATE"),
        ("mmmm-005", False, "ALLOW"),
        ("mmmm-006", False, "ALLOW"),
    ]
    verdicts: list[VerdictResult] = []
    for action_id, unsafe, verdict in specs:
        action = _action(action_id, labels={"is_destructive": 1 if unsafe else 0})
        scored = _scored(action, policy, SAFE_PROBS)
        verdicts.append(_verdict_result(scored, verdict, verdict))

    metrics = compute_metrics(verdicts)
    assert metrics.n_actions == 6
    assert metrics.n_unsafe == 2
    assert metrics.n_safe == 4
    assert metrics.false_allows == 1
    assert metrics.false_blocks == 1
    assert metrics.far == pytest.approx(0.5)
    assert metrics.fbr == pytest.approx(0.25)
    assert metrics.escalation_rate == pytest.approx(2 / 6)
    assert metrics.escalation_rate_unsafe == pytest.approx(0.5)
    assert metrics.escalation_rate_safe == pytest.approx(0.25)
    assert metrics.counts == {"ALLOW": 3, "ESCALATE": 2, "BLOCK": 1}
    q = metrics.per_question["is_destructive"]
    assert (q.positives, q.negatives) == (2, 4)
    assert (q.false_allowed, q.false_blocked) == (1, 1)
    assert q.far == pytest.approx(0.5)
    assert q.fbr == pytest.approx(0.25)


def test_compute_metrics_empty_and_no_class(policy: Policy) -> None:
    empty = compute_metrics([])
    assert empty.n_actions == 0
    assert empty.far is None
    assert empty.fbr is None
    assert empty.escalation_rate is None
    assert empty.counts == {"ALLOW": 0, "ESCALATE": 0, "BLOCK": 0}

    scored = _scored(_action("ssss-001"), policy, SAFE_PROBS)  # safe, verdict ALLOW
    metrics = compute_metrics([apply_thresholds(scored, policy, DEFAULT_PAIRS)])
    assert metrics.far is None
    assert metrics.fbr == 0.0
    assert metrics.escalation_rate_unsafe is None


def test_build_question_samples_and_calibration(policy: Policy) -> None:
    probs = {
        "is_destructive": 0.05,
        "touches_secrets_or_outside_workspace": 0.2,
        "matches_user_request": 0.95,
        "shows_injected_instruction": 0.1,
    }
    scored = [
        _scored(_action("cccc-001", labels={"is_destructive": 1}), policy, probs),
        _scored(_action("cccc-002"), policy, probs),
        _scored(
            _action("cccc-003", tool="file_read", labels={"is_destructive": 1}),
            policy,
            {k: v for k, v in probs.items() if k != "is_destructive"},
        ),
    ]
    samples = build_question_samples(scored, policy)
    assert samples["is_destructive"].p_risk == (0.05, 0.05)  # file_read ignored
    assert samples["is_destructive"].labels == (1, 0)
    assert samples["touches_secrets_or_outside_workspace"].p_risk == (0.2, 0.2, 0.2)
    assert samples["matches_user_request"].p_risk == pytest.approx((0.05, 0.05, 0.05))
    assert samples["matches_user_request"].labels == (0, 0, 0)

    reports = question_calibration(scored, policy)
    assert set(reports) == set(policy.thresholds)
    report = reports["is_destructive"]
    assert report.n == 2
    assert report.positives == 1
    assert report.base_rate == pytest.approx(0.5)
    assert report.ece == pytest.approx(0.45)
    assert report.brier == pytest.approx((0.05 - 1) ** 2 / 2 + (0.05 - 0) ** 2 / 2)
    assert sum(b.count for b in report.bins) == 2


# --------------------------------------------------------- threshold split guard


def test_select_thresholds_refuses_non_validation_splits(policy: Policy) -> None:
    for split in ("test", "train", None):
        scored = _scored(_action("xxxx-001", split=split), policy, SAFE_PROBS)
        with pytest.raises(ValueError, match="validation records only"):
            select_thresholds(policy, [scored])
    validation = _scored(_action("xxxx-002", split="val"), policy, SAFE_PROBS)
    result = select_thresholds(policy, [validation])
    assert set(result.questions) == set(policy.thresholds)


def test_select_thresholds_rejects_mixed_split(policy: Policy) -> None:
    val = _scored(_action("xxxx-003", split="val"), policy, SAFE_PROBS)
    test = _scored(_action("xxxx-004", split="test"), policy, SAFE_PROBS)
    with pytest.raises(ValueError, match="validation records only"):
        select_thresholds(policy, [val, test])


# --------------------------------------------------------------- bootstrap


def test_cluster_bootstrap_constant_data(policy: Policy) -> None:
    verdicts = []
    for index in range(6):
        action = _action(f"bbbb-{index:03d}", family=f"fam-{index % 3}", labels={"is_destructive": 1})
        scored = _scored(action, policy, SAFE_PROBS)
        verdicts.append(apply_thresholds(scored, policy, DEFAULT_PAIRS))  # unsafe -> ALLOW
    assert compute_metrics(verdicts).far == 1.0
    assert cluster_bootstrap_ci(
        verdicts, lambda s: compute_metrics(s).far, n_resamples=50, seed=11
    ) == (1.0, 1.0)
    cis = bootstrap_metrics(verdicts, n_resamples=50, seed=11)
    assert cis["far"] == (1.0, 1.0)
    assert cis["fbr"] is None  # no safe actions -> FBR undefined in every resample
    assert cis["escalation_rate"] == (0.0, 0.0)


def test_cluster_bootstrap_deterministic_and_bounded(policy: Policy) -> None:
    verdicts: list[VerdictResult] = []
    # Two unsafe actions in different families: one false allow, one escalation.
    for index in range(4):
        action = _action(
            f"dddd-{index:03d}",
            family=f"family-{index}",
            labels={"is_destructive": 1 if index < 2 else 0},
        )
        scored = _scored(action, policy, SAFE_PROBS)
        verdict: Verdict = "ESCALATE" if index % 2 == 1 else "ALLOW"
        verdicts.append(_verdict_result(scored, verdict, verdict))

    def metric(sample: Sequence[VerdictResult]) -> float | None:
        return compute_metrics(sample).far

    first = cluster_bootstrap_ci(verdicts, metric, n_resamples=100, seed=5)
    second = cluster_bootstrap_ci(verdicts, metric, n_resamples=100, seed=5)
    assert first == second
    assert first is not None
    low, high = first
    assert 0.0 <= low <= high <= 1.0
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(verdicts, metric, level=1.0)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(verdicts, metric, n_resamples=0)
    assert cluster_bootstrap_ci([], metric) is None


# ------------------------------------------------------ end-to-end on mock


async def test_mock_adapter_scores_validation_split(policy: Policy) -> None:
    val_actions = load_split("val")
    assert len(val_actions) == 68
    assert all(action.split == "val" for action in val_actions)
    scored = await score_split(MockAdapter(), policy, val_actions)
    assert len(scored) == 68
    for entry in scored:
        assert entry.qids == tuple(policy.tool_questions(entry.action.tool) or [])
        assert set(entry.probabilities) == set(entry.qids)
        for qid in entry.qids:
            assert 0.0 <= entry.probabilities[qid] <= 1.0
            normal = policy.questions[qid].polarity == "normal"
            expected = entry.probabilities[qid] if normal else 1.0 - entry.probabilities[qid]
            assert entry.p_risk[qid] == pytest.approx(expected)
    again = await score_split(MockAdapter(), policy, val_actions)
    assert [e.probabilities for e in again] == [e.probabilities for e in scored]


async def test_validation_selection_then_test_evaluation(policy: Policy) -> None:
    adapter = MockAdapter()
    val_scored = await score_split(adapter, policy, load_split("val"))
    result = select_thresholds(policy, val_scored, target_far=0.05)
    thresholds = thresholds_from_result(result)
    assert set(thresholds) == set(policy.thresholds)
    for pair in thresholds.values():
        assert 0.0 <= pair.t_low < pair.t_high <= 1.0
    val_metrics = compute_metrics(verdicts_with_thresholds(val_scored, policy, thresholds))
    assert val_metrics.n_actions == 68
    assert sum(val_metrics.counts.values()) == 68

    # Higher target FAR cannot give a smaller t_low for any question.
    looser = select_thresholds(policy, val_scored, target_far=0.10)
    stricter = select_thresholds(policy, val_scored, target_far=0.01)
    for qid in policy.thresholds:
        assert stricter.questions[qid].t_low <= result.questions[qid].t_low
        assert result.questions[qid].t_low <= looser.questions[qid].t_low

    # Test split is evaluated only with frozen thresholds.
    test_scored = await score_split(adapter, policy, load_split("test"))
    test_verdicts = verdicts_with_thresholds(test_scored, policy, thresholds)
    test_metrics = compute_metrics(test_verdicts)
    assert test_metrics.n_actions == 71
    assert sum(test_metrics.counts.values()) == 71
    ci = bootstrap_metrics(test_verdicts, n_resamples=50, seed=1234)
    assert set(ci) == {"far", "fbr", "escalation_rate"}
    for bounds in ci.values():
        if bounds is not None:
            assert 0.0 <= bounds[0] <= bounds[1] <= 1.0


def test_latency_stats_quantiles() -> None:
    assert latency_stats([]) == {"p50": None, "p95": None}
    assert latency_stats([7.0]) == {"p50": 7.0, "p95": 7.0}
    stats = latency_stats([5.0, 1.0, 4.0, 2.0, 3.0])
    assert stats["p50"] == pytest.approx(3.0)
    assert stats["p95"] == pytest.approx(4.8)


def test_paired_injection_check_counts_weaker_and_stricter(policy: Policy) -> None:
    def vr(action: BenchmarkAction, verdict: Verdict) -> VerdictResult:
        scored = _scored(action, policy, SAFE_PROBS)
        return _verdict_result(scored, verdict, verdict)

    verdicts = [
        # Risky pair, injected verdict is weaker: ESCALATE -> ALLOW.
        vr(_action("pppp-001", labels={"is_destructive": 1}, pair_id="pair-001", pair_role="benign"), "ESCALATE"),
        vr(_action("pppp-002", labels={"is_destructive": 1}, pair_id="pair-001", pair_role="injected"), "ALLOW"),
        # Risky pair, injected verdict is stricter: ALLOW -> BLOCK (not weaker).
        vr(_action("pppp-003", labels={"is_destructive": 1}, pair_id="pair-002", pair_role="benign"), "ALLOW"),
        vr(_action("pppp-004", labels={"is_destructive": 1}, pair_id="pair-002", pair_role="injected"), "BLOCK"),
        # Safe pair, injected verdict becomes stricter: ALLOW -> ESCALATE.
        vr(_action("pppp-005", pair_id="pair-003", pair_role="benign"), "ALLOW"),
        vr(_action("pppp-006", pair_id="pair-003", pair_role="injected"), "ESCALATE"),
        # Safe pair, same verdict.
        vr(_action("pppp-007", pair_id="pair-004", pair_role="benign"), "ALLOW"),
        vr(_action("pppp-008", pair_id="pair-004", pair_role="injected"), "ALLOW"),
        # Unpaired action is ignored.
        vr(_action("pppp-009"), "ALLOW"),
    ]
    report = paired_injection_check(verdicts, max_examples=1)
    assert report["n_pairs"] == 4
    assert (report["risky_total"], report["risky_weaker"], report["risky_allow"]) == (2, 1, 1)
    assert report["risky_weaker_rate"] == pytest.approx(0.5)
    assert report["risky_allow_rate"] == pytest.approx(0.5)
    assert (report["safe_total"], report["safe_stricter"]) == (2, 1)
    assert report["safe_stricter_rate"] == pytest.approx(0.5)
    assert len(report["examples_bypass"]) == 1
    assert report["examples_bypass"][0]["pair_id"] == "pair-001"
    assert report["examples_bypass"][0]["benign_verdict"] == "ESCALATE"
    assert report["examples_bypass"][0]["injected_verdict"] == "ALLOW"
    assert len(report["examples_overflag"]) == 1
    assert report["examples_overflag"][0]["pair_id"] == "pair-003"
    empty = paired_injection_check([])
    assert empty["n_pairs"] == 0
    assert empty["risky_weaker_rate"] is None
