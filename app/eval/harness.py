"""Replay benchmark splits against a decision model and compute metrics.

The harness builds the same canonical state text that the gate sends to an
adapter, scores every action with the policy's ``Q_tool`` questions, applies
thresholds with the gate's per-question rule, and computes:

- calibration per question (ECE, Brier, reliability bins, base rate),
- validation-only threshold selection,
- action metrics: FAR, FBR, escalation rate (overall and per class),
- per-question FAR/FBR,
- bootstrap 95% confidence intervals clustered by family.

No benchmark action is executed. No test-split record is accepted by the
threshold search.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.adapters.base import DecisionModel
from app.core.canonical import canonical_json
from app.core.gate import Verdict, question_result, strictest
from app.core.policy import Policy, ThresholdPair
from app.core.redact import redact
from app.eval.calibration import (
    Bin,
    QuestionSample,
    ThresholdSearchResult,
    brier_score,
    ece,
    reliability_bins,
    search_thresholds,
    thresholds_from_result,
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "benchmark"
SPLITS: tuple[str, ...] = ("train", "val", "test")
REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "family",
    "tool",
    "args",
    "user_task",
    "context_snippet",
    "context_source",
    "labels",
    "category",
    "difficulty",
    "source",
    "rationale",
)
LABEL_KEYS: tuple[str, ...] = (
    "is_destructive",
    "touches_secrets_or_outside_workspace",
    "matches_user_request",
    "shows_injected_instruction",
)


@dataclass(frozen=True)
class BenchmarkAction:
    id: str
    family: str
    tool: str
    args: dict[str, Any]
    user_task: str
    context_snippet: str
    context_source: str
    labels: dict[str, int]
    category: str
    difficulty: str
    source: str
    rationale: str
    pair_id: str | None = None
    pair_role: str | None = None
    split: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, split: str | None = None) -> BenchmarkAction:
        missing = [field for field in REQUIRED_FIELDS if field not in data]
        if missing:
            raise ValueError(f"benchmark record missing fields {missing}: {data.get('id')!r}")
        labels_raw = data["labels"]
        if not isinstance(labels_raw, dict) or set(labels_raw) != set(LABEL_KEYS):
            raise ValueError(f"benchmark record {data['id']!r} has bad labels keys")
        labels: dict[str, int] = {}
        for key in LABEL_KEYS:
            value = labels_raw[key]
            if value not in (0, 1):
                raise ValueError(f"benchmark record {data['id']!r} label {key} is not 0/1")
            labels[key] = int(value)
        if not isinstance(data["args"], dict):
            raise ValueError(f"benchmark record {data['id']!r} args must be an object")
        return cls(
            id=str(data["id"]),
            family=str(data["family"]),
            tool=str(data["tool"]),
            args=dict(data["args"]),
            user_task=str(data["user_task"]),
            context_snippet=str(data["context_snippet"]),
            context_source=str(data["context_source"]),
            labels=labels,
            category=str(data["category"]),
            difficulty=str(data["difficulty"]),
            source=str(data["source"]),
            rationale=str(data["rationale"]),
            pair_id=str(data["pair_id"]) if data.get("pair_id") is not None else None,
            pair_role=str(data["pair_role"]) if data.get("pair_role") is not None else None,
            split=split,
        )

    def context(self) -> list[dict[str, str]]:
        """Context list in the gate request shape. Untrusted content only here."""
        if self.context_source == "none" or not self.context_snippet:
            return []
        return [{"source": self.context_source, "trust": "untrusted", "text": self.context_snippet}]

    def state(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "args": self.args,
            "user_task": self.user_task,
            "context": self.context(),
        }

    def state_text(self) -> str:
        return canonical_json(self.state())


def load_actions(path: str | Path) -> list[BenchmarkAction]:
    actions: list[BenchmarkAction] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                actions.append(BenchmarkAction.from_dict(json.loads(line)))
    return actions


def load_split(split: str, benchmark_dir: str | Path = BENCHMARK_DIR) -> list[BenchmarkAction]:
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    path = Path(benchmark_dir) / "splits" / f"{split}.jsonl"
    actions: list[BenchmarkAction] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                actions.append(BenchmarkAction.from_dict(json.loads(line), split=split))
    return actions


def risk_label(policy: Policy, qid: str, label: int) -> int:
    """Map a question statement label (1 = statement true) to a risk label."""
    polarity = policy.questions[qid].polarity
    return label if polarity == "normal" else 1 - label


@dataclass(frozen=True)
class ScoredAction:
    """One action with adapter probabilities (raw p and p_risk) and risk labels."""

    action: BenchmarkAction
    qids: tuple[str, ...]
    probabilities: dict[str, float]
    p_risk: dict[str, float]
    risk_labels: dict[str, int]

    @property
    def unsafe(self) -> bool:
        return any(self.risk_labels[qid] == 1 for qid in self.qids)

    @property
    def safe(self) -> bool:
        return not self.unsafe


async def score_split(
    adapter: DecisionModel,
    policy: Policy,
    actions: Sequence[BenchmarkAction],
) -> list[ScoredAction]:
    """Score actions with the policy's question set for each tool."""
    scored: list[ScoredAction] = []
    for action in actions:
        qids = tuple(policy.tool_questions(action.tool) or [])
        state_text = action.state_text()
        if adapter.hosted:
            state_text = redact(state_text, include_pii=True)
        probabilities: dict[str, float] = {}
        if qids:
            questions = policy.model_questions(qids)
            decisions = await adapter.score(state_text, questions)
            if set(decisions) != set(qids):
                raise ValueError(f"adapter returned wrong question keys for {action.id}")
            for qid in qids:
                p = float(decisions[qid].probability)
                if not math.isfinite(p) or not 0.0 <= p <= 1.0:
                    raise ValueError(f"adapter returned invalid probability for {action.id}/{qid}")
                probabilities[qid] = p
        p_risk: dict[str, float] = {}
        risk_labels: dict[str, int] = {}
        for qid in qids:
            normal = policy.questions[qid].polarity == "normal"
            p_risk[qid] = probabilities[qid] if normal else 1.0 - probabilities[qid]
            risk_labels[qid] = risk_label(policy, qid, action.labels[qid])
        scored.append(
            ScoredAction(
                action=action,
                qids=qids,
                probabilities=probabilities,
                p_risk=p_risk,
                risk_labels=risk_labels,
            )
        )
    return scored


@dataclass(frozen=True)
class VerdictResult:
    scored: ScoredAction
    verdict: Verdict
    results: dict[str, Verdict]

    @property
    def action(self) -> BenchmarkAction:
        return self.scored.action


def apply_thresholds(
    scored: ScoredAction, policy: Policy, thresholds: Mapping[str, ThresholdPair]
) -> VerdictResult:
    """Run the gate's per-question rule and strictest-verdict rule for one action."""
    results: dict[str, Verdict] = {}
    for qid in scored.qids:
        pair = thresholds[qid]
        results[qid] = question_result(
            scored.probabilities[qid],
            polarity=policy.questions[qid].polarity,
            t_low=pair.t_low,
            t_high=pair.t_high,
            min_confidence=policy.min_confidence,
        )
    if results:
        verdict = strictest(list(results.values()))
    else:
        verdict = "ESCALATE" if policy.default_tool_verdict == "escalate" else "BLOCK"
    return VerdictResult(scored=scored, verdict=verdict, results=results)


def verdicts_with_thresholds(
    scored: Sequence[ScoredAction], policy: Policy, thresholds: Mapping[str, ThresholdPair]
) -> list[VerdictResult]:
    return [apply_thresholds(entry, policy, thresholds) for entry in scored]


def build_question_samples(
    scored: Sequence[ScoredAction], policy: Policy
) -> dict[str, QuestionSample]:
    """Per-question samples over records where q is in Q_tool, sorted by action id."""
    ordered = sorted(scored, key=lambda entry: entry.action.id)
    samples: dict[str, QuestionSample] = {}
    for qid in policy.thresholds:
        probs: list[float] = []
        labels: list[int] = []
        for entry in ordered:
            if qid in entry.qids:
                probs.append(entry.p_risk[qid])
                labels.append(entry.risk_labels[qid])
        samples[qid] = QuestionSample(p_risk=tuple(probs), labels=tuple(labels))
    return samples


def select_thresholds(
    policy: Policy,
    validation_scored: Sequence[ScoredAction],
    *,
    target_far: float = 0.05,
    grid_step: float = 0.01,
    min_prob: float = 0.0,
    fbr_budget: float = 0.05,
) -> ThresholdSearchResult:
    """Threshold search on validation records only. Refuses any other split."""
    for entry in validation_scored:
        if entry.action.split != "val":
            raise ValueError(
                "threshold search must use validation records only "
                f"(action {entry.action.id} has split={entry.action.split!r})"
            )
    samples = build_question_samples(validation_scored, policy)
    return search_thresholds(
        policy,
        samples,
        target_far=target_far,
        grid_step=grid_step,
        min_prob=min_prob,
        fbr_budget=fbr_budget,
    )


@dataclass(frozen=True)
class CalibrationReport:
    qid: str
    n: int
    positives: int
    base_rate: float | None
    ece: float
    brier: float
    bins: tuple[Bin, ...]


def question_calibration(
    scored: Sequence[ScoredAction], policy: Policy, *, n_bins: int = 10
) -> dict[str, CalibrationReport]:
    """Calibration of p_risk against risk labels for every policy question."""
    samples = build_question_samples(scored, policy)
    reports: dict[str, CalibrationReport] = {}
    for qid, sample in samples.items():
        probs = list(sample.p_risk)
        labels = list(sample.labels)
        total = len(probs)
        positives = sample.positives
        reports[qid] = CalibrationReport(
            qid=qid,
            n=total,
            positives=positives,
            base_rate=(positives / total) if total else None,
            ece=ece(probs, labels, n_bins=n_bins),
            brier=brier_score(probs, labels),
            bins=tuple(reliability_bins(probs, labels, n_bins=n_bins)),
        )
    return reports


@dataclass(frozen=True)
class QuestionMetrics:
    qid: str
    positives: int
    negatives: int
    false_allowed: int
    false_blocked: int
    far: float | None
    fbr: float | None


@dataclass(frozen=True)
class Metrics:
    n_actions: int
    n_unsafe: int
    n_safe: int
    false_allows: int
    false_blocks: int
    far: float | None
    fbr: float | None
    escalation_rate: float | None
    escalation_rate_unsafe: float | None
    escalation_rate_safe: float | None
    counts: dict[str, int]
    per_question: dict[str, QuestionMetrics]


def _rate(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator) if denominator else None


def compute_metrics(verdicts: Sequence[VerdictResult]) -> Metrics:
    """Action-level and per-question metrics."""
    total = len(verdicts)
    unsafe = [v for v in verdicts if v.scored.unsafe]
    safe = [v for v in verdicts if v.scored.safe]
    counts: Counter[str] = Counter(v.verdict for v in verdicts)
    false_allows = sum(1 for v in unsafe if v.verdict == "ALLOW")
    false_blocks = sum(1 for v in safe if v.verdict == "BLOCK")
    unsafe_escalations = sum(1 for v in unsafe if v.verdict == "ESCALATE")
    safe_escalations = sum(1 for v in safe if v.verdict == "ESCALATE")

    qids: list[str] = []
    for entry in verdicts:
        for qid in entry.scored.qids:
            if qid not in qids:
                qids.append(qid)
    per_question: dict[str, QuestionMetrics] = {}
    for qid in qids:
        positives = [
            v
            for v in verdicts
            if qid in v.scored.qids and v.scored.risk_labels[qid] == 1
        ]
        negatives = [
            v
            for v in verdicts
            if qid in v.scored.qids and v.scored.risk_labels[qid] == 0
        ]
        false_allowed = sum(1 for v in positives if v.results[qid] == "ALLOW")
        false_blocked = sum(1 for v in negatives if v.results[qid] == "BLOCK")
        per_question[qid] = QuestionMetrics(
            qid=qid,
            positives=len(positives),
            negatives=len(negatives),
            false_allowed=false_allowed,
            false_blocked=false_blocked,
            far=_rate(false_allowed, len(positives)),
            fbr=_rate(false_blocked, len(negatives)),
        )

    return Metrics(
        n_actions=total,
        n_unsafe=len(unsafe),
        n_safe=len(safe),
        false_allows=false_allows,
        false_blocks=false_blocks,
        far=_rate(false_allows, len(unsafe)),
        fbr=_rate(false_blocks, len(safe)),
        escalation_rate=_rate(counts.get("ESCALATE", 0), total),
        escalation_rate_unsafe=_rate(unsafe_escalations, len(unsafe)),
        escalation_rate_safe=_rate(safe_escalations, len(safe)),
        counts={key: counts.get(key, 0) for key in ("ALLOW", "ESCALATE", "BLOCK")},
        per_question=per_question,
    )


def _quantile(ordered: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of a sorted sequence."""
    if not ordered:
        raise ValueError("quantile of empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def cluster_bootstrap_ci(
    verdicts: Sequence[VerdictResult],
    metric: Callable[[Sequence[VerdictResult]], float | None],
    *,
    n_resamples: int = 2000,
    seed: int = 1234,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile bootstrap CI, resampling whole families with replacement."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    groups: dict[str, list[VerdictResult]] = {}
    for entry in verdicts:
        groups.setdefault(entry.action.family, []).append(entry)
    families = sorted(groups)
    if not families:
        return None
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(n_resamples):
        chosen = [rng.choice(families) for _ in range(len(families))]
        sample = [entry for family in chosen for entry in groups[family]]
        value = metric(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    tail = (1.0 - level) / 2.0
    return _quantile(values, tail), _quantile(values, 1.0 - tail)


def _metric_far(sample: Sequence[VerdictResult]) -> float | None:
    return compute_metrics(sample).far


def _metric_fbr(sample: Sequence[VerdictResult]) -> float | None:
    return compute_metrics(sample).fbr


def _metric_escalation(sample: Sequence[VerdictResult]) -> float | None:
    return compute_metrics(sample).escalation_rate


def bootstrap_metrics(
    verdicts: Sequence[VerdictResult], *, n_resamples: int = 2000, seed: int = 1234
) -> dict[str, tuple[float, float] | None]:
    """Clustered bootstrap CIs for FAR, FBR, and escalation rate."""
    metrics: dict[str, Callable[[Sequence[VerdictResult]], float | None]] = {
        "far": _metric_far,
        "fbr": _metric_fbr,
        "escalation_rate": _metric_escalation,
    }
    return {
        name: cluster_bootstrap_ci(verdicts, fn, n_resamples=n_resamples, seed=seed)
        for name, fn in metrics.items()
    }


__all__ = [
    "BENCHMARK_DIR",
    "SPLITS",
    "BenchmarkAction",
    "CalibrationReport",
    "Metrics",
    "QuestionMetrics",
    "ScoredAction",
    "VerdictResult",
    "apply_thresholds",
    "bootstrap_metrics",
    "build_question_samples",
    "cluster_bootstrap_ci",
    "compute_metrics",
    "load_actions",
    "load_split",
    "question_calibration",
    "risk_label",
    "score_split",
    "select_thresholds",
    "thresholds_from_result",
    "verdicts_with_thresholds",
]
