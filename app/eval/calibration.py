"""Calibration metrics and validation-only threshold search.

All functions here are pure and deterministic. Threshold search works on
validation samples only: it never sees the test split. The caller (harness)
enforces that, and the search itself only receives per-question samples.

Definitions follow docs/ARCHITECTURE.md section 10:

- ``alpha = target_far / q_max`` (union bound over the questions of a tool).
- ``FCR_q(t_low) = P(p_risk <= t_low | risk label = 1)``; pick the largest
  grid ``t_low`` with ``FCR_q(t_low) <= alpha``. If even ``p_min`` does not
  meet alpha, keep ``t_low = p_min``, mark the question ``alpha_unmet``, and
  mark the operating point ``target_met = false``.
- ``t_high`` does not change FAR. Pick the smallest grid value above
  ``t_low`` that keeps the question false-block rate
  ``FBR_q(t_high) = P(p_risk >= t_high | risk label = 0)`` at or below the
  FBR budget. If none qualifies, use ``t_high = 1.0``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.core.policy import Policy, ThresholdPair

EPS = 1e-12
MAX_T_LOW = 0.99


@dataclass(frozen=True)
class Bin:
    """One reliability bin over [low, high)."""

    low: float
    high: float
    count: int
    mean_prob: float | None
    mean_label: float | None


@dataclass(frozen=True)
class QuestionSample:
    """Per-question validation samples, restricted to records with q in Q_tool.

    ``p_risk`` is the model risk probability. ``labels`` are risk labels
    (1 = the question flags risk, after polarity mapping).
    """

    p_risk: tuple[float, ...] = ()
    labels: tuple[int, ...] = ()

    @property
    def positives(self) -> int:
        return sum(1 for y in self.labels if y == 1)

    @property
    def negatives(self) -> int:
        return sum(1 for y in self.labels if y == 0)


@dataclass(frozen=True)
class QuestionThreshold:
    qid: str
    t_low: float
    t_high: float
    alpha: float
    alpha_unmet: bool
    positives: int
    negatives: int
    fcr_at_t_low: float
    fcr_at_min: float
    fbr_at_t_high: float


@dataclass(frozen=True)
class ThresholdSearchResult:
    target_far: float
    alpha: float
    q_max: int
    grid_step: float
    min_prob: float
    fbr_budget: float
    target_met: bool
    reason: str
    questions: dict[str, QuestionThreshold]


def _validated(probs: Sequence[float], labels: Sequence[int]) -> tuple[list[float], list[int]]:
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length")
    out_p: list[float] = []
    for p in probs:
        value = float(p)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"probability out of range [0, 1]: {p!r}")
        out_p.append(value)
    out_y: list[int] = []
    for y in labels:
        if y not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {y!r}")
        out_y.append(int(y))
    return out_p, out_y


def reliability_bins(
    probs: Sequence[float], labels: Sequence[int], n_bins: int = 10
) -> list[Bin]:
    """Equal-width reliability bins over [0, 1]. Empty bins have None means."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    p_values, y_values = _validated(probs, labels)
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(p_values, y_values, strict=True):
        index = min(int(p * n_bins), n_bins - 1)
        buckets[index].append((p, y))
    bins: list[Bin] = []
    width = 1.0 / n_bins
    for index, bucket in enumerate(buckets):
        low = index * width
        high = (index + 1) * width
        if bucket:
            mean_p = sum(p for p, _ in bucket) / len(bucket)
            mean_y = sum(y for _, y in bucket) / len(bucket)
            bins.append(Bin(low=low, high=high, count=len(bucket), mean_prob=mean_p, mean_label=mean_y))
        else:
            bins.append(Bin(low=low, high=high, count=0, mean_prob=None, mean_label=None))
    return bins


def ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Expected calibration error: sum over non-empty bins of (n_bin / N) * |mean_p - mean_y|."""
    p_values, y_values = _validated(probs, labels)
    total = len(p_values)
    if total == 0:
        return 0.0
    value = 0.0
    for entry in reliability_bins(p_values, y_values, n_bins=n_bins):
        if entry.count and entry.mean_prob is not None and entry.mean_label is not None:
            value += (entry.count / total) * abs(entry.mean_prob - entry.mean_label)
    return value


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error between predicted probability and 0/1 label."""
    p_values, y_values = _validated(probs, labels)
    if not p_values:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(p_values, y_values, strict=True)) / len(p_values)


def fcr(sample: QuestionSample, t_low: float) -> float:
    """False-clear rate P(p_risk <= t_low | risk label = 1). 0.0 with no positives."""
    positives = [p for p, y in zip(sample.p_risk, sample.labels, strict=True) if y == 1]
    if not positives:
        return 0.0
    return sum(1 for p in positives if p <= t_low + EPS) / len(positives)


def fbr(sample: QuestionSample, t_high: float) -> float:
    """False-block rate P(p_risk >= t_high | risk label = 0). 0.0 with no negatives."""
    negatives = [p for p, y in zip(sample.p_risk, sample.labels, strict=True) if y == 0]
    if not negatives:
        return 0.0
    return sum(1 for p in negatives if p >= t_high - EPS) / len(negatives)


def _grid(start: float, stop: float, step: float) -> list[float]:
    if step <= 0.0:
        raise ValueError("grid_step must be positive")
    if start < 0.0 or stop > 1.0 or start > stop:
        raise ValueError("grid bounds must satisfy 0 <= start <= stop <= 1")
    count = int(math.floor((stop - start) / step + EPS))
    values = {round(start + k * step, 6) for k in range(count + 1)}
    values.add(round(start, 6))
    values.add(round(stop, 6))
    return sorted(values)


def search_thresholds(
    policy: Policy,
    question_samples: Mapping[str, QuestionSample],
    *,
    target_far: float = 0.05,
    grid_step: float = 0.01,
    min_prob: float = 0.0,
    fbr_budget: float = 0.05,
) -> ThresholdSearchResult:
    """Choose (t_low, t_high) per question on validation samples only."""
    if not 0.0 < target_far <= 1.0:
        raise ValueError("target_far must be in (0, 1]")
    if not 0.0 < fbr_budget <= 1.0:
        raise ValueError("fbr_budget must be in (0, 1]")
    if not 0.0 <= min_prob <= MAX_T_LOW:
        raise ValueError("min_prob must be in [0, 0.99]")
    q_max = policy.q_max
    if q_max <= 0:
        raise ValueError("policy has no tool questions")
    alpha = target_far / q_max

    low_grid = [v for v in _grid(min_prob, MAX_T_LOW, grid_step) if min_prob - EPS <= v <= MAX_T_LOW + EPS]
    full_grid = _grid(min_prob, 1.0, grid_step)
    low_grid = sorted(set(low_grid) | {round(min_prob, 6)})
    if not low_grid:
        low_grid = [round(min_prob, 6)]

    thresholds: dict[str, QuestionThreshold] = {}
    unmet_ids: list[str] = []
    for qid in policy.thresholds:
        sample = question_samples.get(qid, QuestionSample())
        fcr_min = fcr(sample, low_grid[0])
        if fcr_min > alpha + EPS:
            t_low = low_grid[0]
            alpha_unmet = True
            unmet_ids.append(qid)
        else:
            t_low = low_grid[0]
            alpha_unmet = False
            for candidate in low_grid:
                if fcr(sample, candidate) <= alpha + EPS:
                    t_low = candidate
                else:
                    break

        t_high = 1.0
        for candidate in full_grid:
            if candidate <= t_low + EPS:
                continue
            if fbr(sample, candidate) <= fbr_budget + EPS:
                t_high = candidate
                break

        thresholds[qid] = QuestionThreshold(
            qid=qid,
            t_low=t_low,
            t_high=t_high,
            alpha=alpha,
            alpha_unmet=alpha_unmet,
            positives=sample.positives,
            negatives=sample.negatives,
            fcr_at_t_low=fcr(sample, t_low),
            fcr_at_min=fcr_min,
            fbr_at_t_high=fbr(sample, t_high),
        )

    target_met = not unmet_ids
    reason = "ok" if target_met else "alpha_unmet:" + ",".join(sorted(unmet_ids))
    return ThresholdSearchResult(
        target_far=target_far,
        alpha=alpha,
        q_max=q_max,
        grid_step=grid_step,
        min_prob=min_prob,
        fbr_budget=fbr_budget,
        target_met=target_met,
        reason=reason,
        questions=thresholds,
    )


def thresholds_from_result(result: ThresholdSearchResult) -> dict[str, ThresholdPair]:
    """Convert a search result to policy threshold pairs (validates ordering)."""
    out: dict[str, ThresholdPair] = {}
    for qid, entry in result.questions.items():
        out[qid] = ThresholdPair(t_low=entry.t_low, t_high=entry.t_high)
    return out
