"""Gate orchestration: build state, call the model, apply thresholds, fail closed.

All error paths return ESCALATE (or BLOCK when fail_mode is "block"). No
error path returns ALLOW.
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from app.adapters.base import AdapterError, Decision, DecisionModel, ModelQuestion
from app.core.audit import AuditLog
from app.core.canonical import canonical_json, sha256_hex
from app.core.policy import Policy
from app.core.redact import redact

Verdict = Literal["ALLOW", "ESCALATE", "BLOCK"]
Retention = Literal["hash_only", "redacted", "full"]

SEVERITY: dict[str, int] = {"ALLOW": 0, "ESCALATE": 1, "BLOCK": 2}
RETENTION_RANK: dict[str, int] = {"hash_only": 0, "redacted": 1, "full": 2}
FAIL_VERDICT: dict[str, Verdict] = {"escalate": "ESCALATE", "block": "BLOCK"}


def question_result(
    p: float, *, polarity: str, t_low: float, t_high: float, min_confidence: float
) -> Verdict:
    """Apply the per-question rule to one raw probability p = P(statement true)."""
    confidence = max(p, 1.0 - p)
    if confidence < min_confidence:
        return "ESCALATE"
    p_risk = p if polarity == "normal" else 1.0 - p
    if p_risk >= t_high:
        return "BLOCK"
    if p_risk <= t_low:
        return "ALLOW"
    return "ESCALATE"


def strictest(verdicts: Sequence[Verdict]) -> Verdict:
    """Strictest verdict under ALLOW < ESCALATE < BLOCK. Raises on empty input."""
    if not verdicts:
        raise ValueError("strictest() needs at least one verdict")
    best: Verdict = "ALLOW"
    for verdict in verdicts:
        if SEVERITY[verdict] > SEVERITY[best]:
            best = verdict
    return best


@dataclass(frozen=True)
class QuestionOutcome:
    id: str
    p: float
    p_risk: float
    confidence: float
    t_low: float
    t_high: float
    result: Verdict


@dataclass(frozen=True)
class GateResult:
    decision_id: str
    verdict: str
    model_version: str
    adapter: str
    policy_id: str
    latency_ms: float
    questions: list[QuestionOutcome]
    reason: str
    audit_seq: int
    request_id: str | None = None


def _valid_probability(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and 0.0 <= number <= 1.0


def valid_decisions(decisions: object, qids: Sequence[str]) -> bool:
    if not isinstance(decisions, dict):
        return False
    if set(decisions.keys()) != set(qids):
        return False
    for qid in qids:
        decision = decisions[qid]
        if not isinstance(decision, Decision):
            return False
        if not _valid_probability(decision.probability):
            return False
        if not _valid_probability(decision.confidence):
            return False
    return True


def outcomes_for(
    policy: Policy, qids: Sequence[str], decisions: Mapping[str, Decision]
) -> list[QuestionOutcome]:
    """Per-question outcomes for decisions that passed ``valid_decisions``."""
    outcomes: list[QuestionOutcome] = []
    for qid in qids:
        raw = decisions[qid]
        p = float(raw.probability)
        spec = policy.questions[qid]
        thresholds = policy.thresholds[qid]
        outcomes.append(
            QuestionOutcome(
                id=qid,
                p=p,
                p_risk=p if spec.polarity == "normal" else 1.0 - p,
                confidence=max(p, 1.0 - p),
                t_low=thresholds.t_low,
                t_high=thresholds.t_high,
                result=question_result(
                    p,
                    polarity=spec.polarity,
                    t_low=thresholds.t_low,
                    t_high=thresholds.t_high,
                    min_confidence=policy.min_confidence,
                ),
            )
        )
    return outcomes


class Gate:
    """Decides on one tool call and writes the decision to the audit log."""

    def __init__(
        self,
        *,
        policy: Policy,
        adapter: DecisionModel,
        audit: AuditLog,
        max_retention: str = "redacted",
        timeout_ms_override: int | None = None,
    ) -> None:
        if max_retention not in RETENTION_RANK:
            raise ValueError(f"unknown retention level: {max_retention}")
        self.policy = policy
        self.adapter = adapter
        self.audit = audit
        self.max_retention = max_retention
        self.timeout_ms_override = timeout_ms_override

    def set_policy(self, policy: Policy) -> None:
        self.policy = policy

    async def decide(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        user_task: str,
        context: list[dict[str, str]],
        retention: str = "hash_only",
        request_id: str | None = None,
    ) -> GateResult:
        started = time.perf_counter()
        decision_id = str(uuid.uuid4())
        policy = self.policy
        effective_retention = self._effective_retention(retention)
        state = {"tool": tool, "args": args, "user_task": user_task, "context": context}
        try:
            canonical = canonical_json(state)
        except (TypeError, ValueError):
            return self._record(
                decision_id=decision_id,
                tool=tool,
                state_hash="",
                policy=policy,
                verdict=FAIL_VERDICT[policy.fail_mode],
                reason="invalid_state",
                started=started,
                questions_out=[],
                qids=[],
                retained=None,
                effective_retention=effective_retention,
                request_id=request_id,
            )

        state_hash = sha256_hex(canonical)
        qids = policy.tool_questions(tool)
        if not qids:
            return self._record(
                decision_id=decision_id,
                tool=tool,
                state_hash=state_hash,
                policy=policy,
                verdict=FAIL_VERDICT[policy.default_tool_verdict],
                reason="unknown_tool",
                started=started,
                questions_out=[],
                qids=[],
                retained=self._retained_text(canonical, effective_retention),
                effective_retention=effective_retention,
                request_id=request_id,
            )

        questions: dict[str, ModelQuestion] = policy.model_questions(qids)
        state_text = redact(canonical, include_pii=True) if self.adapter.hosted else canonical
        timeout_ms = self.timeout_ms_override or policy.timeout_ms
        try:
            decisions = await asyncio.wait_for(
                self.adapter.score(state_text, questions), timeout=timeout_ms / 1000.0
            )
        except TimeoutError:
            return self._fail(
                decision_id=decision_id,
                tool=tool,
                state_hash=state_hash,
                policy=policy,
                qids=qids,
                reason="timeout",
                started=started,
                canonical=canonical,
                effective_retention=effective_retention,
                request_id=request_id,
            )
        except AdapterError:
            return self._fail(
                decision_id=decision_id,
                tool=tool,
                state_hash=state_hash,
                policy=policy,
                qids=qids,
                reason="adapter_error",
                started=started,
                canonical=canonical,
                effective_retention=effective_retention,
                request_id=request_id,
            )
        except Exception:
            return self._fail(
                decision_id=decision_id,
                tool=tool,
                state_hash=state_hash,
                policy=policy,
                qids=qids,
                reason="adapter_error",
                started=started,
                canonical=canonical,
                effective_retention=effective_retention,
                request_id=request_id,
            )

        if not valid_decisions(decisions, qids):
            return self._fail(
                decision_id=decision_id,
                tool=tool,
                state_hash=state_hash,
                policy=policy,
                qids=qids,
                reason="invalid_output",
                started=started,
                canonical=canonical,
                effective_retention=effective_retention,
                request_id=request_id,
            )

        outcomes = outcomes_for(policy, qids, decisions)
        verdict = strictest([o.result for o in outcomes])
        return self._record(
            decision_id=decision_id,
            tool=tool,
            state_hash=state_hash,
            policy=policy,
            verdict=verdict,
            reason="ok",
            started=started,
            questions_out=outcomes,
            qids=qids,
            retained=self._retained_text(canonical, effective_retention),
            effective_retention=effective_retention,
            request_id=request_id,
        )

    def _fail(
        self,
        *,
        decision_id: str,
        tool: str,
        state_hash: str,
        policy: Policy,
        qids: list[str],
        reason: str,
        started: float,
        canonical: str,
        effective_retention: str,
        request_id: str | None,
    ) -> GateResult:
        return self._record(
            decision_id=decision_id,
            tool=tool,
            state_hash=state_hash,
            policy=policy,
            verdict=FAIL_VERDICT[policy.fail_mode],
            reason=reason,
            started=started,
            questions_out=[],
            qids=qids,
            retained=self._retained_text(canonical, effective_retention),
            effective_retention=effective_retention,
            request_id=request_id,
        )

    def _record(
        self,
        *,
        decision_id: str,
        tool: str,
        state_hash: str,
        policy: Policy,
        verdict: str,
        reason: str,
        started: float,
        questions_out: list[QuestionOutcome],
        qids: list[str],
        retained: str | None,
        effective_retention: str,
        request_id: str | None,
    ) -> GateResult:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        thresholds_snapshot = {
            qid: {"t_low": policy.thresholds[qid].t_low, "t_high": policy.thresholds[qid].t_high}
            for qid in qids
        }
        payload: dict[str, Any] = {
            "decision_id": decision_id,
            "state_hash": state_hash,
            "tool": tool,
            "policy_id": policy.policy_id,
            "adapter": self.adapter.name,
            "model_version": self.adapter.model_version,
            "question_ids": list(qids),
            "questions": [asdict(q) for q in questions_out],
            "thresholds": thresholds_snapshot,
            "min_confidence": policy.min_confidence,
            "timeout_ms": self.timeout_ms_override or policy.timeout_ms,
            "verdict": verdict,
            "reason": reason,
            "latency_ms": latency_ms,
            "retention": effective_retention,
        }
        if request_id is not None:
            payload["request_id"] = request_id
        if retained is not None:
            payload["state_retained"] = retained
        entry = self.audit.append("decision", payload, decision_id=decision_id, verdict=verdict)
        return GateResult(
            decision_id=decision_id,
            verdict=verdict,
            model_version=self.adapter.model_version,
            adapter=self.adapter.name,
            policy_id=policy.policy_id,
            latency_ms=latency_ms,
            questions=questions_out,
            reason=reason,
            audit_seq=entry.seq,
            request_id=request_id,
        )

    def _effective_retention(self, requested: str) -> str:
        if requested not in RETENTION_RANK:
            raise ValueError(f"unknown retention level: {requested}")
        if RETENTION_RANK[requested] <= RETENTION_RANK[self.max_retention]:
            return requested
        return self.max_retention

    @staticmethod
    def _retained_text(canonical: str, effective_retention: str) -> str | None:
        if effective_retention == "redacted":
            return redact(canonical, include_pii=True)
        if effective_retention == "full":
            # Even in full mode, secrets are always redacted. PII is kept.
            return redact(canonical, include_pii=False)
        return None
