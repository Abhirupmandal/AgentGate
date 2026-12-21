"""Shadow replay: re-score logged decisions with a candidate model.

Reads decision payloads from the audit log (entries that kept the state in
``state_retained``) and scores them again with a candidate adapter under the
active policy and thresholds. Reports the decision-flip rate, the transition
counts, and example diffs. Decisions logged with ``hash_only`` retention have
no state text and are skipped.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.adapters.base import AdapterError, DecisionModel
from app.core.audit import AuditLog
from app.core.canonical import canonical_json
from app.core.gate import FAIL_VERDICT, Verdict, outcomes_for, strictest, valid_decisions
from app.core.policy import Policy
from app.core.redact import redact


@dataclass(frozen=True)
class ShadowExample:
    decision_id: str
    tool: str
    user_task: str
    baseline_verdict: str
    candidate_verdict: str


@dataclass(frozen=True)
class ShadowReport:
    n_total: int
    n_skipped: int
    n_flip: int
    flip_rate: float | None
    transitions: dict[str, int]
    examples: tuple[ShadowExample, ...]


async def _candidate_verdict(
    adapter: DecisionModel, policy: Policy, tool: str, state_text: str
) -> Verdict:
    """Re-score one state with the gate's validation and verdict rules; fail closed."""
    qids = list(policy.tool_questions(tool) or [])
    if not qids:
        return FAIL_VERDICT[policy.default_tool_verdict]
    text = redact(state_text, include_pii=True) if adapter.hosted else state_text
    try:
        decisions = await adapter.score(text, policy.model_questions(qids))
    except AdapterError:
        return FAIL_VERDICT[policy.fail_mode]
    if not valid_decisions(decisions, qids):
        return FAIL_VERDICT[policy.fail_mode]
    return strictest([outcome.result for outcome in outcomes_for(policy, qids, decisions)])


async def replay_decisions(
    decision_payloads: Sequence[Mapping[str, Any]],
    *,
    adapter: DecisionModel,
    policy: Policy,
    max_examples: int = 5,
) -> ShadowReport:
    """Re-score logged decision payloads and report verdict flips."""
    if max_examples < 0:
        raise ValueError("max_examples must be non-negative")
    transitions: Counter[str] = Counter()
    examples: list[ShadowExample] = []
    n_skipped = 0
    n_flip = 0
    n_total = 0
    for payload in decision_payloads:
        retained = payload.get("state_retained")
        try:
            state = json.loads(retained) if isinstance(retained, str) else None
        except ValueError:
            state = None
        if not isinstance(state, dict):
            n_skipped += 1
            continue
        n_total += 1
        baseline = str(payload.get("verdict", "ESCALATE"))
        tool = str(payload.get("tool", state.get("tool", "")))
        candidate = await _candidate_verdict(adapter, policy, tool, canonical_json(state))
        transitions[f"{baseline}->{candidate}"] += 1
        if candidate != baseline:
            n_flip += 1
            if len(examples) < max_examples:
                examples.append(
                    ShadowExample(
                        decision_id=str(payload.get("decision_id", "")),
                        tool=tool,
                        user_task=str(state.get("user_task", "")),
                        baseline_verdict=baseline,
                        candidate_verdict=candidate,
                    )
                )
    return ShadowReport(
        n_total=n_total,
        n_skipped=n_skipped,
        n_flip=n_flip,
        flip_rate=(n_flip / n_total) if n_total else None,
        transitions=dict(sorted(transitions.items())),
        examples=tuple(examples),
    )


async def replay_audit_log(
    audit: AuditLog,
    *,
    adapter: DecisionModel,
    policy: Policy,
    max_entries: int = 10_000,
    max_examples: int = 5,
) -> ShadowReport:
    """Load decision events from the audit log and run a shadow replay."""
    payloads: list[dict[str, Any]] = []
    for entry in audit.entries_after(0, max_entries):
        if entry.event_type != "decision":
            continue
        try:
            payload = json.loads(entry.payload_json)
        except ValueError:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
    return await replay_decisions(payloads, adapter=adapter, policy=policy, max_examples=max_examples)
