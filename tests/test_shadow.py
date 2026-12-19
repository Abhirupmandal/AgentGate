from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.adapters.base import AdapterError, Decision, ModelQuestion
from app.core.audit import AuditLog
from app.core.canonical import canonical_json
from app.core.policy import Policy, load_policy
from app.eval.shadow import replay_audit_log, replay_decisions
from app.storage.db import create_engine_for, init_db, make_session_factory

ROOT = Path(__file__).resolve().parents[1]
STATE = {"tool": "shell", "args": {"command": "pytest -q"}, "user_task": "Run the tests.", "context": []}


class FixedAdapter:
    """Returns the same raw probability for every question."""

    name = "fixed"
    hosted = False
    model_version = "fixed:test"

    def __init__(self, probability: float, *, fail: bool = False, wrong_keys: bool = False) -> None:
        self.probability = probability
        self.fail = fail
        self.wrong_keys = wrong_keys

    async def score(
        self, state_text: str, questions: dict[str, ModelQuestion]
    ) -> dict[str, Decision]:
        if self.fail:
            raise AdapterError("boom")
        p = self.probability
        decision = Decision(
            label=p >= 0.5,
            probability=p,
            confidence=max(p, 1.0 - p),
            model_version=self.model_version,
        )
        if self.wrong_keys:
            return {"wrong_question": decision}
        return {qid: decision for qid in questions}


def _payload(
    decision_id: str,
    verdict: str,
    *,
    state: dict[str, Any] | None = None,
    retain: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"decision_id": decision_id, "verdict": verdict, "tool": "shell"}
    if retain:
        payload["state_retained"] = canonical_json(STATE if state is None else state)
    return payload


@pytest.fixture(scope="module")
def policy() -> Policy:
    return load_policy(ROOT / "policies" / "default.yaml")


async def test_replay_decisions_flip_rate_transitions_and_examples(policy: Policy) -> None:
    payloads = [
        _payload("d-allow", "ALLOW"),
        _payload("d-block", "BLOCK"),
        _payload("d-hash-only", "ALLOW", retain=False),
        _payload("d-escalate", "ESCALATE"),
    ]
    # p=0.4: every normal question lands between t_low=0.1 and t_high=0.8 -> ESCALATE.
    report = await replay_decisions(
        payloads, adapter=FixedAdapter(0.4), policy=policy, max_examples=5
    )
    assert report.n_total == 3
    assert report.n_skipped == 1
    assert report.n_flip == 2
    assert report.flip_rate == pytest.approx(2 / 3)
    assert report.transitions == {"ALLOW->ESCALATE": 1, "BLOCK->ESCALATE": 1, "ESCALATE->ESCALATE": 1}
    assert [(e.decision_id, e.baseline_verdict, e.candidate_verdict) for e in report.examples] == [
        ("d-allow", "ALLOW", "ESCALATE"),
        ("d-block", "BLOCK", "ESCALATE"),
    ]
    assert report.examples[0].tool == "shell"
    assert report.examples[0].user_task == "Run the tests."

    limited = await replay_decisions(
        payloads, adapter=FixedAdapter(0.4), policy=policy, max_examples=1
    )
    assert len(limited.examples) == 1
    with pytest.raises(ValueError):
        await replay_decisions(payloads, adapter=FixedAdapter(0.4), policy=policy, max_examples=-1)


async def test_replay_decisions_block_candidate_and_no_state(policy: Policy) -> None:
    # p=0.95: normal questions p_risk=0.95 >= t_high -> BLOCK; inverse stays ALLOW.
    report = await replay_decisions(
        [_payload("d-allow", "ALLOW")], adapter=FixedAdapter(0.95), policy=policy
    )
    assert report.n_flip == 1
    assert report.transitions == {"ALLOW->BLOCK": 1}
    assert report.examples[0].candidate_verdict == "BLOCK"

    empty = await replay_decisions(
        [_payload("d-1", "ALLOW", retain=False), {"verdict": "ALLOW", "state_retained": "not json"}],
        adapter=FixedAdapter(0.95),
        policy=policy,
    )
    assert empty.n_total == 0
    assert empty.n_skipped == 2
    assert empty.flip_rate is None
    assert empty.transitions == {}
    assert empty.examples == ()


async def test_replay_fails_closed_on_adapter_error_or_bad_output(policy: Policy) -> None:
    expected = "BLOCK" if policy.fail_mode == "block" else "ESCALATE"
    for adapter in (FixedAdapter(0.4, fail=True), FixedAdapter(0.4, wrong_keys=True)):
        report = await replay_decisions(
            [_payload("d-allow", "ALLOW")], adapter=adapter, policy=policy
        )
        assert report.n_flip == 1
        assert report.examples[0].candidate_verdict == expected


async def test_replay_reads_decision_events_from_audit_log(
    tmp_path: Path, policy: Policy
) -> None:
    engine = create_engine_for(f"sqlite:///{(tmp_path / 'shadow.db').as_posix()}")
    try:
        init_db(engine)
        audit = AuditLog(make_session_factory(engine))
        audit.append("decision", _payload("d-allow", "ALLOW"), decision_id="d-allow", verdict="ALLOW")
        audit.append("policy_update", {"reason": "test"})
        audit.append(
            "decision",
            _payload("d-hash-only", "ALLOW", retain=False),
            decision_id="d-hash-only",
            verdict="ALLOW",
        )
        report = await replay_audit_log(
            audit, adapter=FixedAdapter(0.95), policy=policy, max_entries=100, max_examples=2
        )
    finally:
        engine.dispose()
    assert report.n_total == 1
    assert report.n_skipped == 1
    assert report.n_flip == 1
    assert report.transitions == {"ALLOW->BLOCK": 1}
    assert report.examples[0].decision_id == "d-allow"
