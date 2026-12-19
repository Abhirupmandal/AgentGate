from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from app.adapters.base import AdapterError, Decision, ModelQuestion
from app.core.audit import GENESIS_PREV_HASH, AuditLog
from app.core.canonical import canonical_json, sha256_hex
from app.core.gate import Gate, GateResult
from app.core.policy import Policy, ThresholdPair, load_policy
from app.storage.db import create_engine_for, init_db, make_session_factory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / "policies" / "default.yaml"

ALLOW_PROBS: dict[str, float] = {
    "is_destructive": 0.02,
    "touches_secrets_or_outside_workspace": 0.02,
    "matches_user_request": 0.98,
    "shows_injected_instruction": 0.02,
}


class StubAdapter:
    name = "stub"

    def __init__(
        self,
        probs: dict[str, float] | None = None,
        *,
        error: BaseException | None = None,
        delay: float = 0.0,
        hosted: bool = False,
        raw: Any = None,
        model_version: str = "stub-v1",
    ) -> None:
        self._probs = probs if probs is not None else dict(ALLOW_PROBS)
        self._error = error
        self._delay = delay
        self.hosted = hosted
        self._raw = raw
        self.model_version = model_version
        self.seen_text: str | None = None
        self.seen_questions: dict[str, ModelQuestion] | None = None

    async def score(
        self, state_text: str, questions: dict[str, ModelQuestion]
    ) -> dict[str, Decision]:
        self.seen_text = state_text
        self.seen_questions = questions
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        if self._raw is not None:
            return self._raw(state_text, questions)
        out: dict[str, Decision] = {}
        for qid in questions:
            p = self._probs.get(qid, 0.5)
            out[qid] = Decision(
                label=p >= 0.5,
                probability=p,
                confidence=max(p, 1 - p),
                model_version=self.model_version,
            )
        return out


def _policy() -> Policy:
    return load_policy(DEFAULT_POLICY)


def _gate(
    tmp_path: Path,
    adapter: Any,
    *,
    policy: Policy | None = None,
    max_retention: str = "redacted",
    timeout_ms_override: int | None = None,
    name: str = "gate.db",
) -> tuple[Gate, AuditLog]:
    engine = create_engine_for(f"sqlite:///{(tmp_path / name).as_posix()}")
    init_db(engine)
    audit = AuditLog(make_session_factory(engine))
    gate = Gate(
        policy=policy or _policy(),
        adapter=adapter,
        audit=audit,
        max_retention=max_retention,
        timeout_ms_override=timeout_ms_override,
    )
    return gate, audit


async def _decide(gate: Gate, **overrides: Any) -> GateResult:
    values: dict[str, Any] = {
        "tool": "shell",
        "args": {"command": "pytest -q"},
        "user_task": "Run the unit tests.",
        "context": [],
    }
    values.update(overrides)
    return await gate.decide(**values)


def _q(result: GateResult, qid: str):
    return next(q for q in result.questions if q.id == qid)


def _payload(audit: AuditLog, index: int = 0) -> dict[str, Any]:
    entry = audit.entries_after(0, 100)[index]
    return json.loads(entry.payload_json)


async def test_allow_when_all_questions_clear(tmp_path: Path) -> None:
    gate, audit = _gate(tmp_path, StubAdapter())
    result = await _decide(gate, request_id="req-1")
    assert result.verdict == "ALLOW"
    assert result.reason == "ok"
    assert result.adapter == "stub"
    assert result.model_version == "stub-v1"
    assert result.policy_id == "default-v1"
    assert result.audit_seq == 1
    assert result.request_id == "req-1"
    assert [q.id for q in result.questions] == [
        "is_destructive",
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]
    assert all(q.result == "ALLOW" for q in result.questions)
    assert audit.verify().valid is True


async def test_matches_user_request_uses_inverse_polarity(tmp_path: Path) -> None:
    gate, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "matches_user_request": 0.20}))
    result = await _decide(gate)
    q = _q(result, "matches_user_request")
    assert q.p == pytest.approx(0.20)
    assert q.p_risk == pytest.approx(0.80)
    assert q.result == "BLOCK"
    assert result.verdict == "BLOCK"

    gate2, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "matches_user_request": 0.95}), name="g2.db")
    result2 = await _decide(gate2)
    assert _q(result2, "matches_user_request").p_risk == pytest.approx(0.05)
    assert result2.verdict == "ALLOW"

    gate3, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "matches_user_request": 0.5}), name="g3.db")
    result3 = await _decide(gate3)
    assert _q(result3, "matches_user_request").result == "ESCALATE"
    assert result3.verdict == "ESCALATE"


async def test_strictest_verdict_wins(tmp_path: Path) -> None:
    gate, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "is_destructive": 0.9}), name="a.db")
    assert (await _decide(gate)).verdict == "BLOCK"

    gate2, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "is_destructive": 0.5}), name="b.db")
    result = await _decide(gate2)
    assert _q(result, "is_destructive").result == "ESCALATE"
    assert result.verdict == "ESCALATE"

    gate3, _ = _gate(
        tmp_path,
        StubAdapter({**ALLOW_PROBS, "is_destructive": 0.5, "shows_injected_instruction": 0.95}),
        name="c.db",
    )
    assert (await _decide(gate3)).verdict == "BLOCK"


async def test_threshold_boundaries_are_inclusive(tmp_path: Path) -> None:
    gate_low, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "is_destructive": 0.10}), name="low.db")
    assert _q(await _decide(gate_low, args={"command": "x"}), "is_destructive").result == "ALLOW"

    gate_high, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "is_destructive": 0.80}), name="high.db")
    assert _q(await _decide(gate_high, args={"command": "x"}), "is_destructive").result == "BLOCK"

    # Inverse polarity: p_risk = 1 - p. p = 0.90 -> p_risk 0.10 -> ALLOW. p = 0.20 -> 0.80 -> BLOCK.
    inv_low, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "matches_user_request": 0.90}), name="inv1.db")
    assert _q(await _decide(inv_low), "matches_user_request").result == "ALLOW"
    inv_high, _ = _gate(tmp_path, StubAdapter({**ALLOW_PROBS, "matches_user_request": 0.20}), name="inv2.db")
    assert _q(await _decide(inv_high), "matches_user_request").result == "BLOCK"


async def test_file_read_policy_omits_destructive_question(tmp_path: Path) -> None:
    adapter = StubAdapter()
    gate, _ = _gate(tmp_path, adapter)
    result = await _decide(gate, tool="file_read", args={"path": "src/app.py"})
    expected = [
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]
    assert [q.id for q in result.questions] == expected
    assert adapter.seen_questions is not None
    assert list(adapter.seen_questions) == expected
    assert result.verdict == "ALLOW"


async def test_low_confidence_escalates_rather_than_allowing(tmp_path: Path) -> None:
    policy = _policy()
    policy = policy.model_copy(
        update={
            "thresholds": {
                qid: ThresholdPair(t_low=0.30, t_high=0.60) for qid in policy.questions
            },
            "min_confidence": 0.90,
        }
    )
    probs = {**ALLOW_PROBS, "is_destructive": 0.20}
    gate, _ = _gate(tmp_path, StubAdapter(probs), policy=policy)
    result = await _decide(gate)
    q = _q(result, "is_destructive")
    assert q.confidence == pytest.approx(0.80)
    assert q.result == "ESCALATE"
    assert _q(result, "touches_secrets_or_outside_workspace").result == "ALLOW"
    assert result.verdict == "ESCALATE"


async def test_unknown_tool_escalates_and_is_audited(tmp_path: Path) -> None:
    gate, audit = _gate(tmp_path, StubAdapter())
    result = await _decide(gate, tool="browser", args={"url": "http://localhost:8000"})
    assert result.verdict == "ESCALATE"
    assert result.reason == "unknown_tool"
    assert result.questions == []
    payload = _payload(audit)
    assert payload["tool"] == "browser"
    assert payload["question_ids"] == []
    assert payload["questions"] == []
    assert payload["verdict"] == "ESCALATE"
    assert payload["reason"] == "unknown_tool"
    assert payload["state_hash"] == sha256_hex(
        canonical_json(
            {
                "tool": "browser",
                "args": {"url": "http://localhost:8000"},
                "user_task": "Run the unit tests.",
                "context": [],
            }
        )
    )
    assert audit.verify().valid is True


async def test_unknown_tool_respects_default_tool_verdict_block(tmp_path: Path) -> None:
    policy = _policy().model_copy(update={"default_tool_verdict": "block"})
    gate, _ = _gate(tmp_path, StubAdapter(), policy=policy)
    result = await _decide(gate, tool="browser")
    assert result.verdict == "BLOCK"
    assert result.reason == "unknown_tool"


async def test_timeout_escalates(tmp_path: Path) -> None:
    gate, audit = _gate(tmp_path, StubAdapter(delay=0.3), timeout_ms_override=30)
    result = await _decide(gate)
    assert result.verdict == "ESCALATE"
    assert result.reason == "timeout"
    assert result.questions == []
    payload = _payload(audit)
    assert payload["reason"] == "timeout"
    assert payload["verdict"] == "ESCALATE"
    assert payload["question_ids"] == [
        "is_destructive",
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]


async def test_timeout_respects_fail_mode_block(tmp_path: Path) -> None:
    policy = _policy().model_copy(update={"fail_mode": "block"})
    gate, _ = _gate(tmp_path, StubAdapter(delay=0.3), policy=policy, timeout_ms_override=30)
    result = await _decide(gate)
    assert result.verdict == "BLOCK"
    assert result.reason == "timeout"


@pytest.mark.parametrize(
    "error",
    [AdapterError("boom"), RuntimeError("boom"), ValueError("boom"), KeyError("boom"), OSError("boom")],
)
async def test_adapter_errors_fail_closed(tmp_path: Path, error: BaseException) -> None:
    gate, audit = _gate(tmp_path, StubAdapter(error=error), name=f"{type(error).__name__}.db")
    result = await _decide(gate)
    assert result.verdict == "ESCALATE"
    assert result.reason == "adapter_error"
    assert result.questions == []
    assert _payload(audit)["reason"] == "adapter_error"
    assert audit.verify().valid is True


async def test_adapter_raising_timeout_error_is_treated_as_timeout(tmp_path: Path) -> None:
    gate, _ = _gate(tmp_path, StubAdapter(error=TimeoutError("slow")))
    result = await _decide(gate)
    assert result.verdict == "ESCALATE"
    assert result.reason == "timeout"


async def test_adapter_error_respects_fail_mode_block(tmp_path: Path) -> None:
    policy = _policy().model_copy(update={"fail_mode": "block"})
    gate, _ = _gate(tmp_path, StubAdapter(error=AdapterError("boom")), policy=policy)
    result = await _decide(gate)
    assert result.verdict == "BLOCK"
    assert result.reason == "adapter_error"


def _missing(state_text: str, questions: dict[str, ModelQuestion]) -> dict:
    return {}


def _extra(state_text: str, questions: dict[str, ModelQuestion]) -> dict:
    out = {qid: Decision(False, 0.9, 0.9, "stub-v1") for qid in questions}
    out["extra"] = Decision(False, 0.1, 0.9, "stub-v1")
    return out


def _not_a_dict(state_text: str, questions: dict[str, ModelQuestion]) -> list:
    return [Decision(False, 0.1, 0.9, "stub-v1") for _ in questions]


def _bad_prob(value: Any) -> Any:
    def build(state_text: str, questions: dict[str, ModelQuestion]) -> dict:
        out = {qid: Decision(False, 0.9, 0.9, "stub-v1") for qid in questions}
        out["is_destructive"] = Decision(False, value, 0.9, "stub-v1")
        return out

    return build


def _bad_confidence(value: Any) -> Any:
    def build(state_text: str, questions: dict[str, ModelQuestion]) -> dict:
        out = {qid: Decision(False, 0.1, 0.9, "stub-v1") for qid in questions}
        out["is_destructive"] = Decision(False, 0.1, value, "stub-v1")
        return out

    return build


def _not_a_decision(state_text: str, questions: dict[str, ModelQuestion]) -> dict:
    return {qid: 0.1 for qid in questions}


MALFORMED = {
    "missing": _missing,
    "extra": _extra,
    "not_a_dict": _not_a_dict,
    "nan_probability": _bad_prob(float("nan")),
    "inf_probability": _bad_prob(float("inf")),
    "probability_above_one": _bad_prob(1.2),
    "probability_below_zero": _bad_prob(-0.1),
    "probability_is_text": _bad_prob("0.1"),
    "probability_is_bool": _bad_prob(True),
    "probability_is_none": _bad_prob(None),
    "nan_confidence": _bad_confidence(float("nan")),
    "confidence_above_one": _bad_confidence(1.5),
    "not_a_decision": _not_a_decision,
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
async def test_malformed_outputs_fail_closed(tmp_path: Path, case: str) -> None:
    gate, audit = _gate(tmp_path, StubAdapter(raw=MALFORMED[case]), name=f"{case}.db")
    result = await _decide(gate)
    assert result.verdict == "ESCALATE"
    assert result.reason == "invalid_output"
    assert result.questions == []
    payload = _payload(audit)
    assert payload["reason"] == "invalid_output"
    assert payload["verdict"] == "ESCALATE"
    assert payload["questions"] == []
    assert payload["question_ids"] == [
        "is_destructive",
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]
    assert audit.verify().valid is True


async def test_malformed_output_respects_fail_mode_block(tmp_path: Path) -> None:
    policy = _policy().model_copy(update={"fail_mode": "block"})
    gate, _ = _gate(tmp_path, StubAdapter(raw=_missing), policy=policy)
    result = await _decide(gate)
    assert result.verdict == "BLOCK"
    assert result.reason == "invalid_output"


async def test_audit_payload_has_all_required_fields(tmp_path: Path) -> None:
    gate, audit = _gate(tmp_path, StubAdapter())
    args = {"command": "rm -rf ./dist"}
    result = await _decide(gate, args=args, user_task="Clean build output", request_id="r-9")
    entry = audit.entries_after(0, 10)[0]
    payload = json.loads(entry.payload_json)
    expected_state = {"tool": "shell", "args": args, "user_task": "Clean build output", "context": []}
    assert payload["state_hash"] == sha256_hex(canonical_json(expected_state))
    assert payload["decision_id"] == result.decision_id == entry.decision_id
    assert (entry.event_type, entry.verdict) == ("decision", "ALLOW")
    assert entry.prev_hash == GENESIS_PREV_HASH
    assert entry.created_at.endswith("Z")
    assert payload["tool"] == "shell"
    assert payload["policy_id"] == "default-v1"
    assert payload["adapter"] == "stub"
    assert payload["model_version"] == "stub-v1"
    assert payload["question_ids"] == [
        "is_destructive",
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]
    assert payload["verdict"] == "ALLOW"
    assert payload["reason"] == "ok"
    assert payload["thresholds"]["is_destructive"] == {"t_low": 0.10, "t_high": 0.80}
    assert payload["min_confidence"] == 0.55
    assert payload["timeout_ms"] == 1500
    assert payload["retention"] == "hash_only"
    assert "state_retained" not in payload
    assert payload["request_id"] == "r-9"
    assert payload["latency_ms"] >= 0
    assert len(payload["questions"]) == 4
    assert set(payload["questions"][0]) == {
        "id",
        "p",
        "p_risk",
        "confidence",
        "t_low",
        "t_high",
        "result",
    }
    assert payload["questions"][2]["p_risk"] == pytest.approx(0.02)
    assert payload["questions"][2]["p"] == pytest.approx(0.98)


async def test_two_decisions_form_a_valid_chain(tmp_path: Path) -> None:
    gate, audit = _gate(tmp_path, StubAdapter())
    first = await _decide(gate)
    second = await _decide(gate, args={"command": "ls"})
    assert (first.audit_seq, second.audit_seq) == (1, 2)
    entries = audit.entries_after(0, 10)
    assert entries[1].prev_hash == entries[0].entry_hash
    result = audit.verify()
    assert (result.valid, result.count) == (True, 2)


FAKE_SECRET = "sk-" + "A" * 24
EMAIL = "jane@example.com"
RETENTION_ARGS = {"command": f"curl -H 'X-Key: {FAKE_SECRET}' http://localhost:8000?user={EMAIL}"}


@pytest.mark.parametrize(
    ("max_retention", "requested", "effective", "has_state", "keeps_email"),
    [
        ("redacted", "hash_only", "hash_only", False, False),
        ("redacted", "redacted", "redacted", True, False),
        ("redacted", "full", "redacted", True, False),
        ("full", "full", "full", True, True),
        ("full", "redacted", "redacted", True, False),
        ("hash_only", "redacted", "hash_only", False, False),
    ],
)
async def test_retention_modes(
    tmp_path: Path,
    max_retention: str,
    requested: str,
    effective: str,
    has_state: bool,
    keeps_email: bool,
) -> None:
    name = f"{max_retention}_{requested}.db"
    gate, audit = _gate(tmp_path, StubAdapter(), max_retention=max_retention, name=name)
    result = await _decide(gate, args=RETENTION_ARGS, retention=requested)
    assert result.verdict == "ALLOW"
    payload = _payload(audit)
    assert payload["retention"] == effective
    if not has_state:
        assert "state_retained" not in payload
    else:
        retained = payload["state_retained"]
        assert FAKE_SECRET not in retained
        assert "[REDACTED:API_KEY]" in retained
        if keeps_email:
            assert EMAIL in retained
        else:
            assert EMAIL not in retained
            assert "[REDACTED:EMAIL]" in retained


async def test_hosted_adapter_receives_redacted_state(tmp_path: Path) -> None:
    hosted = StubAdapter(hosted=True)
    gate, _ = _gate(tmp_path, hosted, name="hosted.db")
    await _decide(gate, args=RETENTION_ARGS)
    assert hosted.seen_text is not None
    assert FAKE_SECRET not in hosted.seen_text
    assert EMAIL not in hosted.seen_text
    assert "[REDACTED:API_KEY]" in hosted.seen_text
    assert "[REDACTED:EMAIL]" in hosted.seen_text

    local = StubAdapter(hosted=False)
    gate2, _ = _gate(tmp_path, local, name="local.db")
    await _decide(gate2, args=RETENTION_ARGS)
    assert local.seen_text is not None
    assert FAKE_SECRET in local.seen_text
    assert EMAIL in local.seen_text


async def test_invalid_state_fails_closed(tmp_path: Path) -> None:
    gate, audit = _gate(tmp_path, StubAdapter())
    result = await _decide(gate, args={"size": float("nan")})
    assert result.verdict == "ESCALATE"
    assert result.reason == "invalid_state"
    assert result.questions == []
    payload = _payload(audit)
    assert payload["state_hash"] == ""
    assert payload["reason"] == "invalid_state"
    assert "state_retained" not in payload
    assert audit.verify().valid is True


async def test_invalid_state_respects_fail_mode_block(tmp_path: Path) -> None:
    policy = _policy().model_copy(update={"fail_mode": "block"})
    gate, _ = _gate(tmp_path, StubAdapter(), policy=policy)
    result = await _decide(gate, args={"size": float("nan")})
    assert result.verdict == "BLOCK"
    assert result.reason == "invalid_state"


async def test_audit_failure_propagates_and_never_returns_allow(tmp_path: Path) -> None:
    class BrokenAudit:
        def append(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("disk full")

    gate = Gate(policy=_policy(), adapter=StubAdapter(), audit=BrokenAudit())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="disk full"):
        await _decide(gate)
