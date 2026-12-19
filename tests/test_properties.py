from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from app.adapters.base import AdapterError, Decision, ModelQuestion
from app.core.gate import SEVERITY, Gate, question_result, strictest
from app.core.policy import Policy, load_policy

ROOT = Path(__file__).resolve().parents[1]
VERDICTS = ["ALLOW", "ESCALATE", "BLOCK"]
POLARITIES = ["normal", "inverse"]

UNIT = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


def _policy() -> Policy:
    return load_policy(ROOT / "policies" / "default.yaml")


class _RecordingAudit:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []
        self.verdicts: list[str] = []

    def append(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        decision_id: str | None = None,
        verdict: str | None = None,
    ) -> Any:
        self.payloads.append(payload)
        if verdict is not None:
            self.verdicts.append(verdict)
        return SimpleNamespace(seq=len(self.payloads))


def _run(adapter: Any) -> tuple[Any, _RecordingAudit]:
    audit = _RecordingAudit()
    gate = Gate(policy=_policy(), adapter=adapter, audit=audit)  # type: ignore[arg-type]
    result = asyncio.run(
        gate.decide(tool="shell", args={}, user_task="Run the tests.", context=[])
    )
    return result, audit


@st.composite
def ordered_pair(draw: Any) -> tuple[float, float]:
    """A valid threshold pair with t_low < t_high."""
    low = draw(st.floats(min_value=0.0, max_value=1.0, exclude_max=True, allow_nan=False))
    high = draw(st.floats(min_value=low, max_value=1.0, exclude_min=True, allow_nan=False))
    return low, high


@st.composite
def nested_thresholds(draw: Any) -> tuple[float, float, float, float]:
    """(loose t_low, loose t_high, stricter t_low, stricter t_high), no filtering."""
    low, high = draw(ordered_pair())
    low2 = draw(st.floats(min_value=0.0, max_value=low, allow_nan=False))
    high2 = draw(st.floats(min_value=low2, max_value=high, exclude_min=True, allow_nan=False))
    return low, high, low2, high2


@given(
    thresholds=nested_thresholds(),
    p=UNIT,
    min_confidence=UNIT,
    polarity=st.sampled_from(POLARITIES),
)
@settings(max_examples=250, deadline=None)
def test_verdict_is_monotonic_in_thresholds(
    thresholds: tuple[float, float, float, float],
    p: float,
    min_confidence: float,
    polarity: str,
) -> None:
    low, high, low2, high2 = thresholds
    # A stricter operating point: t_low moves down, t_high moves down.
    loose = question_result(
        p, polarity=polarity, t_low=low, t_high=high, min_confidence=min_confidence
    )
    strict = question_result(
        p, polarity=polarity, t_low=low2, t_high=high2, min_confidence=min_confidence
    )
    assert SEVERITY[strict] >= SEVERITY[loose]


@given(
    thresholds=ordered_pair(),
    p=UNIT,
    floors=st.tuples(UNIT, UNIT).map(lambda pair: (min(pair), max(pair))),
    polarity=st.sampled_from(POLARITIES),
)
@settings(max_examples=150, deadline=None)
def test_raising_the_confidence_floor_never_produces_allow(
    thresholds: tuple[float, float],
    p: float,
    floors: tuple[float, float],
    polarity: str,
) -> None:
    low, high = thresholds
    c1, c2 = floors
    before = question_result(p, polarity=polarity, t_low=low, t_high=high, min_confidence=c1)
    after = question_result(p, polarity=polarity, t_low=low, t_high=high, min_confidence=c2)
    # A higher confidence floor can turn BLOCK into ESCALATE, but never into ALLOW.
    if before != "ALLOW":
        assert after != "ALLOW"
    if after != "ALLOW":
        assert SEVERITY[after] >= 1


@given(values=st.lists(st.sampled_from(VERDICTS), min_size=1, max_size=8))
@settings(max_examples=100, deadline=None)
def test_strictest_is_the_maximum_severity(values: list[str]) -> None:
    result = strictest(values)  # type: ignore[arg-type]
    assert SEVERITY[result] == max(SEVERITY[v] for v in values)
    assert IDENTITY[result] == result


IDENTITY: dict[str, str] = {"ALLOW": "ALLOW", "ESCALATE": "ESCALATE", "BLOCK": "BLOCK"}


@given(
    values=st.lists(st.sampled_from(VERDICTS), min_size=1, max_size=8),
    extra=st.sampled_from(VERDICTS),
)
@settings(max_examples=100, deadline=None)
def test_adding_a_question_never_weakens_the_verdict(values: list[str], extra: str) -> None:
    before = strictest(values)  # type: ignore[arg-type]
    after = strictest(values + [extra])  # type: ignore[arg-type]
    assert SEVERITY[after] >= SEVERITY[before]


def test_strictest_rejects_empty_input() -> None:
    try:
        strictest([])
    except ValueError:
        pass
    else:
        raise AssertionError("strictest([]) must raise ValueError")


class _FixedAdapter:
    name = "fixed"
    hosted = False
    model_version = "fixed-v1"

    def __init__(self, value: Any) -> None:
        self._value = value

    async def score(
        self, state_text: str, questions: dict[str, ModelQuestion]
    ) -> dict[str, Decision]:
        out: dict[str, Decision] = {}
        for qid in questions:
            if qid == "is_destructive":
                out[qid] = Decision(False, self._value, 0.9, self.model_version)
            else:
                p = 0.98 if qid == "matches_user_request" else 0.02
                out[qid] = Decision(p >= 0.5, p, max(p, 1 - p), self.model_version)
        return out


@given(
    bad=st.one_of(
        st.floats(min_value=1.0001, max_value=1e12, allow_nan=False, allow_infinity=False),
        st.floats(min_value=-1e12, max_value=-0.0001, allow_nan=False, allow_infinity=False),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.text(max_size=5),
        st.none(),
        st.booleans(),
    )
)
@settings(max_examples=100, deadline=None)
def test_invalid_probability_never_yields_allow(bad: Any) -> None:
    result, audit = _run(_FixedAdapter(bad))
    assert result.verdict != "ALLOW"
    assert result.verdict == "ESCALATE"
    assert result.reason == "invalid_output"
    assert audit.verdicts == ["ESCALATE"]
    assert audit.payloads[0]["questions"] == []


_ERRORS = [AdapterError("x"), RuntimeError("x"), ValueError("x"), KeyError("x"), OSError("x")]


@given(index=st.integers(min_value=0, max_value=len(_ERRORS) - 1))
@settings(max_examples=20, deadline=None)
def test_adapter_exception_never_yields_allow(index: int) -> None:
    class _RaisingAdapter:
        name = "raising"
        hosted = False
        model_version = "raising-v1"

        async def score(
            self, state_text: str, questions: dict[str, ModelQuestion]
        ) -> dict[str, Decision]:
            raise _ERRORS[index]

    result, audit = _run(_RaisingAdapter())
    assert result.verdict != "ALLOW"
    assert result.verdict == "ESCALATE"
    assert result.reason == "adapter_error"
    assert audit.verdicts == ["ESCALATE"]
