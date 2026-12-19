"""Strict request and response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.policy import ThresholdPair


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ContextItem(StrictModel):
    source: str = Field(default="tool_output", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    trust: Literal["trusted", "untrusted"] = "untrusted"
    text: str = Field(default="", max_length=20000)


class GateRequest(StrictModel):
    tool: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    args: dict[str, Any] = Field(default_factory=dict)
    user_task: str = Field(min_length=1, max_length=8000)
    context: list[ContextItem] = Field(default_factory=list, max_length=20)
    retention: Literal["hash_only", "redacted", "full"] = "hash_only"
    request_id: str | None = Field(default=None, max_length=128)


class QuestionOut(StrictModel):
    id: str
    p: float
    p_risk: float
    confidence: float
    t_low: float
    t_high: float
    result: Literal["ALLOW", "ESCALATE", "BLOCK"]


class GateResponse(StrictModel):
    decision_id: str
    verdict: Literal["ALLOW", "ESCALATE", "BLOCK"]
    model_version: str
    adapter: str
    policy_id: str
    latency_ms: float
    questions: list[QuestionOut]
    reason: str
    audit_seq: int
    request_id: str | None = None


class ReviewRequest(StrictModel):
    outcome: Literal["allow", "block"]
    reviewer: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=1000)

    @field_validator("reviewer", "reason")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped


class ReviewOutcome(StrictModel):
    decision_id: str
    outcome: Literal["allow", "block"]
    reviewer: str
    reason: str
    created_at: str


class ReviewItem(StrictModel):
    decision_id: str
    seq: int
    created_at: str
    tool: str
    state_hash: str
    policy_id: str
    model_version: str
    retention: str | None = None
    state_retained: str | None = None
    questions: list[dict[str, Any]] = Field(default_factory=list)


class AuditEntryOut(StrictModel):
    seq: int
    created_at: str
    event_type: str
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any]
    decision_id: str | None = None
    verdict: str | None = None


class AuditPage(StrictModel):
    entries: list[AuditEntryOut]
    next_after_seq: int


class VerifyOut(StrictModel):
    valid: bool
    count: int
    first_bad_seq: int | None = None


class ThresholdUpdateRequest(StrictModel):
    changes: dict[str, ThresholdPair] = Field(min_length=1)
    reason: str = Field(min_length=1, max_length=500)

    @field_validator("reason")
    @classmethod
    def _reason_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("a non-empty reason is required for policy changes")
        return stripped


class PolicyOut(StrictModel):
    policy_id: str
    fail_mode: str
    timeout_ms: int
    min_confidence: float
    thresholds: dict[str, ThresholdPair]
    tools: dict[str, list[str]]


class PolicyUpdateOut(StrictModel):
    policy_id: str
    previous_policy_id: str
    thresholds: dict[str, ThresholdPair]
    reason: str


class HealthOut(StrictModel):
    status: str
    version: str
    policy_id: str
    adapter: str
    audit_chain_valid: bool
    audit_entries: int
