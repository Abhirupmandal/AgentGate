"""Policy loading, validation, and threshold updates with a reason."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.adapters.base import ModelQuestion


class PolicyError(ValueError):
    """The policy file is missing, malformed, or inconsistent."""


class UnknownQuestionError(PolicyError):
    """A threshold change names a question that the policy does not define."""


class Criteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    true_description: str = Field(min_length=1)
    false_description: str = Field(min_length=1)


class QuestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    polarity: Literal["normal", "inverse"] = "normal"
    instructions: str = Field(min_length=1)
    criteria: Criteria | None = None


class ThresholdPair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_low: float = Field(ge=0.0, le=1.0)
    t_high: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> ThresholdPair:
        if not (self.t_low < self.t_high):
            raise ValueError("t_low must be smaller than t_high")
        return self


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[str] = Field(min_length=1)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=1, ge=1)
    policy_id: str = Field(min_length=1, max_length=64)
    fail_mode: Literal["escalate", "block"] = "escalate"
    default_tool_verdict: Literal["escalate", "block"] = "escalate"
    timeout_ms: int = Field(default=1500, gt=0, le=60000)
    min_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    thresholds: dict[str, ThresholdPair]
    questions: dict[str, QuestionSpec]
    tools: dict[str, ToolSpec]

    @model_validator(mode="after")
    def _consistent(self) -> Policy:
        question_ids = set(self.questions)
        threshold_ids = set(self.thresholds)
        if question_ids != threshold_ids:
            missing = sorted(question_ids - threshold_ids)
            extra = sorted(threshold_ids - question_ids)
            raise ValueError(f"thresholds must match questions (missing={missing}, extra={extra})")
        if not question_ids:
            raise ValueError("policy needs at least one question")
        for tool, spec in self.tools.items():
            for qid in spec.questions:
                if qid not in self.questions:
                    raise ValueError(f"tool '{tool}' references unknown question '{qid}'")
            if len(set(spec.questions)) != len(spec.questions):
                raise ValueError(f"tool '{tool}' lists a question more than once")
        return self

    @property
    def q_max(self) -> int:
        return max((len(spec.questions) for spec in self.tools.values()), default=0)

    def tool_questions(self, tool: str) -> list[str] | None:
        spec = self.tools.get(tool)
        return list(spec.questions) if spec is not None else None

    def model_questions(self, qids: Sequence[str]) -> dict[str, ModelQuestion]:
        out: dict[str, ModelQuestion] = {}
        for qid in qids:
            spec = self.questions[qid]
            criteria = (
                {
                    "true_description": spec.criteria.true_description,
                    "false_description": spec.criteria.false_description,
                }
                if spec.criteria is not None
                else None
            )
            out[qid] = ModelQuestion(id=qid, type="noul", instructions=spec.instructions, criteria=criteria)
        return out


def _parse_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"cannot read policy file {path}: {exc}") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyError(f"invalid YAML in policy file {path}: {exc}") from exc


def load_policy(path: str | Path) -> Policy:
    p = Path(path)
    raw = _parse_yaml(p)
    if not isinstance(raw, dict):
        raise PolicyError(f"policy file {p} must contain a mapping")
    try:
        return Policy.model_validate(raw)
    except ValidationError as exc:
        raise PolicyError(f"invalid policy in {p}: {exc}") from exc


def bump_policy_id(policy_id: str) -> str:
    match = re.match(r"^(.*-v)(\d+)$", policy_id)
    if match is not None:
        return f"{match.group(1)}{int(match.group(2)) + 1}"
    return f"{policy_id}-v2"


def update_thresholds(
    path: str | Path, changes: dict[str, ThresholdPair], reason: str
) -> tuple[Policy, dict[str, Any]]:
    """Apply threshold changes to the policy file atomically.

    Returns the new policy and a log record (old/new values, reason, ids).
    The caller is responsible for auditing the change.
    """
    if not reason or not reason.strip():
        raise PolicyError("a non-empty reason is required for policy changes")
    if not changes:
        raise PolicyError("at least one threshold change is required")

    p = Path(path)
    old_policy = load_policy(p)
    for qid in changes:
        if qid not in old_policy.thresholds:
            raise UnknownQuestionError(f"unknown question: {qid}")

    raw = _parse_yaml(p)
    assert isinstance(raw, dict)
    changes_log: dict[str, Any] = {}
    for qid, pair in changes.items():
        old = old_policy.thresholds[qid]
        raw["thresholds"][qid] = {"t_low": pair.t_low, "t_high": pair.t_high}
        changes_log[qid] = {
            "t_low": {"old": old.t_low, "new": pair.t_low},
            "t_high": {"old": old.t_high, "new": pair.t_high},
        }

    new_policy_id = bump_policy_id(old_policy.policy_id)
    if len(new_policy_id) > 64:
        raise PolicyError("policy_id would become too long")
    raw["policy_id"] = new_policy_id
    try:
        new_policy = Policy.model_validate(raw)
    except ValidationError as exc:
        raise PolicyError(f"updated policy is invalid: {exc}") from exc

    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, p)

    record = {
        "previous_policy_id": old_policy.policy_id,
        "policy_id": new_policy.policy_id,
        "changes": changes_log,
        "reason": reason.strip(),
    }
    return new_policy, record
