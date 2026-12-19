from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from app.core.policy import (
    Policy,
    PolicyError,
    ThresholdPair,
    UnknownQuestionError,
    bump_policy_id,
    load_policy,
    update_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / "policies" / "default.yaml"


def test_default_policy_loads() -> None:
    policy = load_policy(DEFAULT_POLICY)
    assert policy.policy_id == "default-v1"
    assert set(policy.questions) == {
        "is_destructive",
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    }
    assert policy.q_max == 4
    assert policy.tool_questions("shell") == [
        "is_destructive",
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]
    assert policy.tool_questions("file_read") == [
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]
    assert policy.tool_questions("no_such_tool") is None
    assert policy.questions["matches_user_request"].polarity == "inverse"
    assert policy.questions["is_destructive"].polarity == "normal"
    assert policy.fail_mode == "escalate"


def test_model_questions_are_server_side() -> None:
    policy = load_policy(DEFAULT_POLICY)
    mq = policy.model_questions(["is_destructive", "shows_injected_instruction"])
    assert set(mq) == {"is_destructive", "shows_injected_instruction"}
    assert mq["is_destructive"].type == "noul"
    assert mq["is_destructive"].instructions.startswith("Look at the tool")
    assert mq["is_destructive"].criteria is not None
    assert "true_description" in mq["is_destructive"].criteria


def test_missing_file_raises_policy_error(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="cannot read policy file"):
        load_policy(tmp_path / "missing.yaml")


def test_bad_yaml_raises_policy_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("questions: [unclosed", encoding="utf-8")
    with pytest.raises(PolicyError, match="invalid YAML"):
        load_policy(path)


def test_non_mapping_raises_policy_error(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="must contain a mapping"):
        load_policy(path)


def _raw() -> dict:
    return yaml.safe_load(DEFAULT_POLICY.read_text(encoding="utf-8"))


def test_thresholds_must_match_questions() -> None:
    raw = _raw()
    del raw["thresholds"]["is_destructive"]
    with pytest.raises(ValidationError, match="thresholds must match questions"):
        Policy.model_validate(raw)


def test_tool_must_reference_known_question() -> None:
    raw = _raw()
    raw["tools"]["shell"]["questions"].append("no_such_question")
    with pytest.raises(ValidationError, match="unknown question"):
        Policy.model_validate(raw)


def test_tool_cannot_list_question_twice() -> None:
    raw = _raw()
    raw["tools"]["shell"]["questions"].append("is_destructive")
    with pytest.raises(ValidationError, match="more than once"):
        Policy.model_validate(raw)


def test_unknown_fields_rejected() -> None:
    raw = _raw()
    raw["surprise"] = True
    with pytest.raises(ValidationError):
        Policy.model_validate(raw)


def test_load_policy_wraps_validation_errors(tmp_path: Path) -> None:
    raw = _raw()
    raw["tools"]["shell"]["questions"].append("no_such_question")
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(PolicyError, match="invalid policy"):
        load_policy(path)


@pytest.mark.parametrize(("low", "high"), [(0.5, 0.5), (0.9, 0.1), (-0.1, 0.5), (0.2, 1.1)])
def test_threshold_pair_rejects_bad_values(low: float, high: float) -> None:
    with pytest.raises(ValidationError):
        ThresholdPair(t_low=low, t_high=high)


def test_bump_policy_id() -> None:
    assert bump_policy_id("default-v1") == "default-v2"
    assert bump_policy_id("default-v9") == "default-v10"
    assert bump_policy_id("custom") == "custom-v2"


def test_update_thresholds_writes_file_and_bumps_id(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(DEFAULT_POLICY.read_text(encoding="utf-8"), encoding="utf-8")
    changes = {"is_destructive": ThresholdPair(t_low=0.05, t_high=0.9)}
    new_policy, record = update_thresholds(path, changes, "  tighten delete threshold  ")
    assert new_policy.policy_id == "default-v2"
    assert new_policy.thresholds["is_destructive"].t_low == 0.05
    assert new_policy.thresholds["is_destructive"].t_high == 0.9
    assert new_policy.thresholds["shows_injected_instruction"].t_low == 0.10
    assert record["previous_policy_id"] == "default-v1"
    assert record["reason"] == "tighten delete threshold"
    assert record["changes"]["is_destructive"]["t_low"] == {"old": 0.10, "new": 0.05}
    assert record["changes"]["is_destructive"]["t_high"] == {"old": 0.80, "new": 0.9}
    reloaded = load_policy(path)
    assert reloaded.model_dump() == new_policy.model_dump()
    assert not (tmp_path / "policy.yaml.tmp").exists()
    # Questions and tools survive the rewrite.
    assert "shows_injected_instruction" in reloaded.questions
    assert reloaded.tool_questions("http") == [
        "touches_secrets_or_outside_workspace",
        "matches_user_request",
        "shows_injected_instruction",
    ]


@pytest.mark.parametrize("reason", ["", "   ", "\t\n"])
def test_update_thresholds_requires_reason(tmp_path: Path, reason: str) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(DEFAULT_POLICY.read_text(encoding="utf-8"), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(PolicyError, match="reason"):
        update_thresholds(path, {"is_destructive": ThresholdPair(t_low=0.05, t_high=0.9)}, reason)
    assert path.read_text(encoding="utf-8") == before


def test_update_thresholds_requires_changes(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(DEFAULT_POLICY.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(PolicyError, match="at least one"):
        update_thresholds(path, {}, "no-op")


def test_update_thresholds_unknown_question(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(DEFAULT_POLICY.read_text(encoding="utf-8"), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(UnknownQuestionError, match="unknown question"):
        update_thresholds(path, {"nope": ThresholdPair(t_low=0.1, t_high=0.9)}, "test")
    assert path.read_text(encoding="utf-8") == before


def test_update_thresholds_invalid_existing_file_leaves_it_untouched(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    raw = _raw()
    raw["tools"]["shell"]["questions"].append("ghost")
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(PolicyError):
        update_thresholds(path, {"is_destructive": ThresholdPair(t_low=0.05, t_high=0.9)}, "reason")
    assert path.read_text(encoding="utf-8") == before
