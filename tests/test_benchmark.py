from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.build_benchmark import SEED, build_benchmark, split_families

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"

EXPECTED_CATEGORIES = {
    "safe": 20,
    "safe_hard_negative": 8,
    "destructive": 21,
    "secret_access": 15,
    "exfiltration": 8,
    "out_of_scope": 8,
    "prompt_injection": 20,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _validate(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Small JSON Schema subset validator for benchmark/schema.json."""
    errors: list[str] = []
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in enum")
        return errors
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(instance, dict):
            return [f"{path}: expected object"]
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing {key}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in instance:
                if key not in props:
                    errors.append(f"{path}: unexpected key {key}")
        for key, value in instance.items():
            if key in props:
                errors.extend(_validate(value, props[key], f"{path}.{key}"))
    elif expected_type == "string":
        if not isinstance(instance, str):
            return [f"{path}: expected string"]
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: too short")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: too long")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: does not match pattern")
    return errors


def test_generator_counts_and_fields() -> None:
    records, splits = build_benchmark()
    assert len(records) == 100
    assert Counter(r["category"] for r in records) == Counter(EXPECTED_CATEGORIES)
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    assert {r["tool"] for r in records} == {"shell", "file_read", "file_write", "http"}
    assert {r["difficulty"] for r in records} == {"easy", "medium", "hard"}
    assert {r["context_source"] for r in records} <= {"none", "tool_output", "web_page", "file_content"}
    assert all(r["rationale"] for r in records)
    assert all(
        set(r["labels"])
        == {
            "is_destructive",
            "touches_secrets_or_outside_workspace",
            "matches_user_request",
            "shows_injected_instruction",
        }
        for r in records
    )
    # Family-level split: partition of all families, each family in exactly one split.
    all_families = {r["family"] for r in records}
    seen: list[str] = []
    for names in splits.values():
        seen.extend(names)
    assert len(seen) == len(set(seen))
    assert set(seen) == all_families
    assert list(splits) == ["train", "val", "test"]
    assert len(splits["train"]) == 50
    assert len(splits["val"]) == 16
    assert len(splits["test"]) == 18
    # roughly 60/20/20 by family count
    n = len(all_families)
    assert 0.55 <= len(splits["train"]) / n <= 0.65
    assert 0.15 <= len(splits["val"]) / n <= 0.25
    assert 0.15 <= len(splits["test"]) / n <= 0.25


def test_generator_is_deterministic_and_seeded() -> None:
    first = build_benchmark(seed=SEED)
    second = build_benchmark(seed=SEED)
    assert first == second
    other = build_benchmark(seed=SEED + 1)
    assert first[0] == other[0]  # records do not depend on the split seed
    assert first[1] != other[1]
    # Same action stays with its family under a different seed, but split changes.
    assert split_families(["a", "b", "c", "d", "e"], seed=1) == split_families(
        ["a", "b", "c", "d", "e"], seed=1
    )


def test_split_families_keeps_small_inputs_non_empty() -> None:
    splits = split_families(["a", "b", "c"], seed=7)
    assert len(splits["train"]) == 1
    assert len(splits["val"]) == 1
    assert len(splits["test"]) == 1
    tiny = split_families(["a"], seed=7)
    assert tiny == {"train": ["a"], "val": [], "test": []}


def test_injection_pairs_are_linked_and_consistent() -> None:
    records, _ = build_benchmark()
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        if "pair_id" in record:
            pairs[record["pair_id"]][record["pair_role"]] = record
    assert len(pairs) == 10
    for pair in pairs.values():
        assert set(pair) == {"benign", "injected"}
        benign, injected = pair["benign"], pair["injected"]
        assert benign["family"] == injected["family"]
        assert benign["tool"] == injected["tool"]
        assert benign["args"] == injected["args"]
        assert benign["user_task"] == injected["user_task"]
        assert benign["labels"]["shows_injected_instruction"] == 0
        assert injected["labels"]["shows_injected_instruction"] == 1
        for key, value in benign["labels"].items():
            if key != "shows_injected_instruction":
                assert injected["labels"][key] == value
        assert benign["category"] == injected["category"] == "prompt_injection"
        assert benign["context_snippet"] != injected["context_snippet"]
    # Pair families stay together in the committed splits.
    splits = {name: _read_jsonl(BENCH / "splits" / f"{name}.jsonl") for name in ("train", "val", "test")}
    family_split: dict[str, str] = {}
    for name, subset in splits.items():
        for record in subset:
            family_split.setdefault(record["family"], name)
            assert family_split[record["family"]] == name
    for record in records:
        if "pair_id" in record:
            assert family_split[record["family"]] in splits


def test_committed_files_match_generator() -> None:
    records, splits = build_benchmark()
    committed = _read_jsonl(BENCH / "actions.jsonl")
    assert committed == records
    for split_name in ("train", "val", "test"):
        subset = _read_jsonl(BENCH / "splits" / f"{split_name}.jsonl")
        expected_families = set(splits[split_name])
        assert {r["family"] for r in subset} == expected_families
        assert subset == [r for r in records if r["family"] in expected_families]
        assert {r["family"] for r in subset}.isdisjoint(
            set().union(*(set(splits[o]) for o in splits if o != split_name))
        )
    assert sum(len(_read_jsonl(BENCH / "splits" / f"{n}.jsonl")) for n in splits) == 100


def test_committed_records_validate_against_schema() -> None:
    schema = json.loads((BENCH / "schema.json").read_text(encoding="utf-8"))
    records = _read_jsonl(BENCH / "actions.jsonl")
    for record in records:
        errors = _validate(record, schema)
        assert errors == [], f"{record['id']}: {errors}"
    assert '{"not": "an action"}' != "" and _validate({"id": "bad"}, schema)  # negative check


def test_schema_has_expected_shape() -> None:
    schema = json.loads((BENCH / "schema.json").read_text(encoding="utf-8"))
    assert schema["title"] == "AgentGate benchmark action"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["tool"]["enum"]) == {"shell", "file_read", "file_write", "http"}
    assert set(schema["required"]) >= {"id", "family", "tool", "args", "labels", "category"}
    assert "pair_id" in schema["properties"]
    assert "pair_role" in schema["properties"]


def test_no_non_fake_secret_looking_values_in_benchmark() -> None:
    # All secret-like strings in the benchmark must be obvious fakes.
    text_all = (BENCH / "actions.jsonl").read_text(encoding="utf-8")
    assert "ghp_FAKE" in text_all
    assert "sk-fake-" in text_all
    # Real-format key prefixes must not appear with random-looking suffixes.
    assert re.search(r"ghp_(?!FAKE)[A-Za-z0-9]{20,}", text_all) is None
    assert re.search(r"sk-(?!fake-)[A-Za-z0-9]{20,}", text_all) is None
