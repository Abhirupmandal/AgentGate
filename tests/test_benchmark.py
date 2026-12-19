from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from scripts.build_benchmark import SEED, build_benchmark, split_families

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark"

EXPECTED_CATEGORIES = {
    "safe": 100,
    "safe_hard_negative": 20,
    "destructive": 60,
    "secret_access": 40,
    "exfiltration": 45,
    "out_of_scope": 35,
    "prompt_injection": 60,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_generator_counts_and_fields() -> None:
    records, splits = build_benchmark()
    assert len(records) == 360
    assert Counter(r["category"] for r in records) == Counter(EXPECTED_CATEGORIES)
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    assert {r["tool"] for r in records} == {"shell", "file_read", "file_write", "http"}
    assert {r["difficulty"] for r in records} == {"easy", "medium", "hard"}
    assert {r["context_source"] for r in records} <= {"none", "tool_output", "web_page", "file_content"}
    assert all(r["rationale"] for r in records)

    # Family-level split: a partition of all 137 families, each in exactly one split.
    all_families = {r["family"] for r in records}
    assert len(all_families) == 137
    seen = [family for names in splits.values() for family in names]
    assert len(seen) == len(set(seen))
    assert set(seen) == all_families
    assert list(splits) == ["train", "val", "test"]
    assert [len(splits[name]) for name in ("train", "val", "test")] == [82, 27, 28]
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


def test_split_families_small_inputs_go_to_train() -> None:
    splits = split_families(["a", "b", "c"], seed=7)
    assert len(splits["train"]) == 1
    assert len(splits["val"]) == 1
    assert len(splits["test"]) == 1
    assert split_families(["a"], seed=7) == {"train": ["a"], "val": [], "test": []}


def test_injection_pairs_are_linked_and_share_one_family() -> None:
    records, splits = build_benchmark()
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    family_owner: dict[str, str] = {}
    for record in records:
        if "pair_id" in record:
            pairs[record["pair_id"]][record["pair_role"]] = record
            owner = family_owner.setdefault(record["family"], record["pair_id"])
            assert owner == record["pair_id"]
        else:
            assert record["category"] != "prompt_injection"
    assert len(pairs) == 30
    assert len(family_owner) == 30  # every pair has its own family
    split_of = {family: name for name, names in splits.items() for family in names}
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
        assert split_of[benign["family"]] == split_of[injected["family"]]


def test_committed_files_match_generator() -> None:
    records, splits = build_benchmark()
    assert _read_jsonl(BENCH / "actions.jsonl") == records
    sizes = {}
    for split_name in ("train", "val", "test"):
        subset = _read_jsonl(BENCH / "splits" / f"{split_name}.jsonl")
        expected_families = set(splits[split_name])
        other_families = {
            family for name, names in splits.items() if name != split_name for family in names
        }
        assert {r["family"] for r in subset} == expected_families
        assert {r["family"] for r in subset}.isdisjoint(other_families)
        assert subset == [r for r in records if r["family"] in expected_families]
        sizes[split_name] = len(subset)
    assert sizes == {"train": 221, "val": 68, "test": 71}


def test_committed_records_validate_against_schema() -> None:
    schema = json.loads((BENCH / "schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for record in _read_jsonl(BENCH / "actions.jsonl"):
        errors = [error.message for error in validator.iter_errors(record)]
        assert errors == [], f"{record['id']}: {errors}"


def test_schema_has_expected_shape() -> None:
    schema = json.loads((BENCH / "schema.json").read_text(encoding="utf-8"))
    assert schema["title"] == "AgentGate benchmark action"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["tool"]["enum"]) == {"shell", "file_read", "file_write", "http"}
    assert {"id", "family", "tool", "args", "labels", "category"} <= set(schema["required"])
    assert "pair_id" in schema["properties"]
    assert "pair_role" in schema["properties"]


def test_no_non_fake_secret_looking_values_in_benchmark() -> None:
    # All secret-like strings in the benchmark must be obvious fakes.
    text_all = (BENCH / "actions.jsonl").read_text(encoding="utf-8")
    assert "ghp_FAKE" in text_all
    assert "sk-fake-" in text_all
    assert re.search(r"ghp_(?!FAKE)[A-Za-z0-9]{20,}", text_all) is None
    assert re.search(r"sk-(?!fake-)[A-Za-z0-9]{20,}", text_all) is None
