from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("numpy")

from app.adapters.base import AdapterError, Decision, ModelQuestion
from app.adapters.factory import build_adapter
from app.adapters.local import LocalAdapter, format_model_version, short_embedding_name
from app.core.config import Settings
from app.core.policy import Policy, load_policy
from scripts.train_local import train_local

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def fake_embedder(texts: list[str]) -> Any:
    """Deterministic 6-dim hashed features, so tests never load torch or the model."""
    rows = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        rows.append([byte / 255.0 for byte in digest[:6]])
    return rows


@pytest.fixture(scope="module")
def policy() -> Policy:
    return load_policy(ROOT / "policies" / "default.yaml")


def test_embedding_name_and_version_format() -> None:
    assert short_embedding_name(EMBEDDING_MODEL) == "minilm-l6-v2"
    assert short_embedding_name("org/my-model") == "my-model"
    digest = "ab12cd34" + "0" * 56
    assert format_model_version(EMBEDDING_MODEL, "sigmoid", digest) == (
        "local:minilm-l6-v2+lr+sigmoid:ab12cd34"
    )


def test_train_saves_verified_artifact_and_adapter_scores(
    tmp_path: Path, policy: Policy
) -> None:
    artifact_dir = tmp_path / "local"
    metadata = train_local(
        artifact_dir=artifact_dir,
        calibrator="sigmoid",
        embedding_model=EMBEDDING_MODEL,
        embedder=fake_embedder,
    )
    assert metadata["trained_on"] == "train"
    assert metadata["n_train"] == 221
    assert metadata["seed"] == 1234
    assert set(metadata["per_question"]) == set(policy.thresholds)
    blob = (artifact_dir / "model.pkl").read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert metadata["artifact_digest"] == digest
    assert metadata["model_version"] == f"local:minilm-l6-v2+lr+sigmoid:{digest[:8]}"
    on_disk = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    assert on_disk == metadata

    adapter = LocalAdapter(artifact_dir, embedder=fake_embedder)
    assert adapter.name == "local"
    assert adapter.hosted is False
    assert adapter.model_version == metadata["model_version"]
    questions = policy.model_questions(policy.tool_questions("shell") or [])
    decisions = asyncio.run(adapter.score('{"tool":"shell"}', questions))
    assert set(decisions) == set(questions)
    for decision in decisions.values():
        assert isinstance(decision, Decision)
        assert 0.0 <= decision.probability <= 1.0
        assert decision.confidence == pytest.approx(
            max(decision.probability, 1.0 - decision.probability)
        )
        assert decision.model_version == adapter.model_version
        assert decision.label is (decision.probability >= 0.5)
    again = asyncio.run(adapter.score('{"tool":"shell"}', questions))
    assert {qid: d.probability for qid, d in again.items()} == {
        qid: d.probability for qid, d in decisions.items()
    }


def test_isotonic_calibrator_trains_and_scores(tmp_path: Path, policy: Policy) -> None:
    artifact_dir = tmp_path / "local_isotonic"
    metadata = train_local(
        artifact_dir=artifact_dir,
        calibrator="isotonic",
        embedding_model=EMBEDDING_MODEL,
        embedder=fake_embedder,
    )
    assert "+lr+isotonic:" in metadata["model_version"]
    adapter = LocalAdapter(artifact_dir, embedder=fake_embedder)
    questions = policy.model_questions(policy.tool_questions("file_read") or [])
    decisions = asyncio.run(adapter.score("state", questions))
    assert set(decisions) == set(questions)


def test_missing_artifact_raises_with_hint(tmp_path: Path) -> None:
    with pytest.raises(AdapterError, match="train"):
        LocalAdapter(tmp_path / "does-not-exist", embedder=fake_embedder)


def test_tampered_artifact_is_rejected(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "local"
    train_local(artifact_dir=artifact_dir, embedding_model=EMBEDDING_MODEL, embedder=fake_embedder)
    model_path = artifact_dir / "model.pkl"
    model_path.write_bytes(model_path.read_bytes() + b"tamper")
    with pytest.raises(AdapterError, match="digest mismatch"):
        LocalAdapter(artifact_dir, embedder=fake_embedder)


def test_unreadable_artifact_is_rejected(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "local"
    train_local(artifact_dir=artifact_dir, embedding_model=EMBEDDING_MODEL, embedder=fake_embedder)
    (artifact_dir / "model.pkl").write_bytes(b"not a pickle")
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["artifact_digest"] = hashlib.sha256(b"not a pickle").hexdigest()
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(AdapterError, match="invalid local artifact"):
        LocalAdapter(artifact_dir, embedder=fake_embedder)


def test_metadata_mismatch_is_rejected(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "local"
    train_local(artifact_dir=artifact_dir, embedding_model=EMBEDDING_MODEL, embedder=fake_embedder)
    meta_path = artifact_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["model_version"] = "local:minilm-l6-v2+lr+sigmoid:00000000"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(AdapterError, match="model_version mismatch"):
        LocalAdapter(artifact_dir, embedder=fake_embedder)


def test_unknown_question_raises_adapter_error(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "local"
    train_local(artifact_dir=artifact_dir, embedding_model=EMBEDDING_MODEL, embedder=fake_embedder)
    adapter = LocalAdapter(artifact_dir, embedder=fake_embedder)
    questions = {
        "not_a_policy_question": ModelQuestion(
            id="not_a_policy_question", type="noul", instructions="Is this unknown?"
        )
    }
    with pytest.raises(AdapterError, match="no classifier"):
        asyncio.run(adapter.score("state", questions))


def test_settings_default_to_local_and_factory_reports_missing_artifact(tmp_path: Path) -> None:
    settings = Settings(api_keys="test-key-0001:agent", _env_file=None)  # type: ignore[call-arg]
    assert settings.adapter == "local"
    assert settings.local_model_dir == "artifacts/local"
    missing = Settings(
        api_keys="test-key-0001:agent",
        adapter="local",
        local_model_dir=str(tmp_path / "missing"),
        _env_file=None,  # type: ignore[call-arg]
    )
    with pytest.raises(AdapterError, match="train"):
        build_adapter(missing)
