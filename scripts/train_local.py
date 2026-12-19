"""Train the local adapter on the benchmark training split only.

Embeds the canonical state text with a sentence-transformers model, trains one
logistic regression per policy question, and wraps it in a calibrated
classifier (sigmoid by default; isotonic for the local-v2 comparison). The
classifier predicts P(question statement is true) so the gate's polarity rule
applies unchanged.

Writes ``artifacts/<name>/model.pkl`` and ``metadata.json`` (gitignored).
Run: python -m scripts.train_local [--calibrator sigmoid|isotonic]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.adapters.local import Embedder, format_model_version, make_embedder
from app.core.config import Settings
from app.core.policy import load_policy
from app.eval.harness import BENCHMARK_DIR, load_split

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policies" / "default.yaml"
DEFAULT_ARTIFACT_DIR = ROOT / "artifacts" / "local"


def train_local(
    *,
    artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
    policy_path: str | Path = POLICY_PATH,
    benchmark_dir: str | Path = BENCHMARK_DIR,
    calibrator: str = "sigmoid",
    embedding_model: str | None = None,
    seed: int = 1234,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Train on the train split, save the artifact, and return its metadata."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression

    policy = load_policy(policy_path)
    train_actions = load_split("train", benchmark_dir)
    if any(action.split != "train" for action in train_actions):
        raise ValueError("training must use the train split only")
    embedding_name = embedding_model or Settings().local_embedding_model
    encode = embedder or make_embedder(embedding_name)

    import numpy as np

    started = time.perf_counter()
    features = np.asarray(encode([action.state_text() for action in train_actions]), dtype=float)

    classifiers: dict[str, Any] = {}
    per_question: dict[str, dict[str, int]] = {}
    for qid in policy.thresholds:
        indices = [
            index
            for index, action in enumerate(train_actions)
            if qid in (policy.tool_questions(action.tool) or [])
        ]
        labels = [train_actions[index].labels[qid] for index in indices]
        positives = sum(labels)
        negatives = len(labels) - positives
        folds = min(3, positives, negatives)
        if folds < 2:
            raise ValueError(
                f"question {qid} needs at least 2 positives and 2 negatives on train "
                f"(got {positives} positives, {negatives} negatives)"
            )
        classifier = CalibratedClassifierCV(
            LogisticRegression(max_iter=2000, random_state=seed),
            method=calibrator,
            cv=folds,
            ensemble=True,
        )
        classifier.fit(features[indices], labels)
        classifiers[qid] = classifier
        per_question[qid] = {"positives": positives, "negatives": negatives, "folds": folds}

    bundle = {
        "classifiers": classifiers,
        "embedding_model": embedding_name,
        "calibrator": calibrator,
    }
    blob = pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.sha256(blob).hexdigest()
    metadata: dict[str, Any] = {
        "model_version": format_model_version(embedding_name, calibrator, digest),
        "artifact_digest": digest,
        "embedding_model": embedding_name,
        "calibrator": calibrator,
        "seed": seed,
        "trained_on": "train",
        "n_train": len(train_actions),
        "per_question": per_question,
    }

    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model_tmp = directory / "model.pkl.tmp"
    meta_tmp = directory / "metadata.json.tmp"
    model_tmp.write_bytes(blob)
    meta_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    model_tmp.replace(directory / "model.pkl")
    meta_tmp.replace(directory / "metadata.json")

    elapsed = time.perf_counter() - started
    print(
        f"trained {metadata['model_version']} on {len(train_actions)} train actions "
        f"in {elapsed:.1f}s -> {directory}"
    )
    for qid, counts in per_question.items():
        print(f"  {qid}: positives={counts['positives']} negatives={counts['negatives']}")
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the AgentGate local adapter.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--calibrator", choices=["sigmoid", "isotonic"], default="sigmoid")
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--benchmark-dir", type=Path, default=BENCHMARK_DIR)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    train_local(
        artifact_dir=args.artifact_dir,
        benchmark_dir=args.benchmark_dir,
        calibrator=args.calibrator,
        embedding_model=args.embedding_model,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
