"""Local calibrated classifier adapter (embeddings + per-question logistic regression).

The artifact lives in ``artifacts/local/`` (gitignored) and is built by
``python -m scripts.train_local`` from the training split only:

- ``model.pkl``: pickle of ``{"classifiers": {qid: CalibratedClassifierCV},
  "embedding_model": str, "calibrator": str}``.
- ``metadata.json``: model version, SHA-256 of ``model.pkl``, embedder name,
  training counts.

``model_version`` is ``local:<short-embed>+lr+<calibrator>:<digest8>``.
Inference is local; no network call is made by the adapter. The embedding
model file is downloaded once by ``make setup``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from app.adapters.base import AdapterError, Decision, ModelQuestion

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "local"
DEFAULT_HF_CACHE = PROJECT_ROOT / "artifacts" / "hf_cache"
Embedder = Callable[[Sequence[str]], Any]
# Only the files sentence-transformers needs; skip ONNX/OpenVINO/TF exports.
MODEL_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "1_Pooling/config.json",
)


def short_embedding_name(name: str) -> str:
    """'sentence-transformers/all-MiniLM-L6-v2' -> 'minilm-l6-v2'."""
    base = name.split("/")[-1]
    if base.lower().startswith("all-"):
        base = base[4:]
    return base.lower()


def format_model_version(embedding_model: str, calibrator: str, digest: str) -> str:
    return f"local:{short_embedding_name(embedding_model)}+lr+{calibrator}:{digest[:8]}"


def make_embedder(embedding_model: str) -> Embedder:
    """Build a CPU sentence-transformers embedder. Imports the local extra lazily."""
    try:
        # Keep the downloaded embedding model inside the project (gitignored).
        os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE))
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise AdapterError(
            "local extras are missing; install them with: pip install -e '.[local]'"
        ) from exc
    model_path = embedding_model
    if not Path(embedding_model).is_dir():
        try:
            from huggingface_hub import snapshot_download

            model_path = snapshot_download(embedding_model, allow_patterns=list(MODEL_ALLOW_PATTERNS))
        except ImportError as exc:  # pragma: no cover - depends on installed extras
            raise AdapterError("huggingface_hub is missing; install the local extras") from exc
        except Exception as exc:  # noqa: BLE001 - network or cache failure
            raise AdapterError(
                f"cannot download embedding model {embedding_model!r}: {exc}"
            ) from exc
    model = SentenceTransformer(model_path, device="cpu")

    def encode(texts: Sequence[str]) -> Any:
        return model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return encode


class LocalAdapter:
    """Loads a trained artifact and scores states with one classifier per question."""

    name = "local"
    hosted = False

    def __init__(
        self,
        artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
        *,
        embedder: Embedder | None = None,
    ) -> None:
        directory = Path(artifact_dir)
        meta_path = directory / "metadata.json"
        model_path = directory / "model.pkl"
        if not meta_path.exists() or not model_path.exists():
            raise AdapterError(
                f"local adapter artifact not found in {directory}; "
                "run `make train` (python -m scripts.train_local) first"
            )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            blob = model_path.read_bytes()
        except (OSError, ValueError) as exc:
            raise AdapterError(f"cannot read local adapter artifact in {directory}: {exc}") from exc

        digest = hashlib.sha256(blob).hexdigest()
        if metadata.get("artifact_digest") != digest:
            raise AdapterError("local artifact digest mismatch; retrain with `make train`")
        try:
            bundle = pickle.loads(blob)
            classifiers = bundle["classifiers"]
            embedding_model = str(bundle["embedding_model"])
            calibrator = str(bundle["calibrator"])
            if not isinstance(classifiers, dict) or not classifiers:
                raise ValueError("no classifiers")
            # Store the index of class 1 so scoring needs no per-call lookup.
            loaded = {
                qid: (classifier, list(classifier.classes_).index(1))
                for qid, classifier in classifiers.items()
            }
        except Exception as exc:  # noqa: BLE001 - any unpickle/shape error is a bad artifact
            raise AdapterError(f"invalid local artifact: {exc}") from exc
        expected_version = format_model_version(embedding_model, calibrator, digest)
        if metadata.get("model_version") != expected_version:
            raise AdapterError("local artifact model_version mismatch")

        self.model_version = expected_version
        self._classifiers: dict[str, tuple[Any, int]] = loaded
        self._embedder: Embedder = embedder or make_embedder(embedding_model)

    def _score_sync(
        self, state_text: str, questions: dict[str, ModelQuestion]
    ) -> dict[str, Decision]:
        missing = sorted(set(questions) - set(self._classifiers))
        if missing:
            raise AdapterError(f"local artifact has no classifier for questions: {missing}")
        vector = self._embedder([state_text])
        out: dict[str, Decision] = {}
        for qid in questions:
            classifier, index = self._classifiers[qid]
            p = float(classifier.predict_proba(vector)[0][index])
            out[qid] = Decision(
                label=p >= 0.5,
                probability=p,
                confidence=max(p, 1.0 - p),
                model_version=self.model_version,
            )
        return out

    async def score(
        self, state_text: str, questions: dict[str, ModelQuestion]
    ) -> dict[str, Decision]:
        return await asyncio.to_thread(self._score_sync, state_text, questions)
