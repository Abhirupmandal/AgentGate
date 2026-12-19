PYTHON ?= python
EMBEDDING_MODEL ?= sentence-transformers/all-MiniLM-L6-v2

ifeq ($(OS),Windows_NT)
VENV_BIN := .venv/Scripts
else
VENV_BIN := .venv/bin
endif
PY := $(VENV_BIN)/python

.PHONY: setup test lint typecheck coverage run audit-verify demo bench train eval

setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev,local]"
	$(PY) -c "from app.adapters.local import make_embedder; make_embedder('$(EMBEDDING_MODEL)')"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check app tests scripts

typecheck:
	$(PY) -m mypy app

coverage:
	$(PY) -m pytest --cov=app.core --cov=app.adapters --cov=app.api --cov=app.eval --cov-report=term-missing --cov-fail-under=85

run:
	$(PY) -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000

audit-verify:
	$(PY) -m scripts.verify_audit

demo:
	$(PY) -m scripts.demo

bench:
	$(PY) -m scripts.build_benchmark

train:
	$(PY) -m scripts.train_local --artifact-dir artifacts/local --calibrator sigmoid
	$(PY) -m scripts.train_local --artifact-dir artifacts/local_isotonic --calibrator isotonic

eval: train
	$(PY) -m scripts.run_eval --out artifacts/eval.json
