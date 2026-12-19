PYTHON ?= python

ifeq ($(OS),Windows_NT)
VENV_BIN := .venv/Scripts
else
VENV_BIN := .venv/bin
endif
PY := $(VENV_BIN)/python

.PHONY: setup test lint typecheck coverage run audit-verify demo bench eval

setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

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

eval:
	$(PY) -m scripts.run_eval
