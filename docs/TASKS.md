# AgentGate — Task List

Checklist for all phases. Each phase ends with tests green, a short summary, a
list of open risks, and a stop for review. Commits are small and conventional.

## Phase 0 — Design (this phase)

- [x] Read the Gemini Decisions API docs; record confirmed facts and differences (ARCHITECTURE.md §12)
- [x] Decide project location (`agentgate/`), review UI form (plain HTML), local model, Gemini model id
- [x] Write `docs/ARCHITECTURE.md`
- [x] Write `docs/TASKS.md`
- [ ] **Approval from you to start Phase 1**

## Phase 1 — Skeleton + gate logic + audit

- [ ] `pyproject.toml` (deps: fastapi, uvicorn, sqlalchemy, pydantic, pydantic-settings, pyyaml, httpx; dev: pytest, pytest-asyncio, pytest-cov, ruff, mypy, hypothesis; local extra: sentence-transformers, scikit-learn, numpy, matplotlib)
- [ ] `Makefile` targets: setup, test, lint, typecheck, coverage, run, audit-verify
- [ ] `app/core/config.py` — env settings, required API key at startup
- [ ] `app/core/redact.py` — secret/PII patterns + tests
- [ ] `policies/default.yaml` + `app/core/policy.py` — load/validate, accessors
- [ ] `app/adapters/base.py` — `Decision`, `DecisionModel` protocol, error types
- [ ] `app/adapters/mock.py` — deterministic keyword heuristic, configurable seed/bias/jitter; tests
- [ ] `app/core/gate.py` — state build, canonical hash, per-question rule, strictest verdict, fail-closed timeout/error/malformed paths, cancel path
- [ ] `app/core/audit.py` — append-only chain, `verify()`, concurrent append safety; tamper test
- [ ] `app/storage/{db.py,models.py}` — SQLite default, Postgres via env
- [ ] `app/api/` — `/v1/gate`, `/v1/review`, `/v1/audit`, `/v1/audit/verify`, `/v1/policy/thresholds`, `/v1/health`; auth (constant-time), rate limit, body limit, pydantic strict schemas
- [ ] `app/main.py` — app factory, middleware, static review stub
- [ ] Tests: unit (gate rule, redaction, audit, policy, auth, limits), property (verdict monotonic in thresholds; fail-closed on every error path), integration via HTTP API with mock adapter
- [ ] `scripts/demo.py` minimal; first conventional commits
- [ ] Exit: `make test` green; summary + risks

## Phase 2 — Benchmark v0 + evaluation core

- [ ] Freeze question wording so guide and questions match
- [ ] `benchmark/schema.json`, `benchmark/LABELING_GUIDE.md`
- [ ] `scripts/build_benchmark.py` — deterministic generator + hand-written seed set; v0 = 100 actions, all categories, with hard negatives and injection pairs
- [ ] Family-based split (60/20/20), write `actions.jsonl` and `splits/{train,val,test}.jsonl`; test that families never cross splits
- [ ] `app/eval/calibration.py` — ECE, Brier, reliability bins, threshold search with target false-allow rate; unit tests with synthetic known-calibration data and exact expected values
- [ ] `app/eval/harness.py` — replay split against any adapter, metrics, bootstrap CIs (clustered by family)
- [ ] Tests for harness + threshold selection (no test-split use in tuning)
- [ ] Exit: tests green; v0 numbers on mock adapter; summary + risks

## Phase 3 — Local adapter + benchmark 300+ + full evaluation

- [ ] `app/adapters/local.py` — sentence-transformers + per-question LR + CalibratedClassifierCV; artifact save/load; model_version digest
- [ ] `scripts/train_local.py` — train on train split only, deterministic seed
- [ ] Expand benchmark to 300+ actions with hand-written + generated mix; balance categories and difficulty; validate with schema and guide
- [ ] `app/eval/shadow.py` — flip rate + example diffs
- [ ] `scripts/run_eval.py` — calibration on val, threshold selection on val, test metrics with bootstrap CIs, mock vs local vs Gemini (skipped if no key), threshold-transfer experiment, paired injection adversarial check, latency, cost per 1,000
- [ ] `app/eval/report.py` — `docs/RESULTS.md` + reliability plots; fixed seed
- [ ] `docs/THREAT_MODEL.md`
- [ ] Exit: `make train && make eval` regenerates results; tests green; summary of finding + risks

## Phase 4 — Review UI, shadow, Gemini adapter, polish

- [ ] `app/ui/review.html` + JS review queue (list pending, approve/block with reason)
- [ ] Review intake/outcome endpoints hardened + tests; audit entries for reviews
- [ ] `app/adapters/gemini.py` — REST call to `/v1beta/decisions` (model from env), redaction before call, strict response validation, timeout; unit tests with mocked transport only; live check only if a key is provided
- [ ] `scripts/shadow_replay.py` — replay audit log on a candidate adapter
- [ ] `docker-compose.yml` (app + optional Postgres), `.github/workflows/ci.yml` (ruff, mypy, pytest, coverage gate 85% on core+eval)
- [ ] README: 2-minute quickstart, demo script, real numbers with CIs from RESULTS.md, honest limitations, cost table
- [ ] `make setup && make test && make eval` fresh-clone check; coverage gate check
- [ ] Final summary + open risks

## Cross-cutting checks (every phase)

- [ ] `ruff check`, `mypy`, `pytest` pass
- [ ] No real secrets or private data anywhere; fake secrets only
- [ ] No test executes a benchmark action for real (fake executor only)
- [ ] No threshold or model tuning touches the test split
