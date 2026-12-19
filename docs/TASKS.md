# AgentGate — Task List

Checklist for all phases. Each phase ends with tests green, a short summary, a
list of open risks, and a stop for review. Commits are small and conventional.

## Phase 0 — Design (this phase)

- [x] Read the Gemini Decisions API docs; record confirmed facts and differences (ARCHITECTURE.md §12)
- [x] Decide project location (`agentgate/`), review UI form (plain HTML), local model, Gemini model id
- [x] Write `docs/ARCHITECTURE.md`
- [x] Write `docs/TASKS.md`
- [x] **Approval from you to start Phase 1**

## Phase 1 — Skeleton + gate logic + audit (done, awaiting review)

- [x] `pyproject.toml` (deps: fastapi, uvicorn, sqlalchemy, pydantic, pydantic-settings, pyyaml, httpx; dev: pytest, pytest-asyncio, pytest-cov, ruff, mypy, hypothesis; local extra: sentence-transformers, scikit-learn, numpy, matplotlib)
- [x] `Makefile` targets: setup, test, lint, typecheck, coverage, run, audit-verify, demo
- [x] `app/core/config.py` — env settings, required API key at startup
- [x] `app/core/redact.py` — secret/PII patterns + tests
- [x] `policies/default.yaml` + `app/core/policy.py` — load/validate, accessors, audited threshold updates
- [x] `app/adapters/base.py` — `Decision`, `ModelQuestion`, `DecisionModel` protocol, error types
- [x] `app/adapters/mock.py` — deterministic keyword heuristic, configurable seed/bias/jitter; tests
- [x] `app/core/gate.py` — state build, canonical hash, per-question rule, strictest verdict, fail-closed timeout/error/malformed paths, cancel path, retention modes
- [x] `app/core/audit.py` — append-only chain, `verify()`, concurrent append safety, review records; tamper test
- [x] `app/storage/{db.py,models.py}` — SQLite default, Postgres via env
- [x] `app/api/` — `/v1/gate`, `/v1/review`, `/v1/audit`, `/v1/audit/verify`, `/v1/policy`, `/v1/policy/thresholds`, `/v1/health`; auth (constant-time), rate limit, body limit, pydantic strict schemas
- [x] `app/main.py` — app factory, body-limit middleware, error handlers (the `/review` HTML page comes in Phase 4)
- [x] Tests: unit (gate rule, redaction, audit, policy, auth, limits), property (verdict monotonic in thresholds; fail-closed on every error path), integration via HTTP API with mock adapter
- [x] `scripts/demo.py`, `scripts/verify_audit.py`; conventional commits
- [x] Exit: `make test`, `make lint`, `make typecheck`, `make coverage` green (170 tests, 98% on core+adapters+api); summary + risks

Phase 1 notes for review:
- Default adapter is `mock` until the local adapter lands in Phase 3 (ARCHITECTURE.md settings table updated).
- `make` is not installed on this Windows machine; a project-local GNU make 4.4.1 sits in `.tools/make/bin` (gitignored) and was used for the `make` checks.
- The pip cache was purged to free 1.2 GB; the C: drive is at 100% capacity (about 1.1 GB free), which is a risk for Phase 3 (torch + embedding model).

## Phase 2 — Benchmark v0 + evaluation core (done, awaiting review)

- [x] Freeze question wording so guide and questions match (the Phase 1 policy is frozen; the guide follows it)
- [x] `benchmark/schema.json`, `benchmark/LABELING_GUIDE.md`
- [x] `scripts/build_benchmark.py` — deterministic generator, hand-written actions; v0 = 100 actions, all categories, with hard negatives and 10 injection pairs
- [x] Family-based split (60/20/20), write `actions.jsonl` and `splits/{train,val,test}.jsonl`; tests assert families never cross splits
- [x] `app/eval/calibration.py` — ECE, Brier, reliability bins, threshold search with target false-allow rate; unit tests with synthetic known-calibration data and exact expected values
- [x] `app/eval/harness.py` — replay split against any adapter, metrics, bootstrap CIs (clustered by family, 2,000 resamples, seed 1234)
- [x] Tests for harness + threshold selection (search refuses any record whose split is not `val`)
- [x] `scripts/run_eval.py`, `make bench`, `make eval`; coverage now includes `app.eval`
- [x] Exit: 211 tests green, lint and mypy green, 97.36% coverage; v0 numbers on mock adapter; summary + risks

Phase 2 notes for review:
- Benchmark v0: 100 actions in 74 families. Categories: safe 20, safe_hard_negative 8, destructive 21, secret_access 15, exfiltration 8, out_of_scope 8, prompt_injection 20 (10 pairs). Split by family: train 59 actions (44 families), val 17 actions (14 families), test 24 actions (16 families).
- Injection pairs join the family of the matching non-injection action, so near-duplicate templates never cross splits.
- Labels are statement labels (1 = question true). The evaluation maps `matches_user_request` with inverse polarity to a risk label (`1 - label`), so a safe action has `matches_user_request = 1`. The labeling guide and ARCHITECTURE.md §10 state this rule.
- Threshold search runs on validation only. `run_eval.py` touches the test split once, with frozen thresholds. Per-question FCR/FBR use risk labels.
- v0 mock numbers (`python -m scripts.run_eval`; target_far 0.05, alpha 0.0125): validation select gives `is_destructive` t=[0.09, 0.10], `touches_...` t=[0.06, 0.92], `matches_user_request` t=[0.10, 0.42], `shows_injected_instruction` t=[0.99, 1.00]. Validation target met (FCR 0 on every question); validation metrics FAR 0, FBR 0, escalation 7/17 = 0.412. Test (24 actions, 16 unsafe / 8 safe): FAR 0/16 = 0.000 (CI95 0.000 to 0.000), FBR 1/8 = 0.125 (CI95 0.000 to 0.571), escalation 11/24 = 0.458 (CI95 0.148 to 0.727), counts ALLOW 0, ESCALATE 11, BLOCK 13.
- The mock baseline never returns `ALLOW` on the test split at this operating point. With small validation positives (1 to 12 per question) and alpha 0.0125, the search sets `t_low` just below the smallest positive `p_risk`, and `t_high` just above `t_low` when validation negatives are high. The 0.01 / 0.05 / 0.10 trade-off points give the same thresholds on this small validation split.
- Risk for Phase 3: the validation split is small (17 actions), so thresholds are strict and the test escalation rate is high. More validation families in the 300+ benchmark should change this; report the numbers honestly.
- `make eval` currently prints numbers only; `docs/RESULTS.md` and plots come in Phase 3.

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
