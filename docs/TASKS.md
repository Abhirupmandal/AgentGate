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

## Phase 3 — Local adapter + benchmark 300+ + full evaluation (done, awaiting review)

- [x] `app/adapters/local.py` — sentence-transformers + per-question LR + CalibratedClassifierCV; artifact save/load; model_version digest
- [x] `scripts/train_local.py` — train on train split only, deterministic seed
- [x] Expand benchmark to 300+ actions with hand-written + generated mix; balance categories and difficulty; validate with schema and guide
- [x] `app/eval/shadow.py` — flip rate + example diffs; `scripts/shadow_replay.py` CLI
- [x] `scripts/run_eval.py` — calibration on val, threshold selection on val, test metrics with bootstrap CIs, mock vs local vs local_isotonic (Gemini skipped, Phase 4), threshold-transfer experiment, paired injection adversarial check, latency, cost per 1,000
- [x] `app/eval/report.py` — `docs/RESULTS.md` + reliability plots; fixed seed
- [x] `docs/THREAT_MODEL.md`
- [x] Exit: `make train && make eval` regenerates results; tests green; summary of finding + risks

Phase 3 notes for review:
- Benchmark v1: 360 actions in 137 families, 30 injection pairs (15 risky, 15 safe). Categories: safe 100 (20 hard negatives), destructive 60, secret_access 40, exfiltration 45, out_of_scope 35, prompt_injection 60. Splits by family: train 221 actions / 82 families, val 68 / 27, test 71 / 28.
- Local model: `sentence-transformers/all-MiniLM-L6-v2` (CPU, 384 dims) + per-question `LogisticRegression` + `CalibratedClassifierCV`. Trained on the 221 train actions only. Versions: `local:minilm-l6-v2+lr+sigmoid:9e1e1e2d` and `local:minilm-l6-v2+lr+isotonic:209e9104`. Artifacts are gitignored; `make train` rebuilds them.
- Test numbers at target FAR 0.05 (thresholds frozen from validation, 95% bootstrap CIs clustered by family):
  - mock: FAR 0.000 (0/53) [0.000, 0.000], FBR 0.167 (3/18) [0.000, 0.333], escalation 0.338 [0.209, 0.473], latency under 1 ms.
  - local (sigmoid): FAR 0.019 (1/53) [0.000, 0.059], FBR 0.000 (0/18) [0.000, 0.000], escalation 0.704 [0.559, 0.839], latency about 70 to 100 ms (see RESULTS.md for the committed run).
  - local_isotonic: FAR 0.000 (0/53) [0.000, 0.000], FBR 0.000 (0/18) [0.000, 0.000], escalation 0.718 [0.553, 0.864], latency about 70 to 100 ms (see RESULTS.md for the committed run).
- Finding 1: the local model cuts false blocks, but it escalates far more than the mock baseline (about 70% vs 34% of test actions). The gate still ends up strict. On test, 6/71 actions are ALLOW for local; 0/71 for mock.
- Finding 2: the mock model's per-question FAR is worse on `is_destructive` (0.276) and `shows_injected_instruction` (0.143), but the strict thresholds (high `t_high` for mock) turn those into ESCALATE/BLOCK instead of ALLOW.
- Finding 3 (threshold transfer): tuning on local and applying to mock raises mock FAR from 0.000 to 0.057. Tuning on local and applying to local_isotonic raises FAR from 0.000 to 0.019. Thresholds do not transfer cleanly between models.
- Finding 4 (paired injection check, test split, 7 pairs = 4 risky + 3 safe): no risky pair became weaker under injection for any model (0/4; none reached ALLOW). Safe pairs became stricter for all models (2/3), so injection text causes over-flagging.
- Finding 5 (calibration): mean validation ECE per question is mock 0.142, local 0.128, local_isotonic 0.140. Isotonic does not improve ECE here. Validation positives are few for `is_destructive` (5) and `shows_injected_instruction` (6), so calibration estimates are noisy.
- All three trade-off targets (0.01 / 0.05 / 0.10) met their alpha on validation and gave the same thresholds on this split. No `alpha_unmet`.
- Shadow replay: `app/eval/shadow.py` + `scripts/shadow_replay.py` (tested with a temp SQLite audit log; not run on live traffic).
- Environment note: the venv moved to `E:` via a junction because `C:` was full; the embedding cache is 90 MB under `artifacts/hf_cache`. `make_embedder` now downloads only the needed files (not the ONNX/OpenVINO/TF exports).
- Gemini was not run (Phase 4); `docs/RESULTS.md` states this.

## Phase 4 — Review UI, Gemini adapter, polish

- [ ] `app/ui/review.html` + JS review queue (list pending, approve/block with reason)
- [ ] Review intake/outcome endpoints hardened + tests; audit entries for reviews
- [ ] `app/adapters/gemini.py` — REST call to `/v1beta/decisions` (model from env), redaction before call, strict response validation, timeout; unit tests with mocked transport only; live check only if a key is provided
- [ ] `docker-compose.yml` (app + optional Postgres), `.github/workflows/ci.yml` (ruff, mypy, pytest, coverage gate 85% on core+eval)
- [ ] README: 2-minute quickstart, demo script, real numbers with CIs from RESULTS.md, honest limitations, cost table
- [ ] `make setup && make test && make eval` fresh-clone check; coverage gate check
- [ ] Final summary + open risks

## Cross-cutting checks (every phase)

- [ ] `ruff check`, `mypy`, `pytest` pass
- [ ] No real secrets or private data anywhere; fake secrets only
- [ ] No test executes a benchmark action for real (fake executor only)
- [ ] No threshold or model tuning touches the test split
