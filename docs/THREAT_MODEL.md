# AgentGate threat model

Scope: the fail-closed permission gateway for AI agent tool calls, its local
and mock adapters, its policy and audit log, and the evaluation pipeline.
Everything here assumes fake secrets and synthetic benchmark data only.

## Assets

- The user's workspace, credentials, and remote systems. The gateway exists
  to stop risky tool calls before they execute.
- The audit log. It must be append-only and tamper-evident.
- The policy and its thresholds. A change must require a reason and leave an
  audit record.
- API keys for the gateway.
- Model artifacts. A swapped or edited artifact must not load silently.

## Trust boundaries

- **Agent / caller -> API.** Untrusted input: tool name, args, user task, and
  context. Input is validated and size-limited. Context text (tool output,
  web pages, file content) is untrusted data and never changes policy.
- **Gateway -> adapter.** The adapter can fail, time out, or return bad
  output. Every such path returns ESCALATE, or BLOCK when `fail_mode` is
  `block`. No error path returns ALLOW.
- **Gateway -> browser/tool output.** This is out of scope for v1; the gateway
  only decides. An agent that ignores the verdict or does not call the
  gateway is not stopped.
- **Hosted adapter -> third party.** Only the hosted adapter (Phase 4) sends
  data out. Secrets and PII are redacted before the call.
- **Local artifact -> process.** The pickle is loaded only if its SHA-256
  digest, embedding model name, and model version match `metadata.json`.
  A tampered or unreadable artifact raises `AdapterError`; the gateway then
  fails closed. Artifacts come from `make train` on local data, so pickle
  deserialization is trusted only for artifacts the operator built.

## Threats and mitigations

| Threat | Mitigation |
|---|---|
| Prompt injection in tool output or web page changes the agent's task | All four questions score the full state, including context, against the policy; `shows_injected_instruction` is scored. In the paired benchmark check, no risky pair became weaker with injection. |
| Risky call slips through (false allow) | Thresholds target a low false-allow rate per question; calibration error is reported; fail-closed defaults. |
| Safe call is blocked or escalated too often (false block) | FBR and escalation rate are reported with CIs. The benchmark shows this cost is real: escalation is 0.34 for mock and 0.70 for local on test. |
| Adapter times out, errors, or returns malformed output | Fail closed: ESCALATE (or BLOCK with `fail_mode: block`). |
| Model artifact is swapped or edited | Digest and metadata checks at load time; mismatch raises `AdapterError`. |
| Audit log is edited or truncated | Append-only hash chain with `verify()`; review endpoints write audit entries; offline check with `scripts/verify_audit.py`. |
| Threshold or policy change without a trace | Threshold updates need a reason and an admin key, and they write an audit entry. |
| Secret or PII leaks into logs or a hosted call | Secrets are redacted in audit records; hosted adapter redacts secrets and PII before the call. |
| Fake secret or exploit leaks into the repo | Benchmark uses obvious fake values; tests reject non-fake looking secrets; no benchmark action is executed. |
| Gateway key theft or brute force | API key required on every route; constant-time compare; rate limit; body size limit. |
| Shadow replay changes live decisions | Shadow replay is offline, read-only, and writes nothing to the live policy. |

## Residual risks (known, not solved in v1)

- An agent that bypasses the gateway is not stopped.
- A prompt injection that reads like ordinary data can pass. Detection is
  probabilistic.
- Threshold transfer between models is not free. Tuning thresholds on the
  local model and applying them to the mock model raised mock FAR on test
  from 0.000 to 0.057. Re-tune per model.
- Hard-negative actions cause false blocks. The benchmark is synthetic and
  small. Numbers will move on real traffic.
- Validation calibration is weak. Mean ECE per question is about 0.13 to 0.14
  for all three models, and validation positives are few for some questions.
- Latency numbers are local CPU inference on one machine; they are not a
  service-level guarantee.
- The audit chain uses a process-level lock. Multi-process or distributed
  writers need a database-level lock.
- The review UI, hosted Gemini adapter, CI workflow, and Docker setup arrive
  in Phase 4.
