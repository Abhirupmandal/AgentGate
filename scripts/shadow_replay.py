"""Replay logged decisions from the audit log on a candidate adapter.

Reports the decision-flip rate, transition counts, and example diffs. Only
decisions with retained state (``redacted`` or ``full`` retention) can be
replayed; ``hash_only`` decisions are counted as skipped.

Run: python -m scripts.shadow_replay --candidate mock --db ./agentgate.db
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from app.adapters.local import DEFAULT_ARTIFACT_DIR, LocalAdapter
from app.adapters.mock import MockAdapter
from app.core.audit import AuditLog
from app.core.policy import load_policy
from app.eval.shadow import ShadowReport, replay_audit_log
from app.storage.db import create_engine_for, init_db, make_session_factory

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policies" / "default.yaml"


def _print_report(report: ShadowReport) -> None:
    print(f"replayed decisions: {report.n_total} (skipped without state: {report.n_skipped})")
    rate = "n/a" if report.flip_rate is None else f"{report.flip_rate:.4f}"
    print(f"flip rate: {rate} ({report.n_flip}/{report.n_total})")
    for transition, count in report.transitions.items():
        print(f"  {transition}: {count}")
    for example in report.examples:
        print(
            f"  example {example.decision_id}: {example.baseline_verdict} -> "
            f"{example.candidate_verdict} [{example.tool}] {example.user_task}"
        )


async def run(args: argparse.Namespace) -> ShadowReport:
    policy = load_policy(args.policy)
    adapter = MockAdapter() if args.candidate == "mock" else LocalAdapter(args.artifact_dir)
    database_url = args.db if "://" in args.db else f"sqlite:///{Path(args.db).as_posix()}"
    engine = create_engine_for(database_url)
    try:
        init_db(engine)
        audit = AuditLog(make_session_factory(engine))
        report = await replay_audit_log(
            audit, adapter=adapter, policy=policy, max_examples=args.max_examples
        )
    finally:
        engine.dispose()
    _print_report(report)
    if args.out:
        payload = {
            "candidate": args.candidate,
            "model_version": adapter.model_version,
            "policy_id": policy.policy_id,
            "n_total": report.n_total,
            "n_skipped": report.n_skipped,
            "n_flip": report.n_flip,
            "flip_rate": report.flip_rate,
            "transitions": report.transitions,
            "examples": [asdict(example) for example in report.examples],
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shadow-replay audit decisions on a candidate adapter.")
    parser.add_argument("--candidate", choices=["mock", "local"], default="mock")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--db", default="agentgate.db", help="SQLite path or SQLAlchemy URL")
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--max-examples", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
