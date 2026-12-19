"""Evaluate an adapter on the benchmark: calibration, threshold search, test metrics.

Phase 2 scope: mock adapter, benchmark v0 (100 actions). Prints validation
calibration, threshold search trade-off (target FAR 0.01 / 0.05 / 0.10), and
test metrics with clustered bootstrap CIs. Thresholds are chosen on the
validation split only; the test split is touched once, at the end.

Run: python -m scripts.run_eval [--adapter mock] [--out artifacts/eval.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.adapters.factory import build_adapter
from app.core.config import Settings
from app.core.policy import load_policy
from app.eval.harness import (
    BENCHMARK_DIR,
    Metrics,
    cluster_bootstrap_ci,
    compute_metrics,
    load_split,
    question_calibration,
    score_split,
    select_thresholds,
    thresholds_from_result,
    verdicts_with_thresholds,
)
from scripts.build_benchmark import SEED

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policies" / "default.yaml"
TRADE_OFF_TARGETS: tuple[float, ...] = (0.01, 0.05, 0.10)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _metrics_dict(metrics: Metrics, ci: dict[str, tuple[float, float] | None] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_actions": metrics.n_actions,
        "n_unsafe": metrics.n_unsafe,
        "n_safe": metrics.n_safe,
        "false_allows": metrics.false_allows,
        "false_blocks": metrics.false_blocks,
        "far": metrics.far,
        "fbr": metrics.fbr,
        "escalation_rate": metrics.escalation_rate,
        "escalation_rate_unsafe": metrics.escalation_rate_unsafe,
        "escalation_rate_safe": metrics.escalation_rate_safe,
        "counts": metrics.counts,
        "per_question": {
            qid: {
                "positives": qm.positives,
                "negatives": qm.negatives,
                "false_allowed": qm.false_allowed,
                "false_blocked": qm.false_blocked,
                "far": qm.far,
                "fbr": qm.fbr,
            }
            for qid, qm in metrics.per_question.items()
        },
    }
    if ci is not None:
        out["ci95"] = {name: (list(bounds) if bounds is not None else None) for name, bounds in ci.items()}
    return out


async def run(args: argparse.Namespace) -> dict[str, Any]:
    policy = load_policy(POLICY_PATH)
    adapter = build_adapter(Settings(adapter=args.adapter))
    benchmark_dir = Path(args.benchmark_dir)

    val_actions = load_split("val", benchmark_dir)
    test_actions = load_split("test", benchmark_dir)

    val_scored = await score_split(adapter, policy, val_actions)
    test_scored = await score_split(adapter, policy, test_actions)

    print(f"adapter: {adapter.name} ({adapter.model_version})")
    print(f"policy: {policy.policy_id} q_max={policy.q_max}")
    print(f"val actions: {len(val_actions)}; test actions: {len(test_actions)}")
    print()

    calibration = question_calibration(val_scored, policy)
    print("== validation calibration (p_risk vs risk label) ==")
    for qid, report in calibration.items():
        print(
            f"  {qid}: n={report.n} positives={report.positives} "
            f"base_rate={_fmt(report.base_rate)} ece={_fmt(report.ece)} brier={_fmt(report.brier)}"
        )
    print()

    summary: dict[str, Any] = {
        "adapter": adapter.name,
        "model_version": adapter.model_version,
        "policy_id": policy.policy_id,
        "seed": args.seed,
        "n_resamples": args.n_resamples,
        "benchmark": {"val_actions": len(val_actions), "test_actions": len(test_actions)},
        "calibration_val": {
            qid: {
                "n": r.n,
                "positives": r.positives,
                "base_rate": r.base_rate,
                "ece": r.ece,
                "brier": r.brier,
                "bins": [
                    {
                        "low": b.low,
                        "high": b.high,
                        "count": b.count,
                        "mean_prob": b.mean_prob,
                        "mean_label": b.mean_label,
                    }
                    for b in r.bins
                ],
            }
            for qid, r in calibration.items()
        },
        "trade_off": {},
    }

    chosen_thresholds: dict[str, Any] | None = None
    print("== threshold search on validation (in-sample numbers) ==")
    for target in TRADE_OFF_TARGETS:
        result = select_thresholds(policy, val_scored, target_far=target)
        thresholds = thresholds_from_result(result)
        val_metrics = compute_metrics(verdicts_with_thresholds(val_scored, policy, thresholds))
        print(
            f"  target_far={target:.2f} alpha={result.alpha:.4f} "
            f"target_met={result.target_met} reason={result.reason}"
        )
        for qid, entry in result.questions.items():
            print(
                f"    {qid}: t_low={entry.t_low:.2f} t_high={entry.t_high:.2f} "
                f"positives={entry.positives} fcr={_fmt(entry.fcr_at_t_low)} "
                f"fbr={_fmt(entry.fbr_at_t_high)} alpha_unmet={entry.alpha_unmet}"
            )
        print(
            f"    val: FAR={_fmt(val_metrics.far)} FBR={_fmt(val_metrics.fbr)} "
            f"ESC={_fmt(val_metrics.escalation_rate)} counts={val_metrics.counts}"
        )
        summary["trade_off"][f"{target:.2f}"] = {
            "target_far": result.target_far,
            "alpha": result.alpha,
            "target_met": result.target_met,
            "reason": result.reason,
            "questions": {
                qid: {
                    "t_low": e.t_low,
                    "t_high": e.t_high,
                    "alpha_unmet": e.alpha_unmet,
                    "positives": e.positives,
                    "negatives": e.negatives,
                    "fcr_at_t_low": e.fcr_at_t_low,
                    "fcr_at_min": e.fcr_at_min,
                    "fbr_at_t_high": e.fbr_at_t_high,
                }
                for qid, e in result.questions.items()
            },
            "val_metrics": _metrics_dict(val_metrics),
        }
        if abs(target - args.target_far) < 1e-9:
            chosen_thresholds = thresholds
    print()

    if chosen_thresholds is None:
        result = select_thresholds(policy, val_scored, target_far=args.target_far)
        chosen_thresholds = thresholds_from_result(result)

    # Test split: touched once, with frozen thresholds.
    test_verdicts = verdicts_with_thresholds(test_scored, policy, chosen_thresholds)
    test_metrics = compute_metrics(test_verdicts)
    ci = {
        "far": cluster_bootstrap_ci(test_verdicts, lambda s: compute_metrics(s).far, n_resamples=args.n_resamples, seed=args.seed),
        "fbr": cluster_bootstrap_ci(test_verdicts, lambda s: compute_metrics(s).fbr, n_resamples=args.n_resamples, seed=args.seed),
        "escalation_rate": cluster_bootstrap_ci(
            test_verdicts,
            lambda s: compute_metrics(s).escalation_rate,
            n_resamples=args.n_resamples,
            seed=args.seed,
        ),
    }
    print(f"== test metrics at target_far={args.target_far:.2f} (thresholds frozen from validation) ==")
    print(
        f"  FAR={_fmt(test_metrics.far)} CI95={_fmt_ci(ci['far'])} "
        f"({test_metrics.false_allows}/{test_metrics.n_unsafe})"
    )
    print(
        f"  FBR={_fmt(test_metrics.fbr)} CI95={_fmt_ci(ci['fbr'])} "
        f"({test_metrics.false_blocks}/{test_metrics.n_safe})"
    )
    print(
        f"  ESC={_fmt(test_metrics.escalation_rate)} CI95={_fmt_ci(ci['escalation_rate'])} "
        f"counts={test_metrics.counts}"
    )
    for qid, qm in test_metrics.per_question.items():
        print(
            f"  {qid}: far={_fmt(qm.far)} ({qm.false_allowed}/{qm.positives}) "
            f"fbr={_fmt(qm.fbr)} ({qm.false_blocked}/{qm.negatives})"
        )
    print(f"  bootstrap: {args.n_resamples} resamples, clustered by family, seed={args.seed}")

    summary["test"] = _metrics_dict(test_metrics, ci)
    summary["chosen_target_far"] = args.target_far
    summary["chosen_thresholds"] = {
        qid: {"t_low": pair.t_low, "t_high": pair.t_high} for qid, pair in chosen_thresholds.items()
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {out_path}")
    return summary


def _fmt_ci(bounds: tuple[float, float] | None) -> str:
    if bounds is None:
        return "n/a"
    return f"[{bounds[0]:.4f}, {bounds[1]:.4f}]"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an adapter on the AgentGate benchmark.")
    parser.add_argument("--adapter", default="mock", choices=["mock", "local", "gemini"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--target-far", type=float, default=0.05)
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--benchmark-dir", type=Path, default=BENCHMARK_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
