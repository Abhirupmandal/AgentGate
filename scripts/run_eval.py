"""Full evaluation: calibration, threshold search, test metrics, transfer, injections.

Runs calibration and threshold selection on the validation split only, then
evaluates the test split once with frozen thresholds. Compares the mock
baseline, the local adapter, and (when trained) the isotonic local variant.
Writes ``docs/RESULTS.md``, reliability plots in ``docs/plots/``, and (with
``--out``) a JSON summary. Gemini is not run in this phase.

Run: python -m scripts.run_eval --out artifacts/eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.adapters.base import DecisionModel
from app.adapters.local import LocalAdapter
from app.adapters.mock import MockAdapter
from app.core.policy import Policy, ThresholdPair, load_policy
from app.eval.calibration import ThresholdSearchResult, thresholds_from_result
from app.eval.harness import (
    BENCHMARK_DIR,
    Metrics,
    bootstrap_metrics,
    compute_metrics,
    latency_stats,
    load_actions,
    load_split,
    paired_injection_check,
    question_calibration,
    score_split,
    select_thresholds,
    verdicts_with_thresholds,
)
from app.eval.report import write_results
from scripts.build_benchmark import SEED

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policies" / "default.yaml"
RESULTS_PATH = ROOT / "docs" / "RESULTS.md"
PLOTS_DIR = ROOT / "docs" / "plots"
TRADE_OFF_TARGETS: tuple[float, ...] = (0.01, 0.05, 0.10)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fmt_ci(bounds: tuple[float, float] | None) -> str:
    if bounds is None:
        return "n/a"
    return f"[{bounds[0]:.4f}, {bounds[1]:.4f}]"


def _metrics_dict(
    metrics: Metrics, ci: dict[str, tuple[float, float] | None] | None = None
) -> dict[str, Any]:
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
        out["ci95"] = {
            name: (list(bounds) if bounds is not None else None) for name, bounds in ci.items()
        }
    return out


def _benchmark_meta(benchmark_dir: Path) -> dict[str, Any]:
    all_actions = load_actions(benchmark_dir / "actions.jsonl")
    splits: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        actions = load_split(split, benchmark_dir)
        splits[split] = {
            "actions": len(actions),
            "families": len({action.family for action in actions}),
        }
    return {
        "n_actions": len(all_actions),
        "n_families": len({action.family for action in all_actions}),
        "n_pairs": len({action.pair_id for action in all_actions if action.pair_id is not None}),
        "splits": splits,
    }


def _hardware() -> str:
    uname = platform.uname()
    return (
        f"{uname.system} {uname.release} ({uname.machine}), {os.cpu_count()} logical CPUs, "
        f"Python {platform.python_version()}, CPU inference"
    )


def _build_models(names: Sequence[str], args: argparse.Namespace) -> dict[str, DecisionModel]:
    models: dict[str, DecisionModel] = {}
    for raw in names:
        name = raw.strip()
        if name == "mock":
            models[name] = MockAdapter()
        elif name == "local":
            models[name] = LocalAdapter(args.artifact_dir)
        elif name == "local_isotonic":
            if not (Path(args.isotonic_artifact_dir) / "metadata.json").exists():
                print(f"skipping local_isotonic: no artifact in {args.isotonic_artifact_dir}")
                continue
            models[name] = LocalAdapter(args.isotonic_artifact_dir)
        else:
            raise ValueError(f"unknown model: {name}")
    if not models:
        raise ValueError("no models to evaluate")
    return models


async def _evaluate_model(
    name: str,
    adapter: DecisionModel,
    policy: Policy,
    val_actions: list[Any],
    test_actions: list[Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    val_scored = await score_split(adapter, policy, val_actions)
    test_scored = await score_split(adapter, policy, test_actions)
    calibration = question_calibration(val_scored, policy)

    print(f"== model: {name} ({adapter.model_version}) ==")
    print("  validation calibration:")
    for qid, report in calibration.items():
        print(
            f"    {qid}: n={report.n} positives={report.positives} "
            f"base_rate={_fmt(report.base_rate)} ece={_fmt(report.ece)} brier={_fmt(report.brier)}"
        )

    targets = sorted(set(TRADE_OFF_TARGETS) | {args.target_far})
    trade_off: dict[str, Any] = {}
    chosen_result: ThresholdSearchResult | None = None
    chosen_thresholds: dict[str, ThresholdPair] = {}
    print("  threshold search on validation (in-sample):")
    for target in targets:
        result = select_thresholds(policy, val_scored, target_far=target)
        thresholds = thresholds_from_result(result)
        val_metrics = compute_metrics(verdicts_with_thresholds(val_scored, policy, thresholds))
        if not result.target_met:
            print(f"    WARNING target_far={target:.2f}: {result.reason}")
        print(
            f"    target_far={target:.2f} alpha={result.alpha:.4f} target_met={result.target_met} "
            f"val FAR={_fmt(val_metrics.far)} FBR={_fmt(val_metrics.fbr)} "
            f"ESC={_fmt(val_metrics.escalation_rate)}"
        )
        trade_off[f"{target:.2f}"] = {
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
            chosen_result, chosen_thresholds = result, thresholds
    if chosen_result is None:  # pragma: no cover - targets always includes args.target_far
        raise RuntimeError("chosen target FAR was not evaluated")

    # Test split: touched once, with thresholds frozen from validation.
    test_verdicts = verdicts_with_thresholds(test_scored, policy, chosen_thresholds)
    test_metrics = compute_metrics(test_verdicts)
    ci = bootstrap_metrics(test_verdicts, n_resamples=args.n_resamples, seed=args.seed)
    adversarial = paired_injection_check(test_verdicts)
    latencies = latency_stats([entry.latency_ms for entry in test_scored])
    print(
        f"  test (target_far={args.target_far:.2f}): FAR={_fmt(test_metrics.far)} "
        f"CI95={_fmt_ci(ci['far'])} FBR={_fmt(test_metrics.fbr)} CI95={_fmt_ci(ci['fbr'])} "
        f"ESC={_fmt(test_metrics.escalation_rate)} CI95={_fmt_ci(ci['escalation_rate'])} "
        f"counts={test_metrics.counts} latency p50/p95={_fmt(latencies['p50'], 2)}/"
        f"{_fmt(latencies['p95'], 2)}ms"
    )
    if adversarial["n_pairs"]:
        print(
            f"  injection pairs on test: risky weaker {adversarial['risky_weaker']}/"
            f"{adversarial['risky_total']} (ALLOW {adversarial['risky_allow']}), "
            f"safe stricter {adversarial['safe_stricter']}/{adversarial['safe_total']}"
        )

    model_summary: dict[str, Any] = {
        "name": name,
        "model_version": adapter.model_version,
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
        "trade_off": trade_off,
        "chosen_target_far": args.target_far,
        "chosen_thresholds": {
            qid: {"t_low": pair.t_low, "t_high": pair.t_high}
            for qid, pair in chosen_thresholds.items()
        },
        "test": _metrics_dict(test_metrics, ci),
        "latency_ms": latencies,
        "cost_per_1000_usd": 0.0,
        "cost_note": "$0 billed (in-process heuristic)" if name == "mock" else "$0 billed (local CPU)",
        "adversarial_pairs": adversarial,
    }
    artifacts = {
        "test_scored": test_scored,
        "chosen_result": chosen_result,
        "test_metrics": test_metrics,
    }
    return model_summary, artifacts


def _threshold_transfer(
    entries: dict[str, tuple[dict[str, Any], dict[str, Any]]], policy: Policy
) -> list[dict[str, Any]]:
    """Tune thresholds on validation with model A, apply to test with model B."""
    rows: list[dict[str, Any]] = []
    for tune, (tune_summary, tune_art) in entries.items():
        thresholds = thresholds_from_result(tune_art["chosen_result"])
        for apply, (apply_summary, apply_art) in entries.items():
            if tune == apply:
                continue
            transfer_metrics = compute_metrics(
                verdicts_with_thresholds(apply_art["test_scored"], policy, thresholds)
            )
            far_apply_self = apply_summary["test"]["far"]
            delta = (
                None
                if transfer_metrics.far is None or far_apply_self is None
                else transfer_metrics.far - far_apply_self
            )
            rows.append(
                {
                    "tune": tune,
                    "apply": apply,
                    "far_tuned_self": tune_summary["test"]["far"],
                    "far_transfer": transfer_metrics.far,
                    "far_apply_self": far_apply_self,
                    "delta_far": delta,
                }
            )
    return rows


async def run(args: argparse.Namespace) -> dict[str, Any]:
    policy = load_policy(args.policy)
    benchmark_dir = Path(args.benchmark_dir)
    val_actions = load_split("val", benchmark_dir)
    test_actions = load_split("test", benchmark_dir)
    models = _build_models(args.models.split(","), args)

    entries: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for name, adapter in models.items():
        entries[name] = await _evaluate_model(
            name, adapter, policy, val_actions, test_actions, args
        )
    model_summaries = {name: summary for name, (summary, _) in entries.items()}
    transfer = _threshold_transfer(entries, policy)
    print("== threshold transfer (validation-tuned thresholds applied to test) ==")
    for row in transfer:
        print(
            f"  {row['tune']} -> {row['apply']}: FAR(A->B)={_fmt(row['far_transfer'])} "
            f"FAR(B->B)={_fmt(row['far_apply_self'])} delta={_fmt(row['delta_far'])}"
        )

    summary: dict[str, Any] = {
        "meta": {
            "seed": args.seed,
            "n_resamples": args.n_resamples,
            "policy_id": policy.policy_id,
            "generated_by": "python -m scripts.run_eval",
            "benchmark": _benchmark_meta(benchmark_dir),
            "hardware": _hardware(),
            "not_run": [
                "gemini: the hosted adapter arrives in Phase 4 and needs GEMINI_API_KEY; not run"
            ],
        },
        "models": model_summaries,
        "threshold_transfer": transfer,
    }

    written = write_results(summary, Path(args.results), Path(args.plots))
    for path in written:
        print(f"wrote {path}")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate AgentGate adapters on the benchmark.")
    parser.add_argument("--models", default="mock,local,local_isotonic")
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts" / "local")
    parser.add_argument(
        "--isotonic-artifact-dir", type=Path, default=ROOT / "artifacts" / "local_isotonic"
    )
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--benchmark-dir", type=Path, default=BENCHMARK_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--target-far", type=float, default=0.05)
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--plots", type=Path, default=PLOTS_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
