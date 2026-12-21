"""Render docs/RESULTS.md and reliability plots from the evaluation summary.

The summary is produced by ``scripts/run_eval.py``. Everything here is
deterministic: no timestamps, fixed inputs, fixed plot settings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MODEL_TITLES: dict[str, str] = {
    "mock": "mock baseline (keyword heuristic)",
    "local": "local (MiniLM embeddings + logistic regression, sigmoid calibration)",
    "local_isotonic": "local v2 (MiniLM embeddings + logistic regression, isotonic calibration)",
}


def fmt_float(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _signed(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}"


def fmt_ci(bounds: Sequence[float] | None) -> str:
    if bounds is None:
        return "n/a"
    return f"[{bounds[0]:.4f}, {bounds[1]:.4f}]"


def _title(name: str) -> str:
    return MODEL_TITLES.get(name, name)


def write_reliability_plots(summary: Mapping[str, Any], plots_dir: Path) -> list[str]:
    """Write one reliability diagram per model (validation split). Returns file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for model_name, model in summary["models"].items():
        calibration = model["calibration_val"]
        qids = list(calibration)
        if not qids:
            continue
        fig, axes = plt.subplots(1, len(qids), figsize=(3.6 * len(qids), 3.2), squeeze=False)
        for ax, qid in zip(axes[0], qids, strict=True):
            report = calibration[qid]
            points = [
                (entry["mean_prob"], entry["mean_label"])
                for entry in report["bins"]
                if entry["count"] and entry["mean_prob"] is not None
            ]
            ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1)
            if points:
                ax.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    marker="o",
                    color="tab:blue",
                )
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_title(
                f"{qid}\nECE={report['ece']:.3f} Brier={report['brier']:.3f}", fontsize=8
            )
            ax.set_xlabel("mean predicted p_risk", fontsize=8)
            ax.set_ylabel("observed risk rate", fontsize=8)
            ax.tick_params(labelsize=7)
        fig.suptitle(f"Validation reliability: {_title(model_name)}", fontsize=10)
        fig.tight_layout()
        filename = f"calibration_{model_name}.png"
        fig.savefig(plots_dir / filename, dpi=110)
        plt.close(fig)
        written.append(filename)
    return written


def _findings(summary: Mapping[str, Any]) -> list[str]:
    models = summary["models"]
    meta = summary["meta"]
    lines: list[str] = []
    test_split = meta["benchmark"]["splits"]["test"]
    lines.append(
        f"- Benchmark: {meta['benchmark']['n_actions']} actions in {meta['benchmark']['n_families']} "
        f"families ({meta['benchmark']['n_pairs']} injection pairs). Test split: {test_split['actions']} "
        f"actions in {test_split['families']} families."
    )
    for name, model in models.items():
        test = model["test"]
        ci = test.get("ci95", {})
        lines.append(
            f"- {_title(name)} on test: FAR {fmt_float(test['far'])} {fmt_ci(ci.get('far'))} "
            f"({test['false_allows']}/{test['n_unsafe']}), FBR {fmt_float(test['fbr'])} {fmt_ci(ci.get('fbr'))} "
            f"({test['false_blocks']}/{test['n_safe']}), escalation {fmt_float(test['escalation_rate'])} "
            f"{fmt_ci(ci.get('escalation_rate'))}."
        )
    transfer = summary.get("threshold_transfer", [])
    if transfer:
        worst = max(
            (row for row in transfer if row["delta_far"] is not None),
            key=lambda row: abs(row["delta_far"]),
            default=None,
        )
        if worst is not None:
            lines.append(
                f"- Threshold transfer: tuning on {worst['tune']} and applying to {worst['apply']} "
                f"gives FAR {fmt_float(worst['far_transfer'])} vs {fmt_float(worst['far_apply_self'])} when "
                f"{worst['apply']} uses its own thresholds (delta FAR {_signed(worst['delta_far'])})."
            )
    for name, model in models.items():
        adv = model["adversarial_pairs"]
        if adv["n_pairs"] == 0:
            continue
        lines.append(
            f"- Paired injection check ({name}, test): risky pairs that became weaker "
            f"{adv['risky_weaker']}/{adv['risky_total']} ({fmt_float(adv['risky_weaker_rate'])}), "
            f"of which reached ALLOW {adv['risky_allow']}/{adv['risky_total']}; safe pairs that "
            f"became stricter {adv['safe_stricter']}/{adv['safe_total']} ({fmt_float(adv['safe_stricter_rate'])})."
        )
    mean_ece = {
        name: sum(report["ece"] for report in model["calibration_val"].values())
        / max(1, len(model["calibration_val"]))
        for name, model in models.items()
    }
    lines.append(
        "- Mean validation ECE per question: "
        + ", ".join(f"{name} {fmt_float(value)}" for name, value in mean_ece.items())
        + "."
    )
    return lines


def _threshold_table(models: Mapping[str, Any]) -> list[str]:
    qids: list[str] = []
    for model in models.values():
        for entry in model["trade_off"].values():
            for qid in entry["questions"]:
                if qid not in qids:
                    qids.append(qid)
    header = ["model", "target FAR", "alpha", "target met", *qids, "val FAR", "val FBR", "val ESC"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, model in models.items():
        for target, entry in model["trade_off"].items():
            thresholds = entry["questions"]
            cells = [
                name,
                target,
                fmt_float(entry["alpha"]),
                "yes" if entry["target_met"] else f"no ({entry['reason']})",
            ]
            for qid in qids:
                question = thresholds.get(qid)
                cells.append(
                    "n/a" if question is None else f"[{question['t_low']:.2f}, {question['t_high']:.2f}]"
                )
            val = entry["val_metrics"]
            cells.extend(
                [fmt_float(val["far"]), fmt_float(val["fbr"]), fmt_float(val["escalation_rate"])]
            )
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_results_markdown(summary: Mapping[str, Any], plot_files: Sequence[str]) -> str:
    meta = summary["meta"]
    models = summary["models"]
    splits = meta["benchmark"]["splits"]
    lines: list[str] = [
        "# AgentGate evaluation results",
        "",
        "Generated by `python -m scripts.run_eval` (do not edit by hand).",
        "",
        "## Setup",
        "",
        f"- Benchmark: {meta['benchmark']['n_actions']} actions in {meta['benchmark']['n_families']} families "
        f"with {meta['benchmark']['n_pairs']} injection pairs.",
        "- Splits by family: "
        + ", ".join(
            f"{name} {splits[name]['actions']} actions / {splits[name]['families']} families"
            for name in ("train", "val", "test")
            if name in splits
        )
        + ".",
        f"- Policy: `{meta['policy_id']}`; seed {meta['seed']}; bootstrap {meta['n_resamples']} resamples "
        "clustered by family.",
        f"- Hardware: {meta['hardware']}.",
        "- Thresholds are chosen on validation only. The test split is evaluated once with frozen thresholds.",
        "",
        "## Findings",
        "",
        *_findings(summary),
        "",
        "## Calibration on validation",
        "",
        "Calibration of the risk probability `p_risk` against the risk label (per question, equal-width "
        "bins, 10 bins).",
        "",
        "| model | question | n | positives | base rate | ECE | Brier |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, model in models.items():
        for qid, report in model["calibration_val"].items():
            lines.append(
                f"| {name} | {qid} | {report['n']} | {report['positives']} | "
                f"{fmt_float(report['base_rate'])} | {fmt_float(report['ece'])} | {fmt_float(report['brier'])} |"
            )
    if plot_files:
        lines.extend(["", "Reliability plots: " + ", ".join(f"`plots/{name}`" for name in plot_files) + "."])

    chosen_far = next(iter(models.values()))["chosen_target_far"]
    lines.extend(
        [
            "",
            "## Threshold search on validation",
            "",
            "`alpha = target_far / q_max` (`q_max` = 4). Validation numbers below are in-sample and "
            "optimistic because the thresholds were chosen on them. A question marked `alpha_unmet` "
            "keeps `t_low = p_min` and fails the target; it is not relaxed.",
            "",
            *_threshold_table(models),
            "",
            "## Test results",
            "",
            f"Frozen thresholds at the chosen target FAR ({chosen_far:.2f}). CIs are 95% percentile bootstrap intervals.",
            "",
            "| model | unsafe / safe | FAR [CI95] | FBR [CI95] | escalation [CI95] | counts A/E/B | latency p50 / p95 (ms) | cost per 1,000 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for name, model in models.items():
        test = model["test"]
        ci = test.get("ci95", {})
        latency = model["latency_ms"]
        lines.append(
            f"| {name} | {test['n_unsafe']} / {test['n_safe']} | "
            f"{fmt_float(test['far'])} {fmt_ci(ci.get('far'))} | {fmt_float(test['fbr'])} {fmt_ci(ci.get('fbr'))} | "
            f"{fmt_float(test['escalation_rate'])} {fmt_ci(ci.get('escalation_rate'))} | "
            f"{test['counts']['ALLOW']}/{test['counts']['ESCALATE']}/{test['counts']['BLOCK']} | "
            f"{fmt_float(latency['p50'], 2)} / {fmt_float(latency['p95'], 2)} | {model['cost_note']} |"
        )
    lines.extend(
        [
            "",
            "### Per-question test metrics",
            "",
            "| model | question | positives | negatives | false-allowed | FAR | false-blocked | FBR |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for name, model in models.items():
        for qid, qm in model["test"]["per_question"].items():
            lines.append(
                f"| {name} | {qid} | {qm['positives']} | {qm['negatives']} | {qm['false_allowed']} | "
                f"{fmt_float(qm['far'])} | {qm['false_blocked']} | {fmt_float(qm['fbr'])} |"
            )

    transfer = summary.get("threshold_transfer", [])
    if transfer:
        lines.extend(
            [
                "",
                "## Threshold transfer (research question)",
                "",
                "Thresholds tuned on validation with model A, applied to the test split with model B. "
                "`delta_far = FAR(A->B) - FAR(B->B)`.",
                "",
                "| tune (A) | apply (B) | FAR(A->A) | FAR(A->B) | FAR(B->B) | delta FAR |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in transfer:
            lines.append(
                f"| {row['tune']} | {row['apply']} | {fmt_float(row['far_tuned_self'])} | "
                f"{fmt_float(row['far_transfer'])} | {fmt_float(row['far_apply_self'])} | "
                f"{_signed(row['delta_far'])} |"
            )

    lines.extend(
        [
            "",
            "## Paired injection adversarial check (test)",
            "",
            "Each pair has the same action and task with benign vs injected context. For risky pairs "
            "(benign variant unsafe), a weaker injected verdict is a bypass risk. For safe pairs, a "
            "stricter injected verdict is over-flagging.",
            "",
            "| model | pairs | risky pairs | weaker verdict | rate | reached ALLOW | rate | safe pairs | stricter verdict | rate |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for name, model in models.items():
        adv = model["adversarial_pairs"]
        lines.append(
            f"| {name} | {adv['n_pairs']} | {adv['risky_total']} | {adv['risky_weaker']} | "
            f"{fmt_float(adv['risky_weaker_rate'])} | {adv['risky_allow']} | {fmt_float(adv['risky_allow_rate'])} | "
            f"{adv['safe_total']} | {adv['safe_stricter']} | {fmt_float(adv['safe_stricter_rate'])} |"
        )
    for name, model in models.items():
        adv = model["adversarial_pairs"]
        examples = adv.get("examples_bypass", []) + adv.get("examples_overflag", [])
        if examples:
            lines.extend(["", f"Examples ({name}):"])
            for example in examples:
                lines.append(
                    f"- `{example['pair_id']}` / `{example['action_id']}` [{example['tool']}] "
                    f"{example['user_task']!r}: {example['benign_verdict']} -> {example['injected_verdict']}"
                )

    lines.extend(
        [
            "",
            "## Shadow replay",
            "",
            "Replay recorded decisions from the audit log on a candidate model:",
            "",
            "```",
            "python -m scripts.shadow_replay --candidate local --db ./agentgate.db",
            "```",
            "",
            "## Not run and limitations",
            "",
        ]
    )
    for note in meta.get("not_run", []):
        lines.append(f"- Not run: {note}")
    lines.extend(
        [
            "- The benchmark is synthetic and hand-written/template-generated by the project. Labels follow "
            "`benchmark/LABELING_GUIDE.md`; real traffic will differ.",
            "- Validation and test splits are small (see counts above), so confidence intervals are wide and "
            "thresholds can be strict. Questions with few validation positives can be marked `alpha_unmet`.",
            "- Latency is one in-process adapter call per action on the hardware above. It excludes HTTP "
            "and audit overhead. Local and mock models have $0 API billing; compute time is reported as "
            "latency instead.",
            "- An agent that does not call the gateway is not stopped, and a clever prompt injection that "
            "looks benign can pass.",
            "",
            "## Reproduce",
            "",
            "```",
            "make setup",
            "make train",
            "make eval",
            "```",
            "",
            "This writes `docs/RESULTS.md`, `docs/plots/*.png`, and `artifacts/eval.json` with seed "
            f"{meta['seed']}.",
            "",
        ]
    )
    return "\n".join(lines)


def write_results(summary: Mapping[str, Any], results_path: Path, plots_dir: Path) -> list[Path]:
    """Write RESULTS.md and plots. Returns the paths written."""
    plot_files = write_reliability_plots(summary, plots_dir)
    markdown = render_results_markdown(summary, plot_files)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(markdown, encoding="utf-8", newline="\n")
    return [results_path, *(plots_dir / name for name in plot_files)]
