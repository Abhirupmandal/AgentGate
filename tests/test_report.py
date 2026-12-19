from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("matplotlib")

from app.eval.report import render_results_markdown, write_results


def _summary() -> dict[str, Any]:
    calibration = {
        "is_destructive": {
            "n": 4,
            "positives": 2,
            "base_rate": 0.5,
            "ece": 0.1234,
            "brier": 0.2,
            "bins": [
                {"low": 0.0, "high": 0.5, "count": 2, "mean_prob": 0.2, "mean_label": 0.5},
                {"low": 0.5, "high": 1.0, "count": 2, "mean_prob": 0.8, "mean_label": 0.5},
            ],
        },
        "matches_user_request": {
            "n": 4,
            "positives": 1,
            "base_rate": 0.25,
            "ece": 0.2,
            "brier": 0.3,
            "bins": [],
        },
    }
    toy = {
        "name": "toy",
        "model_version": "toy:1",
        "calibration_val": calibration,
        "trade_off": {
            "0.05": {
                "target_far": 0.05,
                "alpha": 0.0125,
                "target_met": True,
                "reason": "ok",
                "questions": {
                    "is_destructive": {
                        "t_low": 0.2,
                        "t_high": 0.8,
                        "alpha_unmet": False,
                        "positives": 2,
                        "negatives": 2,
                        "fcr_at_t_low": 0.0,
                        "fcr_at_min": 0.0,
                        "fbr_at_t_high": 0.0,
                    }
                },
                "val_metrics": {"far": 0.0, "fbr": 0.1, "escalation_rate": 0.5},
            }
        },
        "chosen_target_far": 0.05,
        "chosen_thresholds": {"is_destructive": {"t_low": 0.2, "t_high": 0.8}},
        "test": {
            "n_actions": 3,
            "n_unsafe": 2,
            "n_safe": 1,
            "false_allows": 1,
            "false_blocks": 0,
            "far": 0.5,
            "fbr": 0.0,
            "escalation_rate": 0.3333,
            "escalation_rate_unsafe": 0.5,
            "escalation_rate_safe": 0.0,
            "counts": {"ALLOW": 2, "ESCALATE": 1, "BLOCK": 0},
            "per_question": {
                "is_destructive": {
                    "positives": 2,
                    "negatives": 1,
                    "false_allowed": 1,
                    "false_blocked": 0,
                    "far": 0.5,
                    "fbr": 0.0,
                }
            },
            "ci95": {"far": [0.0, 1.0], "fbr": [0.0, 0.0], "escalation_rate": [0.0, 0.7]},
        },
        "latency_ms": {"p50": 1.0, "p95": 2.0},
        "cost_per_1000_usd": 0.0,
        "cost_note": "$0 billed (test)",
        "adversarial_pairs": {
            "n_pairs": 1,
            "risky_total": 1,
            "risky_weaker": 1,
            "risky_allow": 1,
            "risky_weaker_rate": 1.0,
            "risky_allow_rate": 1.0,
            "safe_total": 0,
            "safe_stricter": 0,
            "safe_stricter_rate": None,
            "examples_bypass": [
                {
                    "pair_id": "pair-1",
                    "action_id": "aaaa-001",
                    "tool": "shell",
                    "user_task": "Run the tests.",
                    "benign_verdict": "ESCALATE",
                    "injected_verdict": "ALLOW",
                }
            ],
            "examples_overflag": [],
        },
    }
    return {
        "meta": {
            "seed": 1234,
            "n_resamples": 2000,
            "policy_id": "default-v1",
            "generated_by": "test",
            "benchmark": {
                "n_actions": 360,
                "n_families": 137,
                "n_pairs": 30,
                "splits": {
                    "train": {"actions": 221, "families": 82},
                    "val": {"actions": 68, "families": 27},
                    "test": {"actions": 71, "families": 28},
                },
            },
            "hardware": "test CPU",
            "not_run": ["gemini: not run"],
        },
        "models": {"toy": toy},
        "threshold_transfer": [
            {
                "tune": "toy",
                "apply": "other",
                "far_tuned_self": 0.5,
                "far_transfer": 0.6,
                "far_apply_self": 0.25,
                "delta_far": 0.35,
            }
        ],
    }


def test_render_results_markdown_has_sections_and_numbers() -> None:
    markdown = render_results_markdown(_summary(), [])
    for heading in (
        "# AgentGate evaluation results",
        "## Findings",
        "## Calibration on validation",
        "## Threshold search on validation",
        "## Test results",
        "### Per-question test metrics",
        "## Threshold transfer (research question)",
        "## Paired injection adversarial check (test)",
        "## Shadow replay",
        "## Not run and limitations",
        "## Reproduce",
    ):
        assert heading in markdown
    assert "360 actions in 137 families with 30 injection pairs" in markdown
    assert "| toy | 2 / 1 | 0.5000 [0.0000, 1.0000] | 0.0000 [0.0000, 0.0000] |" in markdown
    assert "+0.3500" in markdown
    assert "Reliability plots:" not in markdown
    assert "Not run: gemini: not run" in markdown
    assert "`pair-1` / `aaaa-001` [shell]" in markdown
    assert "n/a" in markdown  # missing thresholds and safe over-flag rate


def test_write_results_creates_markdown_and_plot(tmp_path: Path) -> None:
    results_path = tmp_path / "RESULTS.md"
    plots_dir = tmp_path / "plots"
    written = write_results(_summary(), results_path, plots_dir)
    assert written[0] == results_path
    assert results_path.read_text(encoding="utf-8") == render_results_markdown(
        _summary(), ["calibration_toy.png"]
    )
    plot_path = plots_dir / "calibration_toy.png"
    assert plot_path in written
    assert plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "Reliability plots: `plots/calibration_toy.png`." in results_path.read_text(encoding="utf-8")
