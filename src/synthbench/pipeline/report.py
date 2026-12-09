"""Render benchmark results as a Markdown report."""

from __future__ import annotations

from typing import Any

COPY_BASELINE = "copy_of_train"
_COLUMNS = (
    "Model",
    "Score",
    "Marginals",
    "Pairwise",
    "Detection AUC ↓",
    "TSTR AUC",
    "Utility kept",
    "DCR ratio",
    "Privacy",
    "Fit (s)",
)
_HEADER = "| " + " | ".join(_COLUMNS) + " |"


def render_markdown(results: dict[str, Any]) -> str:
    d, trtr = results["dataset"], results["trtr"]
    lines = [
        f"Train rows: {d['train_rows']:,} · holdout rows: {d['holdout_rows']:,} · "
        f"30-day readmission rate: {d['positive_rate']:.1%}",
        "",
        _HEADER,
        "|" + "---|" * len(_COLUMNS),
    ]
    for name, m in results["models"].items():
        if m.get("status") == "failed":
            lines.append(f"| {name} | failed: {m['error']} | | | | | | | | |")
            continue
        label = "copy of train (sanity check)" if name == COPY_BASELINE else name
        lines.append(
            f"| {label} | {m['score']:.3f} | {m['marginal']:.3f} | {m['pairwise']:.3f} | "
            f"{m['detection_auc']:.3f} | {_tstr_cell(m)} | {m['utility_ratio']:.2f} | "
            f"{m['privacy']['dcr_ratio']:.2f} | {_privacy_cell(m)} | {m['fit_seconds']:.0f} |"
        )
    lines += [
        "",
        f"Real-data ceiling (TRTR): ROC AUC {trtr['roc_auc']:.3f}, PR AUC {trtr['pr_auc']:.3f}, "
        f"recall@top10% {trtr['recall_at_top10']:.3f}",
        "",
        "Minority augmentation (real train + conditionally generated readmissions):",
        "",
        "| Model | ROC AUC | PR AUC | Recall @ top 10% |",
        "|---|---|---|---|",
        f"| real only | {trtr['roc_auc']:.3f} | {trtr['pr_auc']:.3f} | {trtr['recall_at_top10']:.3f} |",
    ]
    for name, m in results["models"].items():
        if name == COPY_BASELINE or m.get("status") == "failed":
            continue
        a = m.get("augmented")
        if a is None:
            lines.append(f"| + {name} | n/a (no positive rows generated) | | |")
        else:
            lines.append(f"| + {name} | {a['roc_auc']:.3f} | {a['pr_auc']:.3f} | {a['recall_at_top10']:.3f} |")
    return "\n".join(lines) + "\n"


def _tstr_cell(m: dict[str, Any]) -> str:
    return "0.500 (target collapsed)" if m.get("target_collapsed") else f"{m['tstr']['roc_auc']:.3f}"


def _privacy_cell(m: dict[str, Any]) -> str:
    return "pass" if m["privacy_pass"] else "**FAIL**"
