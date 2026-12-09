"""Run every generator through the same fit -> sample -> evaluate loop and write a report."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from synthbench.data import Schema, Split
from synthbench.evaluation import evaluate
from synthbench.evaluation.privacy import PrivacyReport
from synthbench.evaluation.utility import POSITIVE, augment_minority, train_and_score
from synthbench.generators import make_generator

logger = logging.getLogger(__name__)

COPY_BASELINE = "copy_of_train"  # sanity check: "synthetic" data that is just training rows


def privacy_gate(report: PrivacyReport) -> bool:
    """Pass if synthetic rows are no closer to training data than unseen real rows are."""
    return report.dcr_ratio >= 0.9 and report.exact_match_synthetic <= 1.5 * report.exact_match_holdout + 0.01


@dataclass
class RunConfig:
    models: list[str]
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    augment_multiplier: float = 1.0  # synthetic positives added, as a multiple of real positives
    seed: int = 7


def run(split: Split, schema: Schema, config: RunConfig, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train, holdout = split.train, split.holdout
    trtr = train_and_score(train, holdout, schema, seed=config.seed)
    n_pos = int((train[schema.target] == POSITIVE).sum())
    results: dict[str, Any] = {
        "dataset": {"train_rows": len(train), "holdout_rows": len(holdout), "positive_rate": n_pos / len(train)},
        "trtr": trtr.as_dict(),
        "models": {},
    }

    copy = train.sample(len(train), replace=False, random_state=config.seed)
    results["models"][COPY_BASELINE] = _summarize(evaluate(train, holdout, copy, schema, trtr, config.seed), 0.0, 0.0, None)

    for name in config.models:
        logger.info("=== %s ===", name)
        gen = make_generator(name, schema, config.seed, **config.params.get(name, {}))
        t0 = time.perf_counter()
        gen.fit(train)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        synth = gen.sample(len(train))
        sample_s = time.perf_counter() - t0
        synth.head(2_000).to_csv(out_dir / f"sample_{name}.csv", index=False)

        evaluation = evaluate(train, holdout, synth, schema, trtr, config.seed)
        extra = gen.sample_conditional(POSITIVE, int(n_pos * config.augment_multiplier))
        augmented = train_and_score(augment_minority(train, extra), holdout, schema, config.seed)
        results["models"][name] = _summarize(evaluation, fit_s, sample_s, augmented.as_dict())
        logger.info("%s score=%.3f", name, evaluation.score)

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (out_dir / "report.md").write_text(render_markdown(results))
    return results


def _summarize(evaluation: Any, fit_s: float, sample_s: float, augmented: dict[str, float] | None) -> dict[str, Any]:
    summary = evaluation.as_dict()
    summary.update(
        fit_seconds=fit_s,
        sample_seconds=sample_s,
        privacy_pass=privacy_gate(evaluation.privacy),
        augmented=augmented,
    )
    return summary


def render_markdown(results: dict[str, Any]) -> str:
    d, trtr = results["dataset"], results["trtr"]
    lines = [
        f"Train rows: {d['train_rows']:,} · holdout rows: {d['holdout_rows']:,} · "
        f"30-day readmission rate: {d['positive_rate']:.1%}",
        "",
        "| Model | Score | Marginals | Pairwise | Detection AUC ↓ | TSTR AUC | Utility ratio | DCR ratio | Privacy | Fit (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in results["models"].items():
        label = "copy of train (sanity check)" if name == COPY_BASELINE else name
        lines.append(
            f"| {label} | {m['score']:.3f} | {m['marginal']:.3f} | {m['pairwise']:.3f} | "
            f"{m['detection_auc']:.3f} | {m['tstr']['roc_auc']:.3f} | {m['utility_ratio']:.2f} | "
            f"{m['privacy']['dcr_ratio']:.2f} | {'pass' if m['privacy_pass'] else '**FAIL**'} | {m['fit_seconds']:.0f} |"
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
        if m["augmented"]:
            a = m["augmented"]
            lines.append(f"| + {name} | {a['roc_auc']:.3f} | {a['pr_auc']:.3f} | {a['recall_at_top10']:.3f} |")
    return "\n".join(lines) + "\n"


def load_results(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text())
    return pd.DataFrame({k: {"score": v["score"], "tstr_auc": v["tstr"]["roc_auc"]} for k, v in data["models"].items()}).T
