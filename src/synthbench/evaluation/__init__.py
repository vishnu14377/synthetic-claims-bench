"""Evaluate a synthetic table on fidelity, utility and privacy, and combine into one score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from synthbench.data import Schema
from synthbench.evaluation.fidelity import detection_auc, marginal_scores, pairwise_score
from synthbench.evaluation.privacy import PrivacyReport, dcr_report
from synthbench.evaluation.utility import POSITIVE, TargetCollapsedError, TaskScores, train_and_score


@dataclass
class Evaluation:
    marginal: float
    pairwise: float
    detection_auc: float
    tstr: TaskScores
    trtr: TaskScores
    privacy: PrivacyReport
    per_column: dict[str, float] = field(default_factory=dict)
    target_collapsed: bool = False  # synthetic data contained no positive rows

    @property
    def utility_ratio(self) -> float:
        return self.tstr.roc_auc / self.trtr.roc_auc

    @property
    def score(self) -> float:
        """Composite in [0, 1]: equal weight on marginals, pairs, detectability and utility.

        Privacy is reported separately as a pass/fail gate rather than blended in,
        because a high-fidelity generator that copies rows should not be rescued by
        its average.
        """
        detect = max(0.0, 1.0 - 2.0 * abs(self.detection_auc - 0.5))
        return float(np.mean([self.marginal, self.pairwise, detect, min(self.utility_ratio, 1.0)]))

    def as_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "marginal": self.marginal,
            "pairwise": self.pairwise,
            "detection_auc": self.detection_auc,
            "utility_ratio": self.utility_ratio,
            "tstr": self.tstr.as_dict(),
            "trtr": self.trtr.as_dict(),
            "privacy": self.privacy.as_dict(),
            "per_column": self.per_column,
            "target_collapsed": self.target_collapsed,
        }


def evaluate(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synth: pd.DataFrame,
    schema: Schema,
    trtr: TaskScores | None = None,
    seed: int = 7,
) -> Evaluation:
    per_col = marginal_scores(holdout, synth, schema)
    try:
        tstr, collapsed = train_and_score(synth, holdout, schema, seed=seed), False
    except TargetCollapsedError:
        tstr, collapsed = TaskScores.chance(float((holdout[schema.target] == POSITIVE).mean())), True
    return Evaluation(
        marginal=float(np.mean(list(per_col.values()))),
        pairwise=pairwise_score(holdout, synth, schema),
        detection_auc=detection_auc(holdout, synth, schema, seed=seed),
        tstr=tstr,
        trtr=trtr or train_and_score(train, holdout, schema, seed=seed),
        privacy=dcr_report(train, holdout, synth, schema, seed=seed),
        per_column=per_col,
        target_collapsed=collapsed,
    )


__all__ = ["Evaluation", "evaluate"]
