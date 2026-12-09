"""Utility: is the synthetic data useful for the downstream task?

Task: predict 30-day readmission (about 9% positive) on a real holdout set.
  * TRTR - train on real, test on real (the ceiling)
  * TSTR - train on synthetic, test on real
  * augmentation - real train + conditionally-generated positive rows
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from synthbench.data.schema import POSITIVE_LABEL, Schema
from synthbench.evaluation.fidelity import to_model_frame, vocabulary
from synthbench.exceptions import TargetCollapsedError

POSITIVE = POSITIVE_LABEL
OUTREACH_FRACTION = 0.10  # care-management teams can typically call the top ~10% of risk scores


@dataclass(frozen=True)
class TaskScores:
    roc_auc: float
    pr_auc: float
    recall_at_top10: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def chance(cls, prevalence: float) -> TaskScores:
        """What a model with no signal scores: used when synthetic data lost the positive class."""
        return cls(roc_auc=0.5, pr_auc=prevalence, recall_at_top10=OUTREACH_FRACTION)


def recall_at_top(y_true: np.ndarray, scores: np.ndarray, fraction: float = OUTREACH_FRACTION) -> float:
    """Share of all positives captured if we act on the top `fraction` of scores."""
    k = max(1, int(len(scores) * fraction))
    top = np.argsort(-scores)[:k]
    positives = y_true.sum()
    return float(y_true[top].sum() / positives) if positives else 0.0


def train_and_score(train: pd.DataFrame, test: pd.DataFrame, schema: Schema, seed: int = 7) -> TaskScores:
    vocab = vocabulary(train, test, schema=schema)
    y_train = (train[schema.target].astype(str) == POSITIVE).astype(int).to_numpy()
    y_test = (test[schema.target].astype(str) == POSITIVE).astype(int).to_numpy()
    if y_train.min() == y_train.max():
        raise TargetCollapsedError("training data has a single class; generator collapsed the target")
    clf = HistGradientBoostingClassifier(
        categorical_features="from_dtype", max_iter=300, learning_rate=0.05, random_state=seed
    ).fit(to_model_frame(train, schema, vocab, drop=(schema.target,)), y_train)
    proba = clf.predict_proba(to_model_frame(test, schema, vocab, drop=(schema.target,)))[:, 1]
    return TaskScores(
        roc_auc=float(roc_auc_score(y_test, proba)),
        pr_auc=float(average_precision_score(y_test, proba)),
        recall_at_top10=recall_at_top(y_test, proba),
    )


def augment_minority(real_train: pd.DataFrame, synthetic_positives: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([real_train, synthetic_positives], ignore_index=True)


__all__ = ["POSITIVE", "TargetCollapsedError", "TaskScores", "augment_minority", "recall_at_top", "train_and_score"]
