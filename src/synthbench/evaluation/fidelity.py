"""Fidelity: does the synthetic table look like the real one?

Three levels, from cheap to strict:
  1. marginals  - per-column 1-KS (numeric) / 1-TVD (categorical)
  2. pairwise   - how well column-to-column associations are preserved
  3. detection  - can a classifier tell real rows from synthetic ones? (0.5 = no)
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

from synthbench.data.schema import Schema


def marginal_scores(real: pd.DataFrame, synth: pd.DataFrame, schema: Schema) -> dict[str, float]:
    scores: dict[str, float] = {}
    for col in schema.numeric:
        scores[col] = 1.0 - ks_2samp(real[col], synth[col]).statistic
    for col in schema.categorical:
        p = real[col].value_counts(normalize=True)
        q = synth[col].value_counts(normalize=True)
        p, q = p.align(q, fill_value=0.0)
        scores[col] = 1.0 - 0.5 * float(np.abs(p - q).sum())
    return scores


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a, b).to_numpy(dtype=float)
    if min(table.shape) < 2:
        return 0.0
    n = table.sum()
    expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / n
    chi2 = float(((table - expected) ** 2 / np.where(expected == 0, 1, expected)).sum())
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def _correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """eta: share of a numeric column's spread explained by a categorical column."""
    total = float(((values - values.mean()) ** 2).sum())
    if total == 0:
        return 0.0
    grouped = values.groupby(categories, observed=True)
    between = float((grouped.count() * (grouped.mean() - values.mean()) ** 2).sum())
    return float(np.sqrt(between / total))


def association(frame: pd.DataFrame, a: str, b: str, schema: Schema) -> float:
    a_num, b_num = a in schema.numeric, b in schema.numeric
    if a_num and b_num:
        return float(frame[a].corr(frame[b], method="spearman"))
    if not a_num and not b_num:
        return _cramers_v(frame[a], frame[b])
    cat, num = (b, a) if a_num else (a, b)
    return _correlation_ratio(frame[cat], frame[num].astype(float))


def pairwise_score(real: pd.DataFrame, synth: pd.DataFrame, schema: Schema) -> float:
    """1 - mean absolute difference in pairwise association (spearman diff halved to stay in [0,1])."""
    gaps = []
    for a, b in combinations(schema.columns, 2):
        r, s = association(real, a, b, schema), association(synth, a, b, schema)
        r, s = np.nan_to_num(r), np.nan_to_num(s)
        scale = 0.5 if (a in schema.numeric and b in schema.numeric) else 1.0
        gaps.append(abs(r - s) * scale)
    return 1.0 - float(np.mean(gaps))


def to_model_frame(
    frame: pd.DataFrame, schema: Schema, categories: dict[str, list[str]], drop: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Numeric columns as-is, categoricals as pandas Categorical with a fixed vocabulary."""
    cols = [c for c in schema.columns if c not in drop]
    out = frame[cols].copy()
    for col in schema.categorical:
        if col in cols:
            out[col] = pd.Categorical(out[col].astype(str), categories=categories[col])
    return out


def vocabulary(*frames: pd.DataFrame, schema: Schema) -> dict[str, list[str]]:
    return {col: sorted(set().union(*(f[col].astype(str).unique() for f in frames))) for col in schema.categorical}


def detection_auc(
    real: pd.DataFrame, synth: pd.DataFrame, schema: Schema, *, seed: int = 7, max_rows: int = 10_000, folds: int = 3
) -> float:
    """Cross-validated ROC AUC of a real-vs-synthetic classifier. 0.5 is ideal; 1.0 = trivially detectable."""
    n = min(len(real), len(synth), max_rows)
    vocab = vocabulary(real, synth, schema=schema)
    both = pd.concat([real.sample(n, random_state=seed), synth.sample(n, random_state=seed)], ignore_index=True)
    x = to_model_frame(both, schema, vocab)
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(categorical_features="from_dtype", max_iter=200, random_state=seed)
    return float(cross_val_score(clf, x, y, cv=folds, scoring="roc_auc").mean())
