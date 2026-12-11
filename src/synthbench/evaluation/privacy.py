"""Privacy: is the generator copying training records?

Distance to Closest Record (DCR): for each synthetic row, the distance to its
nearest *training* row. We compare against the same distance for real holdout
rows, which the generator never saw. If synthetic rows sit much closer to the
training set than fresh real rows do, the model is memorizing.

Note: this table is coarse (age bands, code groups, small counts), so even
independent real patients share exact duplicates. That is why every number is
reported next to its holdout baseline instead of against zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from synthbench.config import PrivacyGateConfig
from synthbench.data.schema import Schema
from synthbench.encoding import TabularEncoder

EXACT_TOL = 1e-6


@dataclass(frozen=True)
class PrivacyReport:
    dcr_median_synthetic: float
    dcr_median_holdout: float
    dcr_ratio: float  # synthetic / holdout; >= ~1 is healthy, << 1 suggests memorization
    exact_match_synthetic: float
    exact_match_holdout: float
    too_close_rate: float  # share of synthetic rows closer than the holdout 5th percentile (~0.05 expected)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _nearest(index: NearestNeighbors, encoder: TabularEncoder, frame: pd.DataFrame) -> np.ndarray:
    dist, _ = index.kneighbors(encoder.transform(frame), n_neighbors=1)
    nearest: np.ndarray = np.asarray(dist[:, 0], dtype=float)
    return nearest


def dcr_report(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synth: pd.DataFrame,
    schema: Schema,
    *,
    seed: int = 7,
    max_rows: int = 5_000,
) -> PrivacyReport:
    encoder = TabularEncoder(schema).fit(train)
    index = NearestNeighbors(n_neighbors=1).fit(encoder.transform(train))
    n = min(len(holdout), len(synth), max_rows)
    d_hold = _nearest(index, encoder, holdout.sample(n, random_state=seed))
    d_syn = _nearest(index, encoder, synth.sample(n, random_state=seed))
    threshold = float(np.quantile(d_hold, 0.05))
    med_hold, med_syn = float(np.median(d_hold)), float(np.median(d_syn))
    return PrivacyReport(
        dcr_median_synthetic=med_syn,
        dcr_median_holdout=med_hold,
        dcr_ratio=med_syn / med_hold if med_hold > 0 else float("inf"),
        exact_match_synthetic=float((d_syn < EXACT_TOL).mean()),
        exact_match_holdout=float((d_hold < EXACT_TOL).mean()),
        too_close_rate=float((d_syn < threshold).mean())
        if threshold > EXACT_TOL
        else float((d_syn < EXACT_TOL).mean()),
    )


def passes_gate(report: PrivacyReport, gate: PrivacyGateConfig) -> bool:
    """Synthetic rows must be no closer to training records than unseen real rows are.

    Three checks, all required:
      * the median distance (DCR ratio) is not much smaller than for unseen real rows;
      * exact copies are no more common than among unseen real rows;
      * the tail: few synthetic rows sit closer to a training record than 95% of unseen real rows do.
        The median alone can hide a minority of near-copies. Fresh real data lands at about 5% here.

    When the holdout's own 5th percentile is an exact match, `too_close_rate` falls back to the exact-match
    rate (see `dcr_report`), so its limit never drops below the exact-match allowance.
    """
    allowed_exact = gate.max_exact_match_multiplier * report.exact_match_holdout + gate.exact_match_slack
    return (
        report.dcr_ratio >= gate.min_dcr_ratio
        and report.exact_match_synthetic <= allowed_exact
        and report.too_close_rate <= max(gate.max_too_close_rate, allowed_exact)
    )
