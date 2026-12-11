from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthbench.config import EvaluationConfig, PrivacyGateConfig
from synthbench.data import Schema
from synthbench.encoding import TabularEncoder
from synthbench.evaluation import composite_score, evaluate, utility_retained
from synthbench.evaluation.fidelity import detection_auc, marginal_scores, pairwise_score
from synthbench.evaluation.privacy import PrivacyReport, dcr_report, passes_gate
from synthbench.evaluation.utility import TargetCollapsedError, TaskScores, recall_at_top, train_and_score
from tests.conftest import make_table

GATE = PrivacyGateConfig()


def test_identical_tables_score_perfect_fidelity(table: pd.DataFrame, schema: Schema) -> None:
    assert all(abs(v - 1.0) < 1e-9 for v in marginal_scores(table, table, schema).values())
    assert abs(pairwise_score(table, table, schema) - 1.0) < 1e-9


def test_detection_cannot_separate_same_distribution(schema: Schema) -> None:
    assert 0.35 < detection_auc(make_table(800, seed=1), make_table(800, seed=2), schema) < 0.65


def test_detection_flags_obviously_fake_data(table: pd.DataFrame, schema: Schema) -> None:
    fake = table.assign(num_medications=999)
    assert detection_auc(table, fake, schema) > 0.95


def test_marginal_score_drops_when_a_category_disappears(table: pd.DataFrame, schema: Schema) -> None:
    assert marginal_scores(table, table.assign(gender="Female"), schema)["gender"] < 0.7


def test_pairwise_detects_a_broken_correlation(schema: Schema) -> None:
    real = make_table(800, seed=8)
    real["num_medications"] = real["time_in_hospital"] * 4
    shuffled = real.assign(num_medications=real["num_medications"].sample(frac=1, random_state=0).to_numpy())
    assert pairwise_score(real, shuffled, schema) < pairwise_score(real, real, schema)


def test_privacy_gate_fails_copied_rows_and_passes_fresh_rows(schema: Schema) -> None:
    train, holdout = make_table(600, seed=3), make_table(300, seed=4)
    copied = dcr_report(train, holdout, train.sample(300, random_state=0), schema)
    fresh = dcr_report(train, holdout, make_table(300, seed=5), schema)
    assert copied.exact_match_synthetic == 1.0
    assert not passes_gate(copied, GATE)
    assert passes_gate(fresh, GATE)


def _report(too_close: float, exact_holdout: float = 0.0) -> PrivacyReport:
    """A report whose median DCR and exact-match rate pass, so only the tail check decides."""
    return PrivacyReport(
        dcr_median_synthetic=2.7,
        dcr_median_holdout=2.4,
        dcr_ratio=1.125,
        exact_match_synthetic=exact_holdout,
        exact_match_holdout=exact_holdout,
        too_close_rate=too_close,
    )


def test_privacy_gate_fails_a_minority_of_near_copies_the_median_hides() -> None:
    assert passes_gate(_report(too_close=0.05), GATE)  # what fresh real data looks like
    assert not passes_gate(_report(too_close=0.21), GATE)  # TVAE's published rate, despite a healthy median


def test_too_close_limit_never_undercuts_the_exact_match_allowance() -> None:
    # Coarse tables: when the holdout's 5th-percentile distance is 0, too_close_rate is the exact-match rate,
    # already bounded by the exact-match check (1.5 x 0.10 + 0.01 = 0.16 here).
    assert passes_gate(_report(too_close=0.12, exact_holdout=0.10), GATE)
    assert not passes_gate(_report(too_close=0.17, exact_holdout=0.10), GATE)


def test_utility_learns_planted_signal(schema: Schema) -> None:
    assert train_and_score(make_table(1500, seed=6), make_table(800, seed=7), schema).roc_auc > 0.6


def test_utility_rejects_single_class_training(table: pd.DataFrame, schema: Schema) -> None:
    with pytest.raises(TargetCollapsedError, match="single class"):
        train_and_score(table.assign(**{schema.target: "0"}), table, schema)


def test_recall_at_top() -> None:
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    scores = np.arange(10, dtype=float)[::-1]
    assert recall_at_top(y, scores, fraction=0.1) == 0.5
    assert recall_at_top(y, scores, fraction=1.0) == 1.0
    assert recall_at_top(np.zeros(4), np.ones(4)) == 0.0


def test_utility_retained_measures_lift_over_chance() -> None:
    assert utility_retained(0.5, 0.64) == 0.0
    assert utility_retained(0.64, 0.64) == 1.0
    assert abs(utility_retained(0.57, 0.64) - 0.5) < 1e-9
    assert utility_retained(0.7, 0.5) == 0.0


def test_composite_rewards_undetectable_data() -> None:
    assert composite_score(1, 1, 0.5, 1) == 1.0
    assert composite_score(1, 1, 1.0, 1) == 0.75


def test_evaluate_reports_target_collapse_instead_of_crashing(schema: Schema) -> None:
    train, holdout = make_table(600, seed=9), make_table(300, seed=10)
    collapsed = make_table(600, seed=11).assign(**{schema.target: "0"})
    result = evaluate(train, holdout, collapsed, schema, EvaluationConfig(max_eval_rows=200, privacy_rows=200))
    assert result.target_collapsed and result.tstr == TaskScores.chance(result.tstr.pr_auc)
    summary = result.as_dict()
    assert summary["target_collapsed"] is True and 0 <= summary["score"] <= 1


def test_encoder_round_trip_and_unfitted_guard(table: pd.DataFrame, schema: Schema) -> None:
    encoder = TabularEncoder(schema)
    with pytest.raises(RuntimeError, match="fitted"):
        encoder.transform(table)
    decoded = encoder.fit(table).inverse_transform(encoder.transform(table))
    for col in schema.categorical:
        assert (decoded[col] == table[col]).all()
    assert np.allclose(decoded["time_in_hospital"], table["time_in_hospital"], atol=0.5)
