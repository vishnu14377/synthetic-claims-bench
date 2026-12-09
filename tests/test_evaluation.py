import numpy as np
import pandas as pd

from synthbench.benchmark import privacy_gate
from synthbench.evaluation.fidelity import detection_auc, marginal_scores, pairwise_score
from synthbench.evaluation.privacy import dcr_report
from synthbench.evaluation.utility import recall_at_top, train_and_score
from tests.conftest import make_table


def test_identical_tables_score_perfect_fidelity(table, schema) -> None:
    assert all(abs(v - 1.0) < 1e-9 for v in marginal_scores(table, table, schema).values())
    assert abs(pairwise_score(table, table, schema) - 1.0) < 1e-9


def test_detection_cannot_separate_same_distribution(schema) -> None:
    a, b = make_table(800, seed=1), make_table(800, seed=2)
    assert 0.35 < detection_auc(a, b, schema) < 0.65


def test_detection_flags_obviously_fake_data(table, schema) -> None:
    fake = table.copy()
    fake["num_medications"] = 999  # constant, out-of-range column
    assert detection_auc(table, fake, schema) > 0.95


def test_marginal_score_drops_when_category_is_missing(table, schema) -> None:
    broken = table.copy()
    broken["gender"] = "Female"
    assert marginal_scores(table, broken, schema)["gender"] < 0.7


def test_privacy_gate_fails_on_copied_rows(schema) -> None:
    train, holdout = make_table(600, seed=3), make_table(300, seed=4)
    copied = dcr_report(train, holdout, train.sample(300, random_state=0), schema)
    fresh = dcr_report(train, holdout, make_table(300, seed=5), schema)
    assert copied.exact_match_synthetic == 1.0
    assert not privacy_gate(copied)
    assert privacy_gate(fresh)


def test_utility_learns_planted_signal(schema) -> None:
    scores = train_and_score(make_table(1500, seed=6), make_table(800, seed=7), schema)
    assert scores.roc_auc > 0.6


def test_recall_at_top() -> None:
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10, dtype=float)[::-1]  # row 0 scores highest
    assert recall_at_top(y, s, fraction=0.1) == 0.5
    assert recall_at_top(y, s, fraction=1.0) == 1.0


def test_utility_rejects_single_class_training(table, schema) -> None:
    collapsed = table.assign(**{schema.target: "0"})
    try:
        train_and_score(collapsed, table, schema)
    except ValueError as err:
        assert "single class" in str(err)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_pairwise_detects_broken_correlation(schema) -> None:
    real = make_table(800, seed=8)
    real["num_medications"] = real["time_in_hospital"] * 4  # strong planted correlation
    shuffled = real.copy()
    shuffled["num_medications"] = shuffled["num_medications"].sample(frac=1, random_state=0).to_numpy()
    assert pairwise_score(real, shuffled, schema) < pairwise_score(real, real, schema)
    assert isinstance(real, pd.DataFrame)


def test_evaluate_reports_target_collapse_instead_of_crashing(schema) -> None:
    from synthbench.evaluation import evaluate

    train, holdout = make_table(600, seed=9), make_table(300, seed=10)
    collapsed = make_table(600, seed=11).assign(**{schema.target: "0"})
    result = evaluate(train, holdout, collapsed, schema)
    assert result.target_collapsed
    assert result.tstr.roc_auc == 0.5
    assert result.as_dict()["target_collapsed"] is True


def test_utility_retained_measures_lift_over_chance() -> None:
    from synthbench.evaluation import utility_retained

    assert utility_retained(0.5, 0.64) == 0.0  # chance-level synthetic data keeps nothing
    assert utility_retained(0.64, 0.64) == 1.0
    assert abs(utility_retained(0.57, 0.64) - 0.5) < 1e-9
    assert utility_retained(0.7, 0.5) == 0.0  # degenerate ceiling
