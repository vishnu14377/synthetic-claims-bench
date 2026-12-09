import json
import sys
from pathlib import Path

import pytest
import torch

from synthbench.generators import REGISTRY, make_generator
from synthbench.generators.diffusion import cosine_alpha_bar

REPO = Path(__file__).resolve().parents[1]


def _check_valid(sample, table, schema, n: int) -> None:
    assert list(sample.columns) == schema.columns
    assert len(sample) == n
    for col in schema.categorical:
        assert set(sample[col]) <= set(table[col]), col
    for col in schema.numeric:
        assert sample[col].min() >= 0


def test_cosine_schedule_is_monotone() -> None:
    ab = cosine_alpha_bar(100)
    assert ab[0] > 0.99 and ab[-1] < 0.01
    assert torch.all(ab[1:] <= ab[:-1])


def test_diffusion_fits_and_respects_condition(table, schema) -> None:
    gen = make_generator("diffusion", schema, epochs=3, timesteps=20, hidden_dim=64, n_layers=1, device="cpu")
    gen.fit(table)
    assert gen.loss_history[-1] < gen.loss_history[0] * 1.5  # training runs and loss is finite
    _check_valid(gen.sample(50), table, schema, 50)
    positives = gen.sample_conditional("1", 30)
    assert (positives[schema.target] == "1").all()
    with pytest.raises(ValueError):
        gen.sample_conditional("2", 5)


def test_gaussian_copula_round_trip(table, schema) -> None:
    gen = make_generator("gaussian_copula", schema).fit(table)
    _check_valid(gen.sample(40), table, schema, 40)
    assert (gen.sample_conditional("1", 10)[schema.target] == "1").all()


@pytest.mark.slow
@pytest.mark.parametrize("name", ["ctgan", "tvae"])
def test_neural_sdv_generators(name, table, schema) -> None:
    gen = make_generator(name, schema, epochs=2).fit(table)
    _check_valid(gen.sample(30), table, schema, 30)


def test_unknown_generator_is_rejected(schema) -> None:
    with pytest.raises(KeyError):
        make_generator("gpt", schema)
    assert {"gaussian_copula", "ctgan", "tvae", "diffusion"} <= set(REGISTRY)


def test_sagemaker_entry_point_runs_locally(tmp_path, table) -> None:
    sys.path.insert(0, str(REPO / "sagemaker"))
    import train as entry  # noqa: PLC0415

    table.iloc[:400].to_csv(tmp_path / "train.csv", index=False)
    table.iloc[400:].to_csv(tmp_path / "holdout.csv", index=False)
    args = ["--model", "gaussian_copula", "--train-dir", str(tmp_path), "--holdout-dir", str(tmp_path),
            "--model-dir", str(tmp_path / "m"), "--output-dir", str(tmp_path / "o")]
    metrics = entry.main(args)
    assert 0 <= metrics["synth_score"] <= 1
    assert json.loads((tmp_path / "m" / "metrics.json").read_text())["tstr_auc"] == metrics["tstr_auc"]
    assert (tmp_path / "o" / "synthetic.csv").exists()
    with pytest.raises(SystemExit):
        entry.main([*args, "--epochs", "5"])  # epochs is not a Gaussian Copula hyperparameter
