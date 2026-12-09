from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from synthbench import generators
from synthbench.data import Schema
from synthbench.exceptions import ArtifactError, GeneratorError, GeneratorNotFittedError
from synthbench.generators.diffusion import cosine_alpha_bar, resolve_device

TINY_DIFFUSION = {"epochs": 3, "timesteps": 20, "hidden_dim": 32, "n_layers": 1, "batch_size": 128}


def test_registry_lists_builtin_generators() -> None:
    assert generators.available() == ["ctgan", "diffusion", "gaussian_copula", "tvae"]
    with pytest.raises(GeneratorError, match="unknown generator"):
        generators.get("gan9000")


def test_registering_a_duplicate_name_fails() -> None:
    with pytest.raises(GeneratorError, match="registered twice"):
        generators.register(generators.get("ctgan"))


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("ctgan", {"epochs": 0}),
        ("ctgan", {"batch_size": 505}),  # not a multiple of pac=10
        ("tvae", {"learning_rate": 1e-3}),  # unknown key: rejected, not silently ignored
        ("diffusion", {"device": "tpu"}),
        ("gaussian_copula", {"default_distribution": "cauchy"}),
    ],
)
def test_invalid_hyperparameters_are_rejected(schema: Schema, name: str, params: dict[str, object]) -> None:
    with pytest.raises(GeneratorError, match="invalid hyperparameters"):
        generators.create(name, schema, **params)


def test_sampling_before_fit_fails(schema: Schema) -> None:
    gen = generators.create("gaussian_copula", schema)
    assert not gen.is_fitted
    with pytest.raises(GeneratorNotFittedError):
        gen.sample(5)
    with pytest.raises(GeneratorNotFittedError):
        gen.save(Path("unused"))


def test_fit_validates_input_contract(table: pd.DataFrame, schema: Schema) -> None:
    with pytest.raises(Exception, match="data contract violated"):
        generators.create("gaussian_copula", schema).fit(table.drop(columns=["race"]))


def test_gaussian_copula_output_satisfies_schema(table: pd.DataFrame, schema: Schema) -> None:
    gen = generators.create("gaussian_copula", schema).fit(table)
    out = gen.sample(250, batch_size=100)  # exercises multi-batch sampling
    assert list(out.columns) == schema.columns and len(out) == 250
    assert (out[list(schema.numeric)] >= 0).all().all()
    assert gen.sample(0).empty
    with pytest.raises(GeneratorError):
        gen.sample(-1)


def test_conditional_sampling_rejects_unknown_label(table: pd.DataFrame, schema: Schema) -> None:
    gen = generators.create("gaussian_copula", schema).fit(table)
    with pytest.raises(GeneratorError, match="unknown target label"):
        gen.sample_conditional("2", 5)


def test_sdv_generator_save_load_round_trip(table: pd.DataFrame, schema: Schema, tmp_path: Path) -> None:
    gen = generators.create("gaussian_copula", schema, seed=3).fit(table)
    loaded = generators.load(gen.save(tmp_path / "gc"))
    assert loaded.name == "gaussian_copula" and loaded.seed == 3
    pd.testing.assert_frame_equal(gen.sample(50), loaded.sample(50))


def test_diffusion_fits_respects_condition_and_round_trips(table: pd.DataFrame, schema: Schema, tmp_path: Path) -> None:
    gen = generators.create("diffusion", schema, device="cpu", **TINY_DIFFUSION).fit(table)
    assert len(gen.loss_history) == 3
    positives = gen.sample_conditional("1", 40)
    assert (positives[schema.target] == "1").all()
    loaded = generators.load(gen.save(tmp_path / "diff"))
    pd.testing.assert_frame_equal(gen.sample(30), loaded.sample(30))


def test_load_rejects_missing_and_mismatched_artifacts(saved_copula: Path, tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="no generator artifact"):
        generators.load(tmp_path / "empty")
    with pytest.raises(ArtifactError, match="not 'ctgan'"):
        generators.get("ctgan").load(saved_copula)
    (saved_copula / "synthesizer.pkl").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="cannot load"):
        generators.load(saved_copula)


def test_cosine_schedule_is_monotone_and_bounded() -> None:
    ab = cosine_alpha_bar(100)
    assert torch.all(ab[1:] <= ab[:-1]) and 0 < ab[-1] < ab[0] <= 1


def test_explicit_device_is_respected() -> None:
    assert resolve_device("cpu").type == "cpu"


@pytest.mark.slow
@pytest.mark.parametrize("name", ["ctgan", "tvae"])
def test_neural_sdv_generators_train_and_sample(name: str, table: pd.DataFrame, schema: Schema) -> None:
    gen = generators.create(name, schema, epochs=2, batch_size=100).fit(table)
    assert len(gen.sample(64)) == 64
