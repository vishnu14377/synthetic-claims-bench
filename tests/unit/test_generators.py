from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.optim.lr_scheduler import OneCycleLR

from synthbench import generators
from synthbench.data import TARGET, Schema
from synthbench.exceptions import ArtifactError, GeneratorError, GeneratorNotFittedError
from synthbench.generators import diffusion
from synthbench.generators.diffusion import CHECKPOINT_FILE, DiffusionGenerator, cosine_alpha_bar, resolve_device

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
        ("ctgan", {"pac": 3, "batch_size": 500}),  # the check follows pac, not a hard-coded 10
        ("ctgan", {"pac": 5, "batch_size": 15}),  # a multiple of pac but odd: CTGAN asserts an even batch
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


def test_ctgan_batch_size_check_follows_pac(schema: Schema) -> None:
    gen = generators.create("ctgan", schema, pac=4, batch_size=504)  # even, divides by 4, not by 10
    assert gen.params.model_dump()["pac"] == 4


@pytest.mark.parametrize(
    ("column", "value", "problem"),
    [
        (TARGET, "2", "unexpected labels"),
        ("gender", None, "null values"),
        ("num_medications", float("inf"), "infinite values"),
    ],
)
def test_sample_rejects_output_that_breaks_the_contract(
    table: pd.DataFrame, schema: Schema, monkeypatch: pytest.MonkeyPatch, column: str, value: object, problem: str
) -> None:
    gen = generators.create("gaussian_copula", schema).fit(table)
    good = gen.sample(20)

    def broken(n: int) -> pd.DataFrame:
        frame = good.head(n).astype({column: object})
        frame.loc[0, column] = value
        return frame

    monkeypatch.setattr(gen, "_sample", broken)
    with pytest.raises(GeneratorError, match=f"break the data contract(.|\\n)*{problem}"):
        gen.sample(10)


def test_sample_clips_negative_counts_and_warns_on_short_output(
    table: pd.DataFrame, schema: Schema, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    gen = generators.create("gaussian_copula", schema).fit(table)
    good = gen.sample(20)
    monkeypatch.setattr(gen, "_sample", lambda n: good.head(n - 2).assign(num_procedures=-0.4))
    with caplog.at_level(logging.WARNING):
        out = gen.sample(10)
    assert len(out) == 8 and (out["num_procedures"] == 0).all()
    assert "fewer rows than requested" in caplog.text


CKPT_DIFFUSION = {**TINY_DIFFUSION, "epochs": 4, "device": "cpu"}


def _count_epochs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = DiffusionGenerator._train_epoch

    def counted(self: DiffusionGenerator, *args: object, **kwargs: object) -> float:
        calls.append(1)
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(DiffusionGenerator, "_train_epoch", counted)
    return calls


def _keep_annealing_function_in_scheduler_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make OneCycleLR behave like torch < 2.4, the version in the SageMaker image, which stores a function in
    its state dict. The weights_only loader refuses to unpickle functions."""
    original = OneCycleLR.__init__

    def init(self: OneCycleLR, *args: object, **kwargs: object) -> None:
        original(self, *args, **kwargs)  # type: ignore[arg-type]
        vars(self).pop("_anneal_func_type", None)
        vars(self)["anneal_func"] = OneCycleLR._annealing_cos

    monkeypatch.setattr(OneCycleLR, "__init__", init)


@pytest.mark.parametrize("torch_2_3_scheduler", [False, True], ids=["current-torch", "torch-2.3-scheduler"])
def test_diffusion_resumes_from_checkpoint_and_matches_an_uninterrupted_fit(
    table: pd.DataFrame, schema: Schema, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, torch_2_3_scheduler: bool
) -> None:
    if torch_2_3_scheduler:
        _keep_annealing_function_in_scheduler_state(monkeypatch)
    monkeypatch.setattr(diffusion, "CHECKPOINT_EVERY_EPOCHS", 2)
    uninterrupted = generators.create("diffusion", schema, **CKPT_DIFFUSION).fit(table, checkpoint_dir=tmp_path)
    assert (tmp_path / CHECKPOINT_FILE).exists()  # written after epoch 2 of 4

    # A restarted job: same data, params and seed, same checkpoint directory.
    epochs = _count_epochs(monkeypatch)
    resumed = generators.create("diffusion", schema, **CKPT_DIFFUSION).fit(table, checkpoint_dir=tmp_path)
    assert len(epochs) == 2  # only epochs 3 and 4 ran
    assert resumed.loss_history == uninterrupted.loss_history
    for (name, a), b in zip(
        uninterrupted._net().state_dict().items(), resumed._net().state_dict().values(), strict=True
    ):
        assert torch.equal(a, b), name


@pytest.mark.parametrize(
    ("seed", "overrides", "first_row"),
    [(2, {}, 0), (1, {"hidden_dim": 16}, 0), (1, {}, 1)],
    ids=["other-seed", "other-params", "other-data"],
)
def test_diffusion_ignores_checkpoints_from_another_fit(
    table: pd.DataFrame, schema: Schema, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, seed: int, overrides: dict[str, object], first_row: int,
) -> None:  # fmt: skip
    monkeypatch.setattr(diffusion, "CHECKPOINT_EVERY_EPOCHS", 2)
    generators.create("diffusion", schema, seed=1, **CKPT_DIFFUSION).fit(table, checkpoint_dir=tmp_path)
    epochs = _count_epochs(monkeypatch)
    other = generators.create("diffusion", schema, seed=seed, **{**CKPT_DIFFUSION, **overrides})
    with caplog.at_level(logging.WARNING):
        other.fit(table.iloc[first_row:].reset_index(drop=True), checkpoint_dir=tmp_path)
    assert len(epochs) == 4 and "different fit" in caplog.text


def test_diffusion_ignores_an_unreadable_checkpoint(
    table: pd.DataFrame, schema: Schema, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:  # fmt: skip
    (tmp_path / CHECKPOINT_FILE).write_bytes(b"not a checkpoint")
    epochs = _count_epochs(monkeypatch)
    with caplog.at_level(logging.WARNING):
        generators.create("diffusion", schema, **CKPT_DIFFUSION).fit(table, checkpoint_dir=tmp_path)
    assert len(epochs) == 4 and "unreadable checkpoint" in caplog.text


def test_generators_without_checkpoint_support_warn_and_still_fit(
    table: pd.DataFrame, schema: Schema, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        gen = generators.create("gaussian_copula", schema).fit(table, checkpoint_dir=tmp_path)
    assert gen.is_fitted and "restarts from scratch" in caplog.text
    assert not any(tmp_path.iterdir())
