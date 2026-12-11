"""Gaussian Copula, CTGAN and TVAE, adapted from SDV 2.x to the `Generator` contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import pandas as pd
import torch
from pydantic import Field, model_validator
from sdv.metadata import Metadata
from sdv.sampling import Condition
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer
from sdv.utils import load_synthesizer

from synthbench.data.schema import Schema
from synthbench.exceptions import GeneratorError
from synthbench.generators.base import Generator, GeneratorParams
from synthbench.generators.registry import register

TABLE = "table"
PAYLOAD_FILE = "synthesizer.pkl"
CONDITIONAL_MAX_TRIES = 100


def build_metadata(schema: Schema) -> Metadata:
    """Declare column types explicitly; auto-detection mistypes the 0/1 target and small integer counts."""
    columns: dict[str, dict[str, str]] = {c: {"sdtype": "numerical"} for c in schema.numeric}
    columns.update({c: {"sdtype": "categorical"} for c in schema.categorical})
    return Metadata.load_from_dict({"tables": {TABLE: {"columns": columns}}})


class _SDVGenerator(Generator):
    synthesizer_cls: ClassVar[Any]

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        super().__init__(schema, seed, **params)
        self._synth: Any = None

    def _synth_kwargs(self) -> dict[str, Any]:
        return self.params.model_dump()

    def _fit(self, data: pd.DataFrame) -> None:
        self._synth = self.synthesizer_cls(build_metadata(self.schema), **self._synth_kwargs())
        self._synth.fit({TABLE: data})

    def _sample(self, n: int) -> pd.DataFrame:
        frame: pd.DataFrame = self._synth.sample(num_rows=n)[TABLE]
        return frame

    def _sample_conditional(self, label: str, n: int) -> pd.DataFrame:
        condition = Condition({self.schema.target: label}, num_rows=n)
        try:
            frame: pd.DataFrame = self._synth.sample_from_conditions(
                [condition], max_tries_per_batch=CONDITIONAL_MAX_TRIES
            )[TABLE]
        except ValueError as err:  # SDV raises when rejection sampling never produces the label
            raise GeneratorError(
                f"{self.name} could not generate rows with {self.schema.target}={label}: {err}"
            ) from err
        return frame

    def _save_payload(self, directory: Path) -> None:
        self._synth.save(str(directory / PAYLOAD_FILE))

    def _load_payload(self, directory: Path) -> None:
        synth = load_synthesizer(str(directory / PAYLOAD_FILE))  # SDV 2.x: module-level loader
        if not isinstance(synth, self.synthesizer_cls):
            raise TypeError(f"payload holds {type(synth).__name__}, expected {self.synthesizer_cls.__name__}")
        self._synth = synth


class GaussianCopulaParams(GeneratorParams):
    default_distribution: Literal["norm", "beta", "truncnorm", "uniform", "gamma", "gaussian_kde"] = "beta"


@register
class GaussianCopulaGenerator(_SDVGenerator):
    name = "gaussian_copula"
    params_model = GaussianCopulaParams
    synthesizer_cls = GaussianCopulaSynthesizer


class _NeuralParams(GeneratorParams):
    epochs: int = Field(300, ge=1, le=5_000)
    batch_size: int = Field(500, ge=10)
    embedding_dim: int = Field(128, ge=8, le=1_024)


class CTGANParams(_NeuralParams):
    generator_lr: float = Field(2e-4, gt=0, lt=1)
    discriminator_lr: float = Field(2e-4, gt=0, lt=1)
    pac: int = Field(10, ge=1)

    @model_validator(mode="after")
    def _batch_fits_pac(self) -> Self:
        # CTGAN asserts an even batch_size, and its discriminator packs `pac` rows into each sample,
        # so the batch must also divide evenly by pac. Checked here so a bad combination fails before training.
        if self.batch_size % 2 or self.batch_size % self.pac:
            raise ValueError(f"batch_size ({self.batch_size}) must be even and a multiple of pac ({self.pac})")
        return self


@register
class CTGANGenerator(_SDVGenerator):
    name = "ctgan"
    params_model = CTGANParams
    synthesizer_cls = CTGANSynthesizer

    def _synth_kwargs(self) -> dict[str, Any]:
        return {**self.params.model_dump(), "enable_gpu": torch.cuda.is_available()}


class TVAEParams(_NeuralParams):
    l2scale: float = Field(1e-5, ge=0)


@register
class TVAEGenerator(_SDVGenerator):
    name = "tvae"
    params_model = TVAEParams
    synthesizer_cls = TVAESynthesizer

    def _synth_kwargs(self) -> dict[str, Any]:
        return {**self.params.model_dump(), "enable_gpu": torch.cuda.is_available()}
