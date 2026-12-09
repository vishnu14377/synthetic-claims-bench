"""Wrappers around SDV's Gaussian Copula, CTGAN and TVAE synthesizers (SDV 2.x API)."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import torch
from sdv.metadata import Metadata
from sdv.sampling import Condition
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

from synthbench.data import Schema
from synthbench.generators.base import Generator

logger = logging.getLogger(__name__)
TABLE = "table"


def build_metadata(schema: Schema) -> Metadata:
    """Declare column types explicitly rather than trusting auto-detection.

    Detection would mark the 0/1 target and small-integer counts as the wrong
    sdtype; an explicit schema keeps every model on the same footing.
    """
    columns: dict[str, dict[str, str]] = {c: {"sdtype": "numerical"} for c in schema.numeric}
    columns.update({c: {"sdtype": "categorical"} for c in schema.categorical})
    return Metadata.load_from_dict({"tables": {TABLE: {"columns": columns}}})


class _SDVGenerator(Generator):
    synthesizer_cls: type = GaussianCopulaSynthesizer

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        super().__init__(schema, seed)
        self.params = params
        self._model: Any = None

    def _make(self) -> Any:
        return self.synthesizer_cls(build_metadata(self.schema), **self.params)

    def fit(self, data: pd.DataFrame) -> _SDVGenerator:
        torch.manual_seed(self.seed)
        self._model = self._make()
        frame = data[self.schema.columns].copy()
        for col in self.schema.categorical:
            frame[col] = frame[col].astype(str)
        self._model.fit({TABLE: frame})
        return self

    def sample(self, n: int) -> pd.DataFrame:
        return self._finalize(self._model.sample(num_rows=n)[TABLE])

    def sample_conditional(self, target_value: str, n: int) -> pd.DataFrame:
        condition = Condition({self.schema.target: target_value}, num_rows=n)
        out = self._model.sample_from_conditions([condition])[TABLE]
        return self._finalize(out)


class GaussianCopulaGenerator(_SDVGenerator):
    name = "gaussian_copula"
    synthesizer_cls = GaussianCopulaSynthesizer

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        params.setdefault("default_distribution", "beta")
        super().__init__(schema, seed, **params)


class CTGANGenerator(_SDVGenerator):
    name = "ctgan"
    synthesizer_cls = CTGANSynthesizer

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        params.setdefault("epochs", 300)
        params.setdefault("enable_gpu", torch.cuda.is_available())
        super().__init__(schema, seed, **params)


class TVAEGenerator(_SDVGenerator):
    name = "tvae"
    synthesizer_cls = TVAESynthesizer

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        params.setdefault("epochs", 300)
        params.setdefault("enable_gpu", torch.cuda.is_available())
        super().__init__(schema, seed, **params)
