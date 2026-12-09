"""Common interface every synthesizer implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from synthbench.data import Schema


class Generator(ABC):
    """Fit on a real table, then sample new rows (optionally conditioned on the target)."""

    name: str = "base"

    def __init__(self, schema: Schema, seed: int = 7) -> None:
        self.schema = schema
        self.seed = seed

    @abstractmethod
    def fit(self, data: pd.DataFrame) -> Generator: ...

    @abstractmethod
    def sample(self, n: int) -> pd.DataFrame: ...

    @abstractmethod
    def sample_conditional(self, target_value: str, n: int) -> pd.DataFrame:
        """Sample rows whose target column equals ``target_value``."""

    def _finalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Enforce schema column order and dtypes on generated rows."""
        out = frame[self.schema.columns].copy()
        for col in self.schema.numeric:
            out[col] = pd.to_numeric(out[col], errors="coerce").round().clip(lower=0).astype(int)
        for col in self.schema.categorical:
            out[col] = out[col].astype(str)
        return out.reset_index(drop=True)
