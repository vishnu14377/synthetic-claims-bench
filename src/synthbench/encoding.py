"""Reversible numeric encoding of mixed-type tables.

Numeric columns -> quantile transform to a standard normal (handles skew and
count data); categorical columns -> one-hot blocks. Used by the diffusion model
and by the distance-based privacy metrics so both see the same geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from synthbench.data import Schema


@dataclass
class TabularEncoder:
    schema: Schema
    exclude: tuple[str, ...] = ()
    n_quantiles: int = 1000
    _quantile: QuantileTransformer | None = field(default=None, init=False, repr=False)
    _onehot: OneHotEncoder | None = field(default=None, init=False, repr=False)

    @property
    def numeric(self) -> list[str]:
        return [c for c in self.schema.numeric if c not in self.exclude]

    @property
    def categorical(self) -> list[str]:
        return [c for c in self.schema.categorical if c not in self.exclude]

    def fit(self, data: pd.DataFrame) -> TabularEncoder:
        self._quantile = QuantileTransformer(
            n_quantiles=min(self.n_quantiles, len(data)),
            output_distribution="normal",
            subsample=10**9,
            random_state=0,
        ).fit(data[self.numeric].to_numpy(dtype=float))
        self._onehot = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(
            data[self.categorical].astype(str)
        )
        return self

    @property
    def category_blocks(self) -> list[tuple[int, int]]:
        """(start, end) offsets of each one-hot block inside the encoded vector."""
        assert self._onehot is not None, "call fit() first"
        offset = len(self.numeric)
        blocks = []
        for cats in self._onehot.categories_:
            blocks.append((offset, offset + len(cats)))
            offset += len(cats)
        return blocks

    @property
    def width(self) -> int:
        return self.category_blocks[-1][1] if self.categorical else len(self.numeric)

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        assert self._quantile is not None and self._onehot is not None, "call fit() first"
        num = self._quantile.transform(data[self.numeric].to_numpy(dtype=float))
        cat = self._onehot.transform(data[self.categorical].astype(str))
        return np.hstack([num, cat]).astype(np.float32)

    def inverse_transform(self, matrix: np.ndarray) -> pd.DataFrame:
        """Decode: inverse quantile for numerics, argmax within each one-hot block."""
        assert self._quantile is not None and self._onehot is not None, "call fit() first"
        n_num = len(self.numeric)
        num = self._quantile.inverse_transform(np.clip(matrix[:, :n_num], -5.2, 5.2))
        frame = pd.DataFrame(num, columns=self.numeric)
        for col, cats, (lo, hi) in zip(
            self.categorical, self._onehot.categories_, self.category_blocks, strict=True
        ):
            frame[col] = cats[np.argmax(matrix[:, lo:hi], axis=1)]
        return frame
