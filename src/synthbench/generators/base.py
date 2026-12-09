"""The contract every synthesizer implements, plus shared behaviour: hyperparameter validation,
input/output data contracts, chunked sampling, and versioned persistence.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, ValidationError

from synthbench import __version__
from synthbench.data.contract import conform, validate
from synthbench.data.schema import Schema
from synthbench.exceptions import ArtifactError, GeneratorError, GeneratorNotFittedError

logger = logging.getLogger(__name__)

METADATA_FILE = "generator.json"
ARTIFACT_FORMAT = 1
DEFAULT_SAMPLE_BATCH = 50_000
MIN_TRAIN_ROWS = 50


class GeneratorParams(BaseModel):
    """Base for per-generator hyperparameters. Unknown keys are rejected, so a typo in a config or an
    HPO search space fails the first job instead of silently training with defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Generator(ABC):
    name: ClassVar[str]
    params_model: ClassVar[type[GeneratorParams]] = GeneratorParams

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        self.schema = schema
        self.seed = seed
        try:
            self.params = self.params_model(**params)
        except ValidationError as err:
            raise GeneratorError(f"invalid hyperparameters for {self.name}: {err}") from err
        self._fitted = False

    # ------------------------------------------------------------------ public API
    def fit(self, data: pd.DataFrame) -> Self:
        frame = conform(validate(data, self.schema, min_rows=MIN_TRAIN_ROWS), self.schema)
        self._seed_everything(self.seed)
        logger.info("fitting generator", extra={"generator": self.name, "rows": len(frame)})
        try:
            self._fit(frame)
        except Exception as err:
            raise GeneratorError(f"{self.name} failed to fit: {err}") from err
        self._fitted = True
        return self

    def sample(self, n: int, *, batch_size: int = DEFAULT_SAMPLE_BATCH) -> pd.DataFrame:
        """Generate `n` rows in bounded-memory batches; output always satisfies the schema contract."""
        return self._batched(n, batch_size, self._sample)

    def sample_conditional(self, label: str, n: int, *, batch_size: int = DEFAULT_SAMPLE_BATCH) -> pd.DataFrame:
        """Generate `n` rows whose target column equals `label`."""
        if label not in self.schema.target_labels:
            raise GeneratorError(f"unknown target label {label!r}; expected one of {self.schema.target_labels}")
        return self._batched(n, batch_size, lambda k: self._sample_conditional(label, k))

    def save(self, directory: Path) -> Path:
        self._require_fitted()
        directory.mkdir(parents=True, exist_ok=True)
        self._save_payload(directory)
        meta = {
            "format": ARTIFACT_FORMAT,
            "generator": self.name,
            "synthbench_version": __version__,
            "seed": self.seed,
            "params": self.params.model_dump(mode="json"),
            "schema": {
                "numeric": list(self.schema.numeric),
                "categorical": list(self.schema.categorical),
                "target": self.schema.target,
                "target_labels": list(self.schema.target_labels),
            },
            "saved_at": datetime.now(UTC).isoformat(),
        }
        (directory / METADATA_FILE).write_text(json.dumps(meta, indent=2))
        return directory

    @classmethod
    def load(cls, directory: Path) -> Self:
        meta = read_metadata(directory)
        if meta["generator"] != cls.name:
            raise ArtifactError(f"artifact holds {meta['generator']!r}, not {cls.name!r}")
        s = meta["schema"]
        schema = Schema(tuple(s["numeric"]), tuple(s["categorical"]), s["target"], tuple(s["target_labels"]))
        instance = cls(schema, meta["seed"], **meta["params"])
        try:
            instance._load_payload(directory)
        except Exception as err:
            raise ArtifactError(f"cannot load {cls.name} payload from {directory}: {err}") from err
        instance._fitted = True
        return instance

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    # ------------------------------------------------------------------ subclass hooks
    @abstractmethod
    def _fit(self, data: pd.DataFrame) -> None: ...

    @abstractmethod
    def _sample(self, n: int) -> pd.DataFrame: ...

    @abstractmethod
    def _sample_conditional(self, label: str, n: int) -> pd.DataFrame: ...

    @abstractmethod
    def _save_payload(self, directory: Path) -> None: ...

    @abstractmethod
    def _load_payload(self, directory: Path) -> None: ...

    # ------------------------------------------------------------------ helpers
    def _batched(self, n: int, batch_size: int, draw: Any) -> pd.DataFrame:
        self._require_fitted()
        if n < 0 or batch_size <= 0:
            raise GeneratorError(f"n must be >= 0 and batch_size > 0 (got n={n}, batch_size={batch_size})")
        if n == 0:
            return conform(pd.DataFrame(columns=self.schema.columns), self.schema)
        parts = []
        for i, start in enumerate(range(0, n, batch_size)):
            self._seed_everything(self.seed + 1 + i)  # reproducible yet distinct per batch
            parts.append(draw(min(batch_size, n - start)))
        return conform(pd.concat(parts, ignore_index=True), self.schema)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise GeneratorNotFittedError(f"{self.name} must be fitted (or loaded) first")

    @staticmethod
    def _seed_everything(seed: int) -> None:
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)


def read_metadata(directory: Path) -> dict[str, Any]:
    path = directory / METADATA_FILE
    if not path.exists():
        raise ArtifactError(f"no generator artifact at {directory} (missing {METADATA_FILE})")
    meta: dict[str, Any] = json.loads(path.read_text())
    if meta.get("format") != ARTIFACT_FORMAT:
        raise ArtifactError(f"unsupported artifact format {meta.get('format')!r}; expected {ARTIFACT_FORMAT}")
    return meta
