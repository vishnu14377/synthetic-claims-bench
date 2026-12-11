"""Typed, validated run configuration loaded from YAML.

Every run is fully described by one config file, which is hashed into the run manifest, so any
result can be traced back to the exact settings that produced it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from synthbench.exceptions import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    source: str = Field("uci", description='"uci", a local CSV path, or an s3:// URI')
    cache_dir: Path = Path("data")
    max_rows: int | None = Field(30_000, gt=0, description="subsample the prepared table; null = all rows")
    holdout_fraction: float = Field(0.3, gt=0.0, lt=0.9)


class ModelConfig(_Strict):
    name: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class PrivacyGateConfig(_Strict):
    min_dcr_ratio: float = Field(0.9, gt=0.0, description="synthetic DCR / holdout DCR must be at least this")
    max_exact_match_multiplier: float = Field(1.5, ge=1.0)
    exact_match_slack: float = Field(0.01, ge=0.0)
    max_too_close_rate: float = Field(
        0.10,
        gt=0.0,
        le=1.0,
        description="max share of synthetic rows nearer a training record than 95% of unseen real rows (~5% expected)",
    )


class EvaluationConfig(_Strict):
    max_eval_rows: int = Field(10_000, gt=100, description="cap rows per metric so evaluation cost stays bounded")
    privacy_rows: int = Field(5_000, gt=100)
    detection_folds: int = Field(3, ge=2, le=10)
    augment_multiplier: float = Field(1.0, ge=0.0)
    privacy_gate: PrivacyGateConfig = PrivacyGateConfig()


class TrackingConfig(_Strict):
    backend: Literal["local", "mlflow"] = "local"
    output_dir: Path = Path("runs")
    experiment: str = "synthetic-claims-bench"
    mlflow_tracking_uri: str | None = None
    save_generators: bool = True
    sample_rows_to_save: int = Field(2_000, ge=0)


class BenchmarkConfig(_Strict):
    seed: int = 7
    data: DataConfig = DataConfig()
    models: list[ModelConfig]
    evaluation: EvaluationConfig = EvaluationConfig()
    tracking: TrackingConfig = TrackingConfig()

    @field_validator("models")
    @classmethod
    def _unique_names(cls, models: list[ModelConfig]) -> list[ModelConfig]:
        names = [m.name for m in models]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate model names: {names}")
        return models

    @property
    def enabled_models(self) -> list[ModelConfig]:
        return [m for m in self.models if m.enabled]

    def fingerprint(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_config(path: Path, overrides: dict[str, Any] | None = None) -> BenchmarkConfig:
    """Read and validate a YAML config. `overrides` are dotted keys, e.g. {"data.max_rows": 5000}."""
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as err:
        raise ConfigError(f"cannot read config {path}: {err}") from err
    for dotted, value in (overrides or {}).items():
        _set_dotted(raw, dotted, value)
    try:
        return BenchmarkConfig.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(f"invalid config {path}:\n{err}") from err


def _set_dotted(tree: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = tree
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = value
