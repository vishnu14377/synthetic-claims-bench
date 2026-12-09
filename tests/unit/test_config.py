from __future__ import annotations

from pathlib import Path

import pytest

from synthbench.config import BenchmarkConfig, ModelConfig, load_config
from synthbench.exceptions import ConfigError

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["benchmark.yaml", "smoke.yaml"])
def test_shipped_configs_are_valid(name: str) -> None:
    config = load_config(REPO / "configs" / name)
    assert config.enabled_models


def test_overrides_use_dotted_keys(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("models: [{name: gaussian_copula}]\n")
    config = load_config(path, {"data.max_rows": 500, "evaluation.privacy_gate.min_dcr_ratio": 0.8})
    assert config.data.max_rows == 500
    assert config.evaluation.privacy_gate.min_dcr_ratio == 0.8


@pytest.mark.parametrize(
    "body",
    [
        "models: [{name: ctgan}]\nunknown_key: 1\n",  # typo in a top-level key
        "models: [{name: ctgan}, {name: ctgan}]\n",  # duplicate model
        "models: [{name: ctgan}]\ndata: {holdout_fraction: 1.5}\n",  # out of range
        "models: [\n",  # malformed YAML
    ],
)
def test_invalid_configs_fail_with_config_error(tmp_path: Path, body: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(body)
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_config_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")


def test_fingerprint_tracks_content_and_disabled_models_are_skipped() -> None:
    a = BenchmarkConfig(models=[ModelConfig(name="ctgan"), ModelConfig(name="tvae", enabled=False)])
    b = BenchmarkConfig(models=[ModelConfig(name="ctgan"), ModelConfig(name="tvae", enabled=False)])
    c = BenchmarkConfig(models=[ModelConfig(name="ctgan", params={"epochs": 5})])
    assert a.fingerprint() == b.fingerprint() != c.fingerprint()
    assert [m.name for m in a.enabled_models] == ["ctgan"]
