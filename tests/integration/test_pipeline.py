from __future__ import annotations

import json

import pandas as pd
import pytest

from synthbench import generators
from synthbench.config import BenchmarkConfig, ModelConfig
from synthbench.data import Split
from synthbench.generators import registry
from synthbench.generators.sdv_models import GaussianCopulaGenerator
from synthbench.pipeline import COPY_BASELINE, run_benchmark
from synthbench.tracking import LocalTracker

pytestmark = pytest.mark.integration


def test_benchmark_produces_results_artifacts_and_lineage(tiny_config: BenchmarkConfig, split_data: Split) -> None:
    result = run_benchmark(tiny_config, data=split_data)
    run = result.run_dir
    metrics = json.loads((run / "metrics.json").read_text())

    assert set(metrics["models"]) == {COPY_BASELINE, "gaussian_copula", "diffusion"}
    assert not metrics["models"][COPY_BASELINE]["privacy_pass"]  # copying training rows must fail the gate
    assert [name for name, _ in result.ranking] == sorted(
        ["gaussian_copula", "diffusion"], key=lambda n: -metrics["models"][n]["score"]
    )
    assert json.loads((run / "status.json").read_text())["status"] == "succeeded"
    assert json.loads((run / "manifest.json").read_text())["data_fingerprint"]
    assert (run / "generators" / "diffusion" / "generator.json").exists()
    assert len(pd.read_csv(run / "samples" / "gaussian_copula.csv")) == 50
    assert "| gaussian_copula |" in (run / "report.md").read_text()
    assert generators.load(run / "generators" / "gaussian_copula").sample(5).shape[0] == 5


class _BrokenGenerator(GaussianCopulaGenerator):
    name = "broken_for_test"

    def _fit(self, data: pd.DataFrame) -> None:
        raise RuntimeError("simulated out-of-memory")


def test_one_failing_generator_does_not_abort_the_run(
    tiny_config: BenchmarkConfig, split_data: Split, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry._REGISTRY, _BrokenGenerator.name, _BrokenGenerator)  # scoped to this test
    config = tiny_config.model_copy(
        update={"models": [ModelConfig(name="broken_for_test"), ModelConfig(name="gaussian_copula")]}
    )
    result = run_benchmark(config, data=split_data)
    models = result.results["models"]
    assert models["broken_for_test"]["status"] == "failed"
    assert "simulated out-of-memory" in models["broken_for_test"]["error"]
    assert models["gaussian_copula"]["status"] == "succeeded"
    assert "failed:" in (result.run_dir / "report.md").read_text()


def test_unexpected_errors_mark_the_run_failed(tiny_config: BenchmarkConfig, split_data: Split) -> None:
    tracker = LocalTracker(tiny_config.tracking.output_dir)
    bad = Split(split_data.train.drop(columns=["race"]), split_data.holdout)
    with pytest.raises(KeyError):
        run_benchmark(tiny_config, data=bad, tracker=tracker)
    assert json.loads((tracker.run_dir / "status.json").read_text())["status"] == "failed"
