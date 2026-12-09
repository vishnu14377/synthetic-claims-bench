"""Benchmark orchestration: load -> validate -> split -> (fit -> sample -> evaluate -> persist) per model.

Each model runs in isolation: one generator failing is recorded in the results and the run carries
on, and results are flushed after every model so a late crash never loses finished work.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from synthbench import generators
from synthbench.config import BenchmarkConfig, ModelConfig
from synthbench.data import (
    DEFAULT_SCHEMA,
    POSITIVE_LABEL,
    Schema,
    Split,
    fingerprint,
    prepare,
    read_raw,
    sample_rows,
    split,
)
from synthbench.evaluation import Evaluation, evaluate
from synthbench.evaluation.privacy import passes_gate
from synthbench.evaluation.utility import TaskScores, augment_minority, train_and_score
from synthbench.exceptions import SynthBenchError
from synthbench.generators import Generator
from synthbench.pipeline.report import COPY_BASELINE, render_markdown
from synthbench.tracking import RunManifest, Tracker, create_tracker, flatten

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    results: dict[str, Any]

    @property
    def ranking(self) -> list[tuple[str, float]]:
        scored = [
            (name, m["score"])
            for name, m in self.results["models"].items()
            if name != COPY_BASELINE and m.get("status") == "succeeded"
        ]
        return sorted(scored, key=lambda item: item[1], reverse=True)


def load_split(config: BenchmarkConfig, schema: Schema = DEFAULT_SCHEMA) -> Split:
    raw = read_raw(config.data.source, config.data.cache_dir)
    table = sample_rows(prepare(raw, schema), config.data.max_rows, config.seed)
    return split(table, schema, config.data.holdout_fraction, config.seed)


def run_benchmark(
    config: BenchmarkConfig,
    data: Split | None = None,
    schema: Schema = DEFAULT_SCHEMA,
    tracker: Tracker | None = None,
) -> RunResult:
    data = data or load_split(config, schema)
    tracker = tracker or create_tracker(config.tracking)
    manifest = RunManifest.create(
        config.fingerprint(),
        fingerprint(data.train),
        train_rows=len(data.train),
        holdout_rows=len(data.holdout),
    )
    tracker.start(manifest, config.model_dump(mode="json"))
    logger.info("run started", extra={"run_id": manifest.run_id, "run_dir": str(tracker.run_dir)})
    try:
        results = _BenchmarkRun(config, data, schema, tracker).execute()
    except BaseException:
        tracker.finish("failed")
        raise
    tracker.finish("succeeded")
    return RunResult(tracker.run_dir, results)


class _BenchmarkRun:
    def __init__(self, config: BenchmarkConfig, data: Split, schema: Schema, tracker: Tracker) -> None:
        self.config, self.data, self.schema, self.tracker = config, data, schema, tracker
        self.eval_config = config.evaluation
        self.n_pos = int((data.train[schema.target] == POSITIVE_LABEL).sum())
        self.trtr: TaskScores | None = None
        self.results: dict[str, Any] = {}

    def execute(self) -> dict[str, Any]:
        train, holdout = self.data.train, self.data.holdout
        self.trtr = train_and_score(train, holdout, self.schema, seed=self.config.seed)
        self.results = {
            "dataset": {
                "train_rows": len(train),
                "holdout_rows": len(holdout),
                "positive_rate": self.n_pos / len(train),
            },
            "trtr": self.trtr.as_dict(),
            "models": {},
        }
        self.tracker.log_metrics(flatten(self.trtr.as_dict()), prefix="trtr.")
        self._record(COPY_BASELINE, self._copy_baseline())
        for model in self.config.enabled_models:
            self._record(model.name, self._run_model(model))
        return self.results

    def _copy_baseline(self) -> dict[str, Any]:
        """Sanity check: 'synthetic' data that is literally the training rows must fail the privacy gate."""
        copy = self.data.train.sample(frac=1.0, random_state=self.config.seed)
        return self._summarize(self._evaluate(copy), 0.0, 0.0, None)

    def _run_model(self, model: ModelConfig) -> dict[str, Any]:
        logger.info("model started", extra={"generator": model.name})
        try:
            gen = generators.create(model.name, self.schema, self.config.seed, **model.params)
            t0 = time.perf_counter()
            gen.fit(self.data.train)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            synth = gen.sample(len(self.data.train))
            sample_s = time.perf_counter() - t0
            evaluation = self._evaluate(synth)
            augmented = self._augment(gen)
            self._persist(gen, synth)
        except SynthBenchError as err:
            logger.exception("model failed", extra={"generator": model.name})
            return {"status": "failed", "error": str(err).splitlines()[0]}
        summary = self._summarize(evaluation, fit_s, sample_s, augmented)
        logger.info(
            "model finished",
            extra={
                "generator": model.name,
                "score": round(summary["score"], 4),
                "privacy_pass": summary["privacy_pass"],
            },
        )
        return summary

    def _evaluate(self, synth: pd.DataFrame) -> Evaluation:
        return evaluate(
            self.data.train,
            self.data.holdout,
            synth,
            self.schema,
            self.eval_config,
            trtr=self.trtr,
            seed=self.config.seed,
        )

    def _augment(self, gen: Generator) -> dict[str, float] | None:
        n = int(self.n_pos * self.eval_config.augment_multiplier)
        if n == 0:
            return None
        try:
            extra = gen.sample_conditional(POSITIVE_LABEL, n)
        except SynthBenchError as err:
            logger.warning("conditional sampling failed", extra={"generator": gen.name, "error": str(err)})
            return None
        augmented = augment_minority(self.data.train, extra)
        return train_and_score(augmented, self.data.holdout, self.schema, self.config.seed).as_dict()

    def _persist(self, gen: Generator, synth: pd.DataFrame) -> None:
        tracking = self.config.tracking
        if tracking.save_generators:
            gen.save(self.tracker.run_dir / "generators" / gen.name)
        if tracking.sample_rows_to_save:
            samples = self.tracker.run_dir / "samples"
            samples.mkdir(exist_ok=True)
            synth.head(tracking.sample_rows_to_save).to_csv(samples / f"{gen.name}.csv", index=False)

    def _summarize(
        self, evaluation: Evaluation, fit_s: float, sample_s: float, augmented: dict[str, float] | None
    ) -> dict[str, Any]:
        return {
            "status": "succeeded",
            **evaluation.as_dict(),
            "fit_seconds": fit_s,
            "sample_seconds": sample_s,
            "privacy_pass": passes_gate(evaluation.privacy, self.eval_config.privacy_gate),
            "augmented": augmented,
        }

    def _record(self, name: str, summary: dict[str, Any]) -> None:
        self.results["models"][name] = summary
        metrics = {k: v for k, v in summary.items() if k != "per_column"}
        self.tracker.log_metrics(flatten(metrics), prefix=f"{name}.")
        run_dir = self.tracker.run_dir
        (run_dir / "metrics.json").write_text(json.dumps(self.results, indent=2))
        (run_dir / "report.md").write_text(render_markdown(self.results))
