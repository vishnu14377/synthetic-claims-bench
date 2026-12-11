"""Training-job logic that runs inside the SageMaker container (entry point: sagemaker/train.py).

Inputs arrive through the `train` and `holdout` channels; hyperparameters arrive as CLI flags and
are validated by the generator's own params model. SageMaker adds reserved flags of its own (Automatic
Model Tuning passes `_tuning_objective_metric`), which are dropped before validation. Outputs:
  * SM_MODEL_DIR/generator/   the saved generator, packaged by SageMaker as model.tar.gz and
                              served as-is by the inference container
  * SM_MODEL_DIR/metrics.json evaluation metrics, also printed as `name=value;` for CloudWatch/HPO
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from synthbench import generators
from synthbench.aws.jobs import METRIC_NAMES
from synthbench.config import EvaluationConfig
from synthbench.data import DEFAULT_SCHEMA, Schema, conform, validate
from synthbench.evaluation import evaluate
from synthbench.evaluation.privacy import passes_gate
from synthbench.exceptions import ConfigError
from synthbench.logging_config import configure_logging

logger = logging.getLogger(__name__)
GENERATOR_SUBDIR = "generator"
# Hyperparameters SageMaker sets for itself rather than for the training script.
RESERVED_PREFIXES = ("_", "sagemaker_")


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, Any]]:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=generators.available())
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train-dir", type=Path, default=Path(os.environ.get("SM_CHANNEL_TRAIN", "data/split")))
    p.add_argument("--holdout-dir", type=Path, default=Path(os.environ.get("SM_CHANNEL_HOLDOUT", "data/split")))
    p.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SM_MODEL_DIR", "artifacts/model")))
    p.add_argument(
        "--checkpoint-dir",
        "--checkpoint_dir",
        dest="checkpoint_dir",
        type=Path,
        default=None,
        help="resume from and write training checkpoints here (synced to S3 by SageMaker)",
    )
    args, unknown = p.parse_known_args(argv)
    return args, _hyperparameters(unknown)


def _hyperparameters(flags: list[str]) -> dict[str, Any]:
    """SageMaker passes hyperparameters as `--key value` strings; types are coerced by the params model.

    Reserved keys (`_tuning_objective_metric`, `sagemaker_*`) belong to SageMaker, not the generator, so
    they are dropped here; passing them on would fail the params model, which rejects unknown keys.
    """
    if len(flags) % 2:
        raise ConfigError(f"malformed hyperparameter flags: {flags}")
    parsed = {k.lstrip("-").replace("-", "_"): _parse_value(v) for k, v in zip(flags[::2], flags[1::2], strict=True)}
    reserved = sorted(k for k in parsed if k.startswith(RESERVED_PREFIXES))
    if reserved:
        logger.info("ignoring SageMaker-reserved hyperparameters", extra={"keys": reserved})
    return {k: v for k, v in parsed.items() if k not in reserved}


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def read_channel(directory: Path, name: str, schema: Schema) -> pd.DataFrame:
    path = directory / name
    if not path.exists():
        raise ConfigError(f"expected {path}; did the channel upload include {name}?")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return conform(validate(frame, schema), schema)


def main(argv: list[str] | None = None) -> dict[str, float]:
    configure_logging(fmt="json" if "SM_MODEL_DIR" in os.environ else "text")
    args, params = parse_args(argv)
    schema = DEFAULT_SCHEMA
    train = read_channel(args.train_dir, "train.csv", schema)
    holdout = read_channel(args.holdout_dir, "holdout.csv", schema)
    logger.info("training job", extra={"generator": args.model, "params": params, "train_rows": len(train)})

    t0 = time.perf_counter()
    gen = generators.create(args.model, schema, args.seed, **params).fit(train, checkpoint_dir=args.checkpoint_dir)
    fit_seconds = time.perf_counter() - t0
    gen.save(args.model_dir / GENERATOR_SUBDIR)

    eval_config = EvaluationConfig()
    result = evaluate(train, holdout, gen.sample(len(train)), schema, eval_config, seed=args.seed)
    metrics = {
        "synth_score": result.score,
        "tstr_auc": result.tstr.roc_auc,
        "detection_auc": result.detection_auc,
        "marginal": result.marginal,
        "pairwise": result.pairwise,
        "dcr_ratio": result.privacy.dcr_ratio,
        "privacy_pass": float(passes_gate(result.privacy, eval_config.privacy_gate)),
        "fit_seconds": fit_seconds,
    }
    if set(metrics) != set(METRIC_NAMES):
        raise RuntimeError("metric names drifted from the HPO metric definitions in aws/jobs.py")
    for name, value in metrics.items():
        print(f"{name}={value:.6f};", flush=True)  # noqa: T201 - parsed by SageMaker metric_definitions
    (args.model_dir / "metrics.json").write_text(json.dumps({**metrics, "params": params}, indent=2))
    return metrics
