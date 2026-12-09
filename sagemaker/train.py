"""SageMaker training entry point: fit one generator, evaluate it, emit metrics for HPO.

Runs inside the SageMaker PyTorch container. Hyperparameters arrive as CLI args;
data arrives through the `train` and `holdout` channels as CSV files. Metric lines
are printed as `name=value;` so the estimator's metric_definitions regexes (and
therefore CloudWatch and Automatic Model Tuning) can pick them up.

Also runs locally:  python sagemaker/train.py --model gaussian_copula \
    --train-dir data/split --holdout-dir data/split --model-dir /tmp/m --output-dir /tmp/o
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd

from synthbench.benchmark import privacy_gate
from synthbench.data import Schema
from synthbench.evaluation import evaluate
from synthbench.generators import make_generator

logger = logging.getLogger("train")

# Hyperparameters each model family accepts; anything else is rejected loudly so a typo
# in a tuning range fails the first job instead of silently tuning nothing.
MODEL_PARAMS: dict[str, dict[str, type]] = {
    "gaussian_copula": {"default_distribution": str},
    "ctgan": {"epochs": int, "batch_size": int, "embedding_dim": int, "generator_lr": float, "discriminator_lr": float},
    "tvae": {"epochs": int, "batch_size": int, "embedding_dim": int, "l2scale": float},
    "diffusion": {"epochs": int, "batch_size": int, "timesteps": int, "hidden_dim": int, "n_layers": int, "lr": float},
}


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, object]]:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(MODEL_PARAMS))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data/split"))
    p.add_argument("--holdout-dir", default=os.environ.get("SM_CHANNEL_HOLDOUT", "data/split"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "artifacts/model"))
    p.add_argument("--output-dir", default=os.environ.get("SM_OUTPUT_DATA_DIR", "artifacts/output"))
    args, unknown = p.parse_known_args(argv)
    return args, _model_params(args.model, unknown)


def _model_params(model: str, unknown: list[str]) -> dict[str, object]:
    allowed = MODEL_PARAMS[model]
    params: dict[str, object] = {}
    it = iter(unknown)
    for flag in it:
        key = flag.lstrip("-").replace("-", "_")
        if key not in allowed:
            raise SystemExit(f"hyperparameter {key!r} is not valid for {model}; allowed: {sorted(allowed)}")
        params[key] = allowed[key](next(it))
    return params


def _read_csv(directory: str, name: str) -> pd.DataFrame:
    path = Path(directory) / name
    if not path.exists():
        raise FileNotFoundError(f"expected {path}; did the channel upload include {name}?")
    return pd.read_csv(path, dtype=str).pipe(_coerce)


def _coerce(frame: pd.DataFrame) -> pd.DataFrame:
    schema = Schema()
    out = frame.copy()
    for col in schema.numeric:
        out[col] = out[col].astype(int)
    return out


def main(argv: list[str] | None = None) -> dict[str, float]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args, params = parse_args(argv)
    schema = Schema()
    train = _read_csv(args.train_dir, "train.csv")
    holdout = _read_csv(args.holdout_dir, "holdout.csv")
    logger.info("model=%s params=%s train=%d holdout=%d", args.model, params, len(train), len(holdout))

    t0 = time.perf_counter()
    gen = make_generator(args.model, schema, args.seed, **params).fit(train)
    fit_seconds = time.perf_counter() - t0
    synth = gen.sample(len(train))
    result = evaluate(train, holdout, synth, schema, seed=args.seed)

    metrics = {
        "synth_score": result.score,
        "tstr_auc": result.tstr.roc_auc,
        "detection_auc": result.detection_auc,
        "marginal": result.marginal,
        "pairwise": result.pairwise,
        "dcr_ratio": result.privacy.dcr_ratio,
        "privacy_pass": float(privacy_gate(result.privacy)),
        "fit_seconds": fit_seconds,
    }
    for name, value in metrics.items():
        print(f"{name}={value:.6f};", flush=True)  # parsed by metric_definitions

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.model_dir) / "metrics.json").write_text(json.dumps({**metrics, "params": params}, indent=2))
    synth.to_csv(Path(args.output_dir) / "synthetic.csv", index=False)
    return metrics


if __name__ == "__main__":
    main()
