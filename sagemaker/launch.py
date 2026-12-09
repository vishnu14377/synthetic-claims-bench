"""Launch a SageMaker training job or an Automatic Model Tuning (HPO) job.

    # 1. write train/holdout CSVs and upload them
    python sagemaker/launch.py prepare --bucket my-bucket
    # 2. a single training job
    python sagemaker/launch.py train --model ctgan --bucket my-bucket --role arn:aws:iam::...:role/SageMakerRole
    # 3. Bayesian HPO over CTGAN, objective = composite synth_score
    python sagemaker/launch.py tune --model ctgan --bucket my-bucket --role ... --max-jobs 20 --parallel 4

Add --dry-run to print the job configuration without calling AWS.

Cost and operations choices (see docs/tradeoffs.md):
  * Managed Spot training (use_spot_instances + max_wait): typically 60-70% cheaper.
    Jobs are short (minutes), so an interruption simply restarts the job; no checkpointing.
  * GPU only where it pays: ml.g4dn.xlarge for CTGAN/TVAE/diffusion, CPU for Gaussian Copula.
  * max_run caps runaway jobs; tuner early_stopping_type="Auto" stops weak trials early.
  * Every job is tagged project/model for Cost Explorer; metrics stream to CloudWatch.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")

REPO = Path(__file__).resolve().parents[1]
FRAMEWORK_VERSION = "2.3"
PY_VERSION = "py311"
PROJECT_TAG = "synthetic-claims-bench"

METRIC_DEFINITIONS = [
    {"Name": name, "Regex": rf"{name}=([0-9\.eE+-]+);"}
    for name in ("synth_score", "tstr_auc", "detection_auc", "marginal", "pairwise", "dcr_ratio", "privacy_pass")
]

INSTANCE = {
    "gaussian_copula": "ml.m5.2xlarge",
    "ctgan": "ml.g4dn.xlarge",
    "tvae": "ml.g4dn.xlarge",
    "diffusion": "ml.g4dn.xlarge",
}

DEFAULT_HPARAMS: dict[str, dict[str, Any]] = {
    "gaussian_copula": {},
    "ctgan": {"epochs": 300, "batch_size": 500},
    "tvae": {"epochs": 300, "batch_size": 500},
    "diffusion": {"epochs": 100, "timesteps": 500},
}


def tuning_ranges(model: str) -> dict[str, Any]:
    """Search spaces. CTGAN batch sizes must be multiples of its pac=10."""
    from sagemaker.tuner import CategoricalParameter, ContinuousParameter, IntegerParameter

    spaces = {
        "ctgan": {
            "epochs": IntegerParameter(100, 500),
            "batch_size": CategoricalParameter([500, 1000, 2000]),
            "embedding_dim": CategoricalParameter([64, 128, 256]),
            "generator_lr": ContinuousParameter(5e-5, 1e-3, scaling_type="Logarithmic"),
            "discriminator_lr": ContinuousParameter(5e-5, 1e-3, scaling_type="Logarithmic"),
        },
        "tvae": {
            "epochs": IntegerParameter(100, 500),
            "batch_size": CategoricalParameter([250, 500, 1000]),
            "embedding_dim": CategoricalParameter([64, 128, 256]),
            "l2scale": ContinuousParameter(1e-6, 1e-3, scaling_type="Logarithmic"),
        },
        "diffusion": {
            "epochs": IntegerParameter(40, 200),
            "timesteps": CategoricalParameter([250, 500, 1000]),
            "hidden_dim": CategoricalParameter([256, 512, 1024]),
            "n_layers": IntegerParameter(2, 6),
            "lr": ContinuousParameter(1e-4, 3e-3, scaling_type="Logarithmic"),
        },
    }
    if model not in spaces:
        raise SystemExit(f"no tuning space for {model}")
    return spaces[model]


def estimator_kwargs(model: str, bucket: str, role: str, spot: bool) -> dict[str, Any]:
    return {
        "entry_point": "train.py",
        "source_dir": str(REPO / "sagemaker"),
        "dependencies": [str(REPO / "src" / "synthbench")],
        "framework_version": FRAMEWORK_VERSION,
        "py_version": PY_VERSION,
        "role": role,
        "instance_count": 1,
        "instance_type": INSTANCE[model],
        "hyperparameters": {"model": model, **DEFAULT_HPARAMS[model]},
        "metric_definitions": METRIC_DEFINITIONS,
        "output_path": f"s3://{bucket}/{PROJECT_TAG}/output",
        "use_spot_instances": spot,
        "max_run": 2 * 3600,
        "max_wait": 4 * 3600 if spot else None,
        "tags": [{"Key": "project", "Value": PROJECT_TAG}, {"Key": "model", "Value": model}],
        "base_job_name": f"synth-{model.replace('_', '-')}",
    }


def channels(bucket: str) -> dict[str, str]:
    prefix = f"s3://{bucket}/{PROJECT_TAG}/data"
    return {"train": f"{prefix}/train", "holdout": f"{prefix}/holdout"}


def cmd_prepare(args: argparse.Namespace) -> None:
    from synthbench.data import load_dataset, split

    out = REPO / "data" / "split"
    out.mkdir(parents=True, exist_ok=True)
    parts = split(load_dataset(REPO / "data", max_rows=args.max_rows))
    parts.train.to_csv(out / "train.csv", index=False)
    parts.holdout.to_csv(out / "holdout.csv", index=False)
    print(f"wrote {out} ({len(parts.train)} train / {len(parts.holdout)} holdout)")
    if args.dry_run:
        return
    import sagemaker

    session = sagemaker.Session()
    for name, uri in channels(args.bucket).items():
        session.upload_data(str(out / f"{name}.csv"), bucket=args.bucket, key_prefix=uri.split(f"{args.bucket}/")[1])
        print(f"uploaded {name} -> {uri}")


def cmd_train(args: argparse.Namespace) -> None:
    kwargs = estimator_kwargs(args.model, args.bucket, args.role, spot=not args.on_demand)
    if args.dry_run:
        print(json.dumps({"estimator": kwargs, "inputs": channels(args.bucket)}, indent=2, default=str))
        return
    from sagemaker.pytorch import PyTorch

    PyTorch(**kwargs).fit(channels(args.bucket), wait=args.wait)


def cmd_tune(args: argparse.Namespace) -> None:
    kwargs = estimator_kwargs(args.model, args.bucket, args.role, spot=not args.on_demand)
    ranges = tuning_ranges(args.model)
    tuner_cfg = {
        "objective_metric_name": "synth_score",
        "objective_type": "Maximize",
        "strategy": "Bayesian",
        "max_jobs": args.max_jobs,
        "max_parallel_jobs": args.parallel,
        "early_stopping_type": "Auto",
        "metric_definitions": METRIC_DEFINITIONS,
        "base_tuning_job_name": f"hpo-{args.model}",
        "tags": kwargs["tags"],
    }
    if args.dry_run:
        print(json.dumps({"estimator": kwargs, "tuner": tuner_cfg, "ranges": {k: repr(v) for k, v in ranges.items()}},
                         indent=2, default=str))
        return
    from sagemaker.pytorch import PyTorch
    from sagemaker.tuner import HyperparameterTuner

    tuner = HyperparameterTuner(PyTorch(**kwargs), hyperparameter_ranges=ranges, **tuner_cfg)
    tuner.fit(channels(args.bucket), wait=args.wait)
    if args.wait:
        print("best job:", tuner.best_training_job())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bucket", required=True)
    common.add_argument("--dry-run", action="store_true")
    prep = sub.add_parser("prepare", parents=[common])
    prep.add_argument("--max-rows", type=int, default=None)
    for name in ("train", "tune"):
        s = sub.add_parser(name, parents=[common])
        s.add_argument("--model", required=True, choices=sorted(INSTANCE))
        s.add_argument("--role", default="arn:aws:iam::000000000000:role/SageMakerExecutionRole")
        s.add_argument("--on-demand", action="store_true", help="disable Managed Spot")
        s.add_argument("--wait", action="store_true")
        if name == "tune":
            s.add_argument("--max-jobs", type=int, default=20)
            s.add_argument("--parallel", type=int, default=4)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    {"prepare": cmd_prepare, "train": cmd_train, "tune": cmd_tune}[args.command](args)


if __name__ == "__main__":
    main()
