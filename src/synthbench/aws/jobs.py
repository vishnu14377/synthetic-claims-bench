"""SageMaker job specifications: training, Automatic Model Tuning, Model Registry, and endpoints.

Specs are built as plain dicts first and handed to the SageMaker SDK only at submit time, so every
job can be reviewed with `--dry-run` (and unit-tested) without AWS credentials.

Cost and operations choices (see docs/tradeoffs.md):
  * Managed Spot training is the default (typically 60-70% cheaper). A single training job gets its own
    S3 checkpoint prefix, so an interrupted diffusion fit resumes where it stopped; SDV models restart.
    Tuning trials don't checkpoint: the tuner gives every trial the same checkpoint URI, so trials would
    overwrite each other's checkpoints. An interrupted trial restarts.
  * GPU only where it pays: g4dn for CTGAN/TVAE/diffusion, CPU for Gaussian Copula.
  * `max_run` caps runaway jobs. Tuning early stopping is off: the objective (`synth_score`) needs a
    full evaluation, so it is reported once at the end of training, and SageMaker's early stopping only
    acts on objective values reported during training.
  * Every resource is tagged project/model for Cost Explorer; metrics stream to CloudWatch.
  * Models register as PendingManualApproval: nothing reaches an endpoint without a human sign-off.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synthbench.exceptions import ConfigError

os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")

PACKAGE_DIR = Path(__file__).resolve().parents[1]
ENTRY_DIR = PACKAGE_DIR.parents[1] / "sagemaker"
FRAMEWORK_VERSION = "2.3"
PY_VERSION = "py311"
PROJECT = "synthetic-claims-bench"
OBJECTIVE = "synth_score"
CHECKPOINT_LOCAL_PATH = "/opt/ml/checkpoints"
METRIC_NAMES = (
    "synth_score",
    "tstr_auc",
    "detection_auc",
    "marginal",
    "pairwise",
    "dcr_ratio",
    "privacy_pass",
    "fit_seconds",
)
METRIC_DEFINITIONS = [{"Name": n, "Regex": rf"{n}=([0-9\.eE+-]+);"} for n in METRIC_NAMES]

TRAINING_INSTANCE = {
    "gaussian_copula": "ml.m5.2xlarge",
    "ctgan": "ml.g4dn.xlarge",
    "tvae": "ml.g4dn.xlarge",
    "diffusion": "ml.g4dn.xlarge",
}

# Search spaces as data: ("int", lo, hi) | ("float-log", lo, hi) | ("choice", [values]).
# CTGAN batch sizes must be even and multiples of its pac (default 10); CTGANParams checks this.
SEARCH_SPACES: dict[str, dict[str, tuple[Any, ...]]] = {
    "ctgan": {
        "epochs": ("int", 100, 500),
        "batch_size": ("choice", [500, 1000, 2000]),
        "embedding_dim": ("choice", [64, 128, 256]),
        "generator_lr": ("float-log", 5e-5, 1e-3),
        "discriminator_lr": ("float-log", 5e-5, 1e-3),
    },
    "tvae": {
        "epochs": ("int", 100, 500),
        "batch_size": ("choice", [250, 500, 1000]),
        "embedding_dim": ("choice", [64, 128, 256]),
        "l2scale": ("float-log", 1e-6, 1e-3),
    },
    "diffusion": {
        "epochs": ("int", 200, 1200),
        "timesteps": ("choice", [250, 500, 1000]),
        "hidden_dim": ("choice", [256, 512, 1024]),
        "n_layers": ("int", 2, 6),
        "lr": ("float-log", 1e-4, 3e-3),
    },
}


class AwsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bucket: str = Field(..., min_length=3)
    role: str = Field(..., pattern=r"^arn:aws[\w-]*:iam::\d{12}:role/.+")
    prefix: str = PROJECT
    use_spot: bool = True
    max_run_seconds: int = Field(2 * 3600, gt=0)
    vpc_subnets: list[str] = Field(default_factory=list)
    vpc_security_groups: list[str] = Field(default_factory=list)
    kms_key_id: str | None = None

    @property
    def data_uri(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}/data"

    @property
    def output_uri(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}/output"

    def tags(self, **extra: str) -> list[dict[str, str]]:
        return [{"Key": "project", "Value": PROJECT}, *({"Key": k, "Value": v} for k, v in extra.items())]


def channels(aws: AwsSettings) -> dict[str, str]:
    return {"train": f"{aws.data_uri}/train", "holdout": f"{aws.data_uri}/holdout"}


def training_job_name(model: str, at: datetime) -> str:
    """SageMaker-valid job name that also names the job's checkpoint prefix.

    Millisecond resolution, like the SDK's own default, so two jobs started in the same second don't collide.
    """
    return f"synth-{model.replace('_', '-')}-{at:%Y%m%d-%H%M%S}-{at.microsecond // 1000:03d}"


def checkpoint_uri(aws: AwsSettings, job_name: str) -> str:
    return f"{aws.output_uri}/checkpoints/{job_name}"


def estimator_spec(
    model: str,
    aws: AwsSettings,
    hyperparameters: dict[str, Any] | None = None,
    *,
    checkpoint_s3_uri: str | None = None,
) -> dict[str, Any]:
    """Estimator kwargs. With `checkpoint_s3_uri`, SageMaker syncs CHECKPOINT_LOCAL_PATH to that prefix and
    restores it when a Spot job restarts; the training script is told to checkpoint there."""
    if model not in TRAINING_INSTANCE:
        raise ConfigError(f"no training instance mapping for {model!r}")
    spec: dict[str, Any] = {
        "entry_point": "train.py",
        "source_dir": str(ENTRY_DIR),
        "dependencies": [str(PACKAGE_DIR)],
        "framework_version": FRAMEWORK_VERSION,
        "py_version": PY_VERSION,
        "role": aws.role,
        "instance_count": 1,
        "instance_type": TRAINING_INSTANCE[model],
        "hyperparameters": {"model": model, **(hyperparameters or {})},
        "metric_definitions": METRIC_DEFINITIONS,
        "output_path": aws.output_uri,
        "use_spot_instances": aws.use_spot,
        "max_run": aws.max_run_seconds,
        "max_wait": 2 * aws.max_run_seconds if aws.use_spot else None,
        "tags": aws.tags(model=model),
        "base_job_name": f"synth-{model.replace('_', '-')}",
        "enable_sagemaker_metrics": True,
    }
    if checkpoint_s3_uri:
        spec.update(checkpoint_s3_uri=checkpoint_s3_uri, checkpoint_local_path=CHECKPOINT_LOCAL_PATH)
        spec["hyperparameters"]["checkpoint-dir"] = CHECKPOINT_LOCAL_PATH
    if aws.vpc_subnets:
        spec.update(subnets=aws.vpc_subnets, security_group_ids=aws.vpc_security_groups)
    if aws.kms_key_id:
        spec.update(volume_kms_key=aws.kms_key_id, output_kms_key=aws.kms_key_id)
    return spec


def tuner_spec(model: str, aws: AwsSettings, max_jobs: int, max_parallel: int) -> dict[str, Any]:
    if model not in SEARCH_SPACES:
        raise ConfigError(f"no search space defined for {model!r}; available: {sorted(SEARCH_SPACES)}")
    if not 1 <= max_parallel <= max_jobs:
        raise ConfigError("need 1 <= max_parallel <= max_jobs")
    return {
        "objective_metric_name": OBJECTIVE,
        "objective_type": "Maximize",
        "strategy": "Bayesian",
        "max_jobs": max_jobs,
        "max_parallel_jobs": max_parallel,
        "early_stopping_type": "Off",  # objective is only reported at the end; see module docstring
        "metric_definitions": METRIC_DEFINITIONS,
        "base_tuning_job_name": f"hpo-{model.replace('_', '-')}",
        "tags": aws.tags(model=model),
    }


def registry_spec(model: str, aws: AwsSettings, metrics: dict[str, float] | None = None) -> dict[str, Any]:
    return {
        "model_package_group_name": f"{aws.prefix}-{model.replace('_', '-')}",
        "content_types": ["application/json"],
        "response_types": ["text/csv", "application/json"],
        "inference_instances": ["ml.m5.xlarge", "ml.g4dn.xlarge"],
        "transform_instances": ["ml.m5.xlarge"],
        "approval_status": "PendingManualApproval",
        "description": f"{model} synthetic readmission generator",
        "customer_metadata_properties": {k: f"{v:.6f}" for k, v in (metrics or {}).items()},
    }


def endpoint_spec(
    model: str, mode: Literal["realtime", "serverless"], instance_type: str = "ml.m5.xlarge"
) -> dict[str, Any]:
    name = f"synth-{model.replace('_', '-')}"
    if mode == "serverless":
        return {"endpoint_name": name, "serverless": {"memory_size_in_mb": 6144, "max_concurrency": 5}}
    return {
        "endpoint_name": name,
        "initial_instance_count": 1,
        "instance_type": instance_type,
        "data_capture": {"sampling_percentage": 20},
    }


def build_ranges(model: str) -> dict[str, Any]:
    """Convert a search space to SageMaker SDK parameter objects (requires the `aws` extra)."""
    from sagemaker.tuner import CategoricalParameter, ContinuousParameter, IntegerParameter

    ranges: dict[str, Any] = {}
    for name, (kind, *args) in SEARCH_SPACES[model].items():
        if kind == "int":
            ranges[name] = IntegerParameter(*args)
        elif kind == "float-log":
            ranges[name] = ContinuousParameter(*args, scaling_type="Logarithmic")
        else:
            ranges[name] = CategoricalParameter(args[0])
    return ranges
