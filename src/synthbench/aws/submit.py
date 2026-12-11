"""Submit specs from `jobs.py` to SageMaker. Kept separate so spec building stays AWS-free and testable."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from synthbench.aws.jobs import (
    AwsSettings,
    build_ranges,
    channels,
    checkpoint_uri,
    endpoint_spec,
    estimator_spec,
    registry_spec,
    tuner_spec,
)

logger = logging.getLogger(__name__)


def upload_split(split_dir: Path, aws: AwsSettings) -> dict[str, str]:
    import sagemaker

    session = sagemaker.Session()
    uris = channels(aws)
    for name, uri in uris.items():
        key_prefix = uri.removeprefix(f"s3://{aws.bucket}/")
        session.upload_data(str(split_dir / f"{name}.csv"), bucket=aws.bucket, key_prefix=key_prefix)
        logger.info("uploaded channel", extra={"channel": name, "uri": uri})
    return uris


def train(model: str, aws: AwsSettings, hyperparameters: dict[str, Any], wait: bool, *, job_name: str) -> str:
    """Submit one training job. Its checkpoints live under a prefix named after the job, so a Spot restart
    of this job resumes its own progress and no other job's."""
    from sagemaker.pytorch import PyTorch

    spec = estimator_spec(model, aws, hyperparameters, checkpoint_s3_uri=checkpoint_uri(aws, job_name))
    estimator = PyTorch(**spec)
    estimator.fit(channels(aws), wait=wait, job_name=job_name)
    submitted: str = estimator.latest_training_job.name
    return submitted


def tune(model: str, aws: AwsSettings, max_jobs: int, max_parallel: int, wait: bool) -> str:
    from sagemaker.pytorch import PyTorch
    from sagemaker.tuner import HyperparameterTuner

    tuner = HyperparameterTuner(
        PyTorch(**estimator_spec(model, aws)),
        hyperparameter_ranges=build_ranges(model),
        **tuner_spec(model, aws, max_jobs, max_parallel),
    )
    tuner.fit(channels(aws), wait=wait)
    name: str = tuner.latest_tuning_job.name
    return name


def register_and_deploy(
    model: str,
    aws: AwsSettings,
    *,
    model_data: str,
    image_uri: str,
    mode: Literal["realtime", "serverless"],
    metrics: dict[str, float] | None = None,
    deploy: bool = False,
) -> dict[str, Any]:
    """Register a trained artifact in the Model Registry and optionally deploy it.

    `image_uri` is the serving image built from docker/Dockerfile and pushed to ECR; `model_data` is
    the `model.tar.gz` a training job wrote (it contains the saved generator directory).
    """
    from sagemaker.model import Model
    from sagemaker.model_monitor import DataCaptureConfig
    from sagemaker.serverless import ServerlessInferenceConfig

    sm_model = Model(image_uri=image_uri, model_data=model_data, role=aws.role, env={"SYNTHBENCH_LOG_FORMAT": "json"})
    package = sm_model.register(**registry_spec(model, aws, metrics))
    result: dict[str, Any] = {"model_package_arn": package.model_package_arn}
    if not deploy:
        return result
    spec = endpoint_spec(model, mode)
    if mode == "serverless":
        sm_model.deploy(
            endpoint_name=spec["endpoint_name"],
            tags=aws.tags(model=model),
            serverless_inference_config=ServerlessInferenceConfig(**spec["serverless"]),
        )
    else:
        capture = DataCaptureConfig(
            enable_capture=True,
            sampling_percentage=spec["data_capture"]["sampling_percentage"],
            destination_s3_uri=f"s3://{aws.bucket}/{aws.prefix}/capture",
        )
        sm_model.deploy(
            endpoint_name=spec["endpoint_name"],
            initial_instance_count=spec["initial_instance_count"],
            instance_type=spec["instance_type"],
            data_capture_config=capture,
            tags=aws.tags(model=model),
        )
    result["endpoint_name"] = spec["endpoint_name"]
    return result
