from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from synthbench.aws.jobs import (
    CHECKPOINT_LOCAL_PATH,
    METRIC_DEFINITIONS,
    SEARCH_SPACES,
    AwsSettings,
    channels,
    checkpoint_uri,
    endpoint_spec,
    estimator_spec,
    registry_spec,
    training_job_name,
    tuner_spec,
)
from synthbench.aws.training import _hyperparameters, read_channel
from synthbench.data import Schema
from synthbench.exceptions import ConfigError

ROLE = "arn:aws:iam::123456789012:role/SageMakerExecutionRole"


@pytest.fixture
def aws() -> AwsSettings:
    return AwsSettings(bucket="ml-artifacts", role=ROLE)


def test_settings_validate_role_arn() -> None:
    with pytest.raises(ValidationError):
        AwsSettings(bucket="ml-artifacts", role="not-an-arn")


def test_estimator_spec_uses_spot_gpu_and_tags(aws: AwsSettings) -> None:
    spec = estimator_spec("ctgan", aws, {"epochs": 300})
    assert spec["instance_type"] == "ml.g4dn.xlarge" and spec["use_spot_instances"]
    assert spec["max_wait"] == 2 * spec["max_run"]
    assert spec["hyperparameters"] == {"model": "ctgan", "epochs": 300}
    assert {"Key": "model", "Value": "ctgan"} in spec["tags"]
    assert Path(spec["source_dir"], spec["entry_point"]).exists()


def test_estimator_spec_on_demand_vpc_and_kms() -> None:
    aws = AwsSettings(bucket="b-1", role=ROLE, use_spot=False, vpc_subnets=["subnet-1"], vpc_security_groups=["sg-1"],
                      kms_key_id="key-1")  # fmt: skip
    spec = estimator_spec("gaussian_copula", aws)
    assert spec["max_wait"] is None and spec["subnets"] == ["subnet-1"] and spec["output_kms_key"] == "key-1"


def test_unknown_model_and_bad_parallelism_are_rejected(aws: AwsSettings) -> None:
    with pytest.raises(ConfigError):
        estimator_spec("gan9000", aws)
    with pytest.raises(ConfigError, match="no search space"):
        tuner_spec("gaussian_copula", aws, 10, 2)
    with pytest.raises(ConfigError, match="max_parallel"):
        tuner_spec("ctgan", aws, 2, 4)


def test_tuner_objective_matches_a_metric_definition(aws: AwsSettings) -> None:
    spec = tuner_spec("diffusion", aws, 20, 4)
    assert spec["objective_metric_name"] in {m["Name"] for m in METRIC_DEFINITIONS}
    assert spec["strategy"] == "Bayesian"
    # The objective is only printed once, after training, so SageMaker's early stopping has nothing to act on.
    assert spec["early_stopping_type"] == "Off"


def test_ctgan_search_space_respects_pac() -> None:
    _, sizes = SEARCH_SPACES["ctgan"]["batch_size"]
    assert all(size % 10 == 0 and size % 2 == 0 for size in sizes)


def test_training_job_gets_its_own_checkpoint_prefix(aws: AwsSettings) -> None:
    name = training_job_name("gaussian_copula", datetime(2026, 12, 11, 9, 30, 5, 123456, tzinfo=UTC))
    assert name == "synth-gaussian-copula-20261211-093005-123"  # milliseconds, like the SDK's own default
    assert re.fullmatch(r"[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}", name)  # SageMaker job-name rule
    uri = checkpoint_uri(aws, name)
    assert uri == f"s3://ml-artifacts/synthetic-claims-bench/output/checkpoints/{name}"

    spec = estimator_spec("diffusion", aws, {"epochs": 600}, checkpoint_s3_uri=uri)
    assert spec["checkpoint_s3_uri"] == uri and spec["checkpoint_local_path"] == CHECKPOINT_LOCAL_PATH
    assert spec["hyperparameters"]["checkpoint-dir"] == CHECKPOINT_LOCAL_PATH


def test_tuning_estimator_has_no_shared_checkpoint_prefix(aws: AwsSettings) -> None:
    spec = estimator_spec("diffusion", aws)
    assert "checkpoint_s3_uri" not in spec and "checkpoint-dir" not in spec["hyperparameters"]


def test_registry_and_endpoint_specs(aws: AwsSettings) -> None:
    reg = registry_spec("diffusion", aws, {"synth_score": 0.73})
    assert reg["approval_status"] == "PendingManualApproval"
    assert reg["customer_metadata_properties"] == {"synth_score": "0.730000"}
    assert endpoint_spec("diffusion", "serverless")["serverless"]["memory_size_in_mb"] == 6144
    assert endpoint_spec("diffusion", "realtime")["data_capture"]["sampling_percentage"] == 20
    assert channels(aws)["train"] == "s3://ml-artifacts/synthetic-claims-bench/data/train"


def test_hyperparameter_flags_are_parsed_to_native_types() -> None:
    parsed = _hyperparameters(["--epochs", "300", "--generator-lr", "2e-4", "--default_distribution", "beta"])
    assert parsed == {"epochs": 300, "generator_lr": 2e-4, "default_distribution": "beta"}
    with pytest.raises(ConfigError, match="malformed"):
        _hyperparameters(["--epochs"])


def test_sagemaker_reserved_hyperparameters_are_dropped() -> None:
    # Automatic Model Tuning adds `_tuning_objective_metric`; the generator params models reject unknown keys.
    flags = ["--epochs", "300", "--_tuning_objective_metric", "synth_score", "--sagemaker_program", "train.py"]
    assert _hyperparameters(flags) == {"epochs": 300}


def test_read_channel_reports_missing_file(tmp_path: Path, schema: Schema) -> None:
    with pytest.raises(ConfigError, match="did the channel upload"):
        read_channel(tmp_path, "train.csv", schema)
