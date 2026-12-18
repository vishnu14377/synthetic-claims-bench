"""Launch the pipeline on SageMaker: PySpark preprocessing, CTGAN training, sharded generation.

Written from the SageMaker Python SDK v3 docs, SDK version sagemaker==3.33.0 (pin it: v3 still moves).
Install with: pip install -r requirements-local.txt (adds `six`, which the SDK imports but does not declare).
Imports and signatures were checked against the installed wheel; NOTHING here has run against AWS.

Environment (never hardcode these): CTGANLAB_ROLE_ARN = execution role ARN, CTGANLAB_BUCKET = bucket,
optional CTGANLAB_KMS_KEY_ARN = KMS key for job output, uploads and the manifest (set it for real data).
The caller needs iam:SimulatePrincipalPolicy on the role, or SAGEMAKER_VALIDATE_ROLE=false (ModelTrainer checks it).
S3 layout: s3://<bucket>/raw/, staged/<run_id>/, model/<run_id>/, synthetic/<run_id>/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import evaluate_synthetic
from botocore.exceptions import BotoCoreError, ClientError
from publish_manifest import SUCCESS_NAME, PublishError, open_store, publish
from sagemaker.core import image_uris
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.processing import FrameworkProcessor
from sagemaker.core.shapes import ProcessingInput, ProcessingOutput, ProcessingS3Input, ProcessingS3Output
from sagemaker.core.spark.processing import PySparkProcessor
from sagemaker.core.training import configs
from sagemaker.train import ModelTrainer

ROLE_ENV, BUCKET_ENV, KMS_ENV = "CTGANLAB_ROLE_ARN", "CTGANLAB_BUCKET", "CTGANLAB_KMS_KEY_ARN"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")
CODE_DIR = Path(__file__).resolve().parent
# Each job gets a temp dir holding only these files: the SDK tars the WHOLE source_dir (no ignore list in
# FrameworkProcessor), so pointing it at CODE_DIR would upload any data/, .env, .git or venv sitting there.
TRAIN_FILES = ("train_ctgan.py", "schema.json", "requirements.txt", "constraints.txt")
GENERATE_FILES = ("generate_shard.py", "requirements.txt", "constraints.txt")
IGNORE_PATTERNS = [".env", ".git", "__pycache__", ".DS_Store", "venv", "data", "*.parquet"]  # belt and braces
REQUIREMENTS = "requirements.txt"
# Pinned: the floating tag 3.5-cpu moves with new releases. The SDK writes the container version as "v1.7".
SPARK_VERSION, SPARK_PY, SPARK_CONTAINER = "3.5", "py312", "1.7"  # image tag 3.5-cpu-py312-v1.7
PYTORCH_VERSION, PYTORCH_PY = "2.8.0", "py312"
PREPROCESS_INSTANCE, PREPROCESS_COUNT = "ml.m5.4xlarge", 2  # placeholders: size from a pilot run
TRAIN_INSTANCE, TRAIN_HOST_RAM_GB = "ml.g5.4xlarge", 64
GENERATE_INSTANCE = "ml.m5.4xlarge"  # CPU keeps chunks reproducible on the same instance type (generate_shard.py)
VOLUME_GB = {"preprocess": 200, "train": 100, "generate": 100}  # the default is 30 GB; Spark caches and spills to disk
MAX_SECONDS = {"preprocess": 4 * 3600, "train": 24 * 3600, "generate": 6 * 3600}
TRAIN_SOFT_STOP_SHARE = 0.9  # train_ctgan.py stops itself at this share of the cap, so the model still uploads
MAX_PARALLEL_SHARDS = 4  # CreateProcessingJob throttling and quotas
GENERATION_SEED_STRIDE = 1_000_000  # keep equal to generate_shard.SEED_STRIDE
DEFAULT_BASE_SEED, DEFAULT_CHUNK_ROWS = 7_001, 250_000  # the base seed differs from the training seed (42)
MODEL_DIR, OUTPUT_DIR = "/opt/ml/processing/model", "/opt/ml/processing/output"
METRICS = (  # match lines like "[metric] epoch=3 g_loss=-0.123456 d_loss=0.012345" (last batch of each epoch)
    configs.MetricDefinition(name="train:g_loss", regex=r"\[metric\] epoch=[0-9]+ g_loss=(-?[0-9.]+)"),
    configs.MetricDefinition(name="train:d_loss", regex=r"\[metric\] epoch=[0-9]+ g_loss=-?[0-9.]+ d_loss=(-?[0-9.]+)"),
)
# Hardening, off by default: enable the commented lines in the three jobs below, with real values.
#   NetworkConfig (sagemaker.core.network) / Networking (configs): SUBNETS need an S3 gateway endpoint.
#   VOLUME_KMS_KEY = "arn:aws:kms:<region>:<account>:key/<id>"; no volume key on ml.g5.
# Network isolation blocks the job-start pip install of requirements.txt: bake dependencies into an image.


class LaunchError(RuntimeError):
    """Bad configuration or a failed job; the message says what to do."""


@dataclass(frozen=True)
class Layout:
    bucket: str
    run_id: str

    def uri(self, area: str) -> str:
        """raw/ is shared by every run; staged/, model/ and synthetic/ are scoped by run_id."""
        return f"s3://{self.bucket}/raw/" if area == "raw" else f"s3://{self.bucket}/{area}/{self.run_id}/"


def say(line: str) -> None:
    sys.stdout.write(line + "\n")


def require_env(name: str) -> str:
    if not (value := os.environ.get(name, "").strip()):
        raise LaunchError(f"set the {name} environment variable")
    return value


@contextmanager
def staged_source(files: tuple[str, ...]) -> Iterator[str]:
    """A temp directory holding only the allowlisted files; pass it as source_dir."""
    with tempfile.TemporaryDirectory(prefix="ctganlab-src-") as directory:
        for name in files:
            shutil.copy2(CODE_DIR / name, directory)
        yield directory


def kms_args(kms_key: str | None) -> dict[str, str]:
    return {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": kms_key} if kms_key else {}


def pytorch_image(session: Session, instance_type: str) -> str:
    region = session.boto_region_name  # retrieve(framework, region, version, py_version, instance_type, ...)
    return image_uris.retrieve("pytorch", region, PYTORCH_VERSION, PYTORCH_PY, instance_type, image_scope="training")


def run_preprocess(session: Session, role: str, layout: Layout, sample_size: int | None, kms_key: str | None) -> None:
    config_key = f"staged/{layout.run_id}/schema.json"  # the Spark job reads its config from S3
    session.boto_session.client("s3").upload_file(
        str(CODE_DIR / "schema.json"), layout.bucket, config_key, ExtraArgs=kms_args(kms_key) or None
    )
    config_uri = f"s3://{layout.bucket}/{config_key}"
    host_budget_gb = TRAIN_HOST_RAM_GB * 0.5  # preprocess refuses a sample whose encoded matrix would not fit
    processor = PySparkProcessor(
        role=role,
        instance_type=PREPROCESS_INSTANCE,
        instance_count=PREPROCESS_COUNT,
        framework_version=SPARK_VERSION,
        py_version=SPARK_PY,
        container_version=SPARK_CONTAINER,
        volume_size_in_gb=VOLUME_GB["preprocess"],
        max_runtime_in_seconds=MAX_SECONDS["preprocess"],
        base_job_name="ctganlab-prep",
        sagemaker_session=session,
        output_kms_key=kms_key,
        # network_config=NetworkConfig(subnets=SUBNETS, security_group_ids=SECURITY_GROUPS),
        # volume_kms_key=VOLUME_KMS_KEY,
    )
    say(f"spark image: {processor.image_uri}")
    arguments = ["--input", layout.uri("raw"), "--output", layout.uri("staged"), "--config", config_uri]
    arguments += ["--host-budget-gb", str(host_budget_gb), "--image-uri", str(processor.image_uri)]
    if sample_size:
        arguments += ["--sample-size", str(sample_size)]
    processor.run(submit_app=str(CODE_DIR / "preprocess_spark.py"), arguments=arguments, wait=True, logs=True)


def require_profile(session: Session, layout: Layout) -> None:
    """profile.json is written last by the preprocess job: without it the staged data may be half-written."""
    key = f"staged/{layout.run_id}/profile.json"
    try:
        session.boto_session.client("s3").head_object(Bucket=layout.bucket, Key=key)
    except ClientError as error:
        raise LaunchError(
            f"s3://{layout.bucket}/{key} is missing: run --stage preprocess to completion first"
        ) from error


def completed_model_uri(job: Any) -> str:
    """The model location of a training job that finished as Completed; anything else is an error."""
    job.refresh()
    status = job.training_job_status
    uri = getattr(job.model_artifacts, "s3_model_artifacts", None)
    if status != "Completed" or not isinstance(uri, str) or not uri.startswith("s3://"):
        reason = job.failure_reason if isinstance(job.failure_reason, str) else "none given"
        raise LaunchError(f"training job ended as {status!r} with model artifact {uri!r} (failure reason: {reason})")
    return uri


def run_training(
    session: Session, role: str, layout: Layout, hyperparameters: dict[str, str], kms_key: str | None
) -> str:
    require_profile(session, layout)
    with staged_source(TRAIN_FILES) as source_dir:
        source = configs.SourceCode(
            source_dir=source_dir,
            entry_script="train_ctgan.py",
            requirements=REQUIREMENTS,
            ignore_patterns=IGNORE_PATTERNS,
        )
        trainer = ModelTrainer(
            training_image=pytorch_image(session, TRAIN_INSTANCE),
            role=role,
            sagemaker_session=session,
            base_job_name="ctganlab-train",
            source_code=source,
            compute=configs.Compute(
                instance_type=TRAIN_INSTANCE, instance_count=1, volume_size_in_gb=VOLUME_GB["train"]
            ),  # volume_kms_key_id=...: not on ml.g5
            stopping_condition=configs.StoppingCondition(max_runtime_in_seconds=MAX_SECONDS["train"]),
            output_data_config=configs.OutputDataConfig(s3_output_path=layout.uri("model"), kms_key_id=kms_key),
            # networking=Networking(subnets=SUBNETS, security_group_ids=SECURITY_GROUPS,
            #                       enable_network_isolation=False),
            hyperparameters=hyperparameters,
            input_data_config=[
                configs.InputData(channel_name="train", data_source=layout.uri("staged") + "train_sample/")
            ],
        ).with_metric_definitions(list(METRICS))
        trainer.train(wait=True, logs=True)  # the source dir is uploaded here, before the temp dir goes away
    model_uri = completed_model_uri(trainer.latest_training_job)  # s3://.../model.tar.gz
    session.boto_session.client("s3").put_object(
        Bucket=layout.bucket, Key=f"model/{layout.run_id}/model_uri.txt", Body=model_uri.encode(), **kms_args(kms_key)
    )
    say(f"model_uri: {model_uri}\n(also saved to s3://{layout.bucket}/model/{layout.run_id}/model_uri.txt)")
    return model_uri


def run_shard(
    role: str,
    layout: Layout,
    model_uri: str,
    source_dir: str,
    kms_key: str | None,
    *,
    index: int,
    args: argparse.Namespace,
) -> None:
    session = Session(boto_session=boto3.Session(), default_bucket=layout.bucket)  # one per thread (not thread-safe)
    model_input = ProcessingS3Input(
        s3_uri=model_uri, local_path=MODEL_DIR, s3_data_type="S3Prefix", s3_input_mode="File"
    )
    output = ProcessingS3Output(s3_uri=layout.uri("synthetic"), local_path=OUTPUT_DIR, s3_upload_mode="EndOfJob")
    FrameworkProcessor(
        image_uri=pytorch_image(session, GENERATE_INSTANCE),
        role=role,
        instance_type=GENERATE_INSTANCE,
        instance_count=1,
        volume_size_in_gb=VOLUME_GB["generate"],
        code_location=layout.uri("staged") + "code",
        max_runtime_in_seconds=MAX_SECONDS["generate"],
        base_job_name="ctganlab-gen",
        sagemaker_session=session,
        output_kms_key=kms_key,
        # network_config=NetworkConfig(subnets=SUBNETS, security_group_ids=SECURITY_GROUPS),
        # volume_kms_key=VOLUME_KMS_KEY,
    ).run(
        code="generate_shard.py",
        source_dir=source_dir,
        requirements=REQUIREMENTS,
        inputs=[ProcessingInput(input_name="model", s3_input=model_input)],
        outputs=[ProcessingOutput(output_name="synthetic", s3_output=output)],
        arguments=[
            "--shard-index",
            str(index),
            "--num-shards",
            str(args.num_shards),
            "--total-rows",
            str(args.total_rows),
            "--base-seed",
            str(args.base_seed),
            "--chunk-rows",
            str(args.chunk_rows),
        ],
        logs=False,
    )


def evaluate_before_publish(schema_path: Path, layout: Layout) -> None:
    """Gate: compare synthetic rows with validation/holdout; thresholds are placeholders (see evaluate_synthetic.py)."""
    staged = layout.uri("staged")
    result = evaluate_synthetic.evaluate(
        json.loads(schema_path.read_text()),
        synthetic=layout.uri("synthetic"),
        validation=staged + "validation/",
        train_sample=staged + "train_sample/",
        holdout=staged + "holdout/",
    )
    say(f"evaluation: {result['metrics']}")
    if result["failures"]:
        raise LaunchError("evaluation failed, not publishing: " + "; ".join(result["failures"]))


def run_generation(role: str, layout: Layout, model_uri: str, args: argparse.Namespace, kms_key: str | None) -> None:
    """One processing job per shard (at most MAX_PARALLEL_SHARDS at a time); evaluate; then merge the manifests."""
    store = open_store(layout.uri("synthetic"), kms_key)
    if SUCCESS_NAME in store.listing():
        raise LaunchError(
            f"{layout.uri('synthetic')}{SUCCESS_NAME} exists: this run is already published and its files must not "
            "change. Use a new --run-id (or delete the published prefix yourself if you mean to replace it)."
        )
    shards = args.only_shards if args.only_shards else list(range(args.num_shards))
    with (
        staged_source(GENERATE_FILES) as source_dir,
        ThreadPoolExecutor(max_workers=min(len(shards), MAX_PARALLEL_SHARDS)) as pool,
    ):
        jobs = {
            i: pool.submit(run_shard, role, layout, model_uri, source_dir, kms_key, index=i, args=args) for i in shards
        }
    failed = [i for i, job in jobs.items() if job.exception()]
    if failed:
        detail = "; ".join(f"shard {i}: {jobs[i].exception()!r}" for i in failed)
        raise LaunchError(
            f"generation failed ({detail}). Re-run only these: --stage generate --only-shards "
            f"{' '.join(map(str, failed))} with the same --run-id, --base-seed and --chunk-rows"
        )
    schema_path = CODE_DIR / "schema.json"
    if not args.skip_evaluate:
        evaluate_before_publish(schema_path, layout)
    lineage = {
        "run_id": layout.run_id,
        "model_uri": model_uri,
        "launcher_schema_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
        "base_seed": args.base_seed,
        "chunk_rows_requested": args.chunk_rows,
    }
    publish(store, args.total_rows, args.num_shards, verify_checksums=True, lineage=lineage)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all", "preprocess", "train", "generate"], default="all")
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("run-%Y%m%dt%H%M%Sz"))
    parser.add_argument("--sample-size", type=int, default=None, help="training rows; default is schema.json")
    parser.add_argument("--epochs", type=int, default=300, help="ignored when --target-steps is set")
    parser.add_argument(
        "--target-steps", type=int, default=0, help="step budget: epochs = ceil(steps / steps per epoch)"
    )
    parser.add_argument(
        "--log-frequency", choices=["true", "false"], default="true", help="ctgan log_frequency, recorded"
    )
    parser.add_argument("--total-rows", type=int, default=0, help="synthetic rows to generate (generate stage)")
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--only-shards", type=int, nargs="+", default=None, help="generate just these shard indices")
    parser.add_argument(
        "--base-seed", type=int, default=DEFAULT_BASE_SEED, help="generation seed (not the training seed)"
    )
    parser.add_argument(
        "--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS, help="upper bound; lowered for wide models"
    )
    parser.add_argument("--skip-evaluate", action="store_true", help="publish without the evaluation gate")
    parser.add_argument("--model-uri", default=None, help="model.tar.gz URI; needed for --stage generate")
    parser.add_argument("--dry-run", action="store_true", help="log the plan and exit; no AWS calls")
    args = parser.parse_args(argv)
    if not RUN_ID_RE.match(args.run_id):
        parser.error("--run-id must be 3-64 characters: letters, digits, '-' or '_'")
    if args.num_shards < 1 or (args.stage in {"all", "generate"} and args.total_rows < 1):
        parser.error("--num-shards must be positive and generation needs --total-rows")
    if args.only_shards and not all(0 <= i < args.num_shards for i in args.only_shards):
        parser.error("--only-shards indices must be in 0..num-shards-1")
    if args.chunk_rows < 1 or args.base_seed < 0 or args.base_seed + args.num_shards * GENERATION_SEED_STRIDE >= 2**32:
        parser.error("--chunk-rows must be positive and --base-seed + num-shards * 1,000,000 below 2**32")
    if args.stage == "generate" and not args.model_uri:
        parser.error("--stage generate needs --model-uri")
    return args


def training_hyperparameters(args: argparse.Namespace) -> dict[str, str]:
    soft_stop_minutes = MAX_SECONDS["train"] * TRAIN_SOFT_STOP_SHARE / 60
    values = {
        "epochs": args.epochs,
        "target_steps": args.target_steps,
        "enable_gpu": "true",
        "log_frequency": args.log_frequency,
        "max_minutes": soft_stop_minutes,
        "checkpoint_every": 10,
        "host_budget_gb": TRAIN_HOST_RAM_GB * 0.5,
    }
    return {key: str(value) for key, value in values.items()}


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    layout = Layout(require_env(BUCKET_ENV), args.run_id)
    role = require_env(ROLE_ENV)
    kms_key = os.environ.get(KMS_ENV, "").strip() or None
    if args.dry_run:
        plan = " -> ".join(layout.uri(area) for area in ("raw", "staged", "model", "synthetic"))
        say(f"dry run, stage {args.stage}, {args.epochs} epochs, target steps {args.target_steps}: {plan}")
        say(f"training hyperparameters: {training_hyperparameters(args)}; kms key set: {kms_key is not None}")
        return

    # default_bucket makes SDK-uploaded code land in our bucket, not in sagemaker-<region>-<account>
    session, model_uri = Session(boto_session=boto3.Session(), default_bucket=layout.bucket), args.model_uri
    if args.stage in {"all", "preprocess"}:
        run_preprocess(session, role, layout, args.sample_size, kms_key)
    if args.stage in {"all", "train"}:
        model_uri = run_training(session, role, layout, training_hyperparameters(args), kms_key)
    if args.stage in {"all", "generate"}:
        run_generation(role, layout, model_uri, args, kms_key)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (LaunchError, PublishError) as error:
        sys.exit(f"launch_sagemaker failed: {error}")
    except (ClientError, BotoCoreError) as error:
        sys.exit(f"launch_sagemaker failed: AWS error: {error}")
