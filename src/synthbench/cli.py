"""synthbench command line.

synthbench run --config configs/benchmark.yaml [--set data.max_rows=5000]
synthbench generate --model-dir runs/<id>/generators/diffusion --rows 1000 --label 1 --out synth.csv
synthbench serve --model-dir runs/<id>/generators/diffusion --port 8080
synthbench validate-config configs/benchmark.yaml
synthbench sagemaker {prepare,train,tune,register} ... [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from synthbench import generators
from synthbench.config import load_config
from synthbench.exceptions import SynthBenchError
from synthbench.logging_config import configure_logging

logger = logging.getLogger("synthbench")

EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level, args.log_format)
    try:
        args.handler(args)
    except SynthBenchError as err:
        logger.error(str(err))
        return EXIT_ERROR
    return EXIT_OK


# ---------------------------------------------------------------------------------------------- commands
def cmd_run(args: argparse.Namespace) -> None:
    from synthbench.pipeline import run_benchmark

    config = load_config(args.config, _overrides(args.set))
    result = run_benchmark(config)
    sys.stdout.write((result.run_dir / "report.md").read_text())
    logger.info("run complete", extra={"run_dir": str(result.run_dir), "ranking": result.ranking})


def cmd_validate_config(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    unknown = [m.name for m in config.models if m.name not in generators.available()]
    if unknown:
        raise SynthBenchError(f"unknown generators in config: {unknown}; available: {generators.available()}")
    for model in config.enabled_models:  # instantiating validates every hyperparameter
        generators.create(model.name, _schema(), config.seed, **model.params)
    sys.stdout.write(f"ok: {args.config} (fingerprint {config.fingerprint()})\n")


def cmd_generate(args: argparse.Namespace) -> None:
    gen = generators.load(args.model_dir)
    frame = gen.sample(args.rows) if args.label is None else gen.sample_conditional(args.label, args.rows)
    frame.to_csv(args.out, index=False)
    logger.info("wrote synthetic rows", extra={"rows": len(frame), "path": str(args.out)})


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from synthbench.serving import ServiceSettings, create_app

    settings = ServiceSettings.from_env()
    if args.model_dir is not None:
        settings = ServiceSettings(
            args.model_dir,
            settings.max_rows_per_request,
            settings.sample_batch_size,
            settings.log_level,
            settings.log_format,
        )
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None, access_log=False)


def cmd_plot(args: argparse.Namespace) -> None:
    from synthbench.plots import render

    logger.info("wrote figure", extra={"path": str(render(args.run_dir))})


def cmd_sm_prepare(args: argparse.Namespace) -> None:
    from synthbench.pipeline import load_split

    config = load_config(args.config, _overrides(args.set))
    data = load_split(config)
    args.split_dir.mkdir(parents=True, exist_ok=True)
    data.train.to_csv(args.split_dir / "train.csv", index=False)
    data.holdout.to_csv(args.split_dir / "holdout.csv", index=False)
    logger.info(
        "wrote split", extra={"dir": str(args.split_dir), "train": len(data.train), "holdout": len(data.holdout)}
    )
    if not args.dry_run:
        from synthbench.aws.submit import upload_split

        upload_split(args.split_dir, _aws(args))


def cmd_sm_train(args: argparse.Namespace) -> None:
    from synthbench.aws.jobs import channels, checkpoint_uri, estimator_spec, training_job_name

    aws, params = _aws(args), json.loads(args.params)
    generators.create(args.model, _schema(), **params)  # fail locally before paying for an instance
    job_name = training_job_name(args.model, datetime.now(UTC))
    if args.dry_run:
        spec = estimator_spec(args.model, aws, params, checkpoint_s3_uri=checkpoint_uri(aws, job_name))
        _dump({"job_name": job_name, "estimator": spec, "inputs": channels(aws)})
        return
    from synthbench.aws.submit import train

    submitted = train(args.model, aws, params, args.wait, job_name=job_name)
    logger.info("training job submitted", extra={"job": submitted})


def cmd_sm_tune(args: argparse.Namespace) -> None:
    from synthbench.aws.jobs import SEARCH_SPACES, estimator_spec, tuner_spec

    aws = _aws(args)
    spec = {
        "estimator": estimator_spec(args.model, aws),
        "tuner": tuner_spec(args.model, aws, args.max_jobs, args.parallel),
    }
    if args.dry_run:
        _dump({**spec, "search_space": SEARCH_SPACES[args.model]})
        return
    from synthbench.aws.submit import tune

    logger.info("tuning job submitted", extra={"job": tune(args.model, aws, args.max_jobs, args.parallel, args.wait)})


def cmd_sm_register(args: argparse.Namespace) -> None:
    from synthbench.aws.jobs import endpoint_spec, registry_spec

    aws = _aws(args)
    metrics = json.loads(args.metrics.read_text()) if args.metrics else None
    numeric = {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, int | float)}
    if args.dry_run:
        _dump(
            {
                "model_data": args.model_data,
                "image_uri": args.image_uri,
                "registry": registry_spec(args.model, aws, numeric),
                "endpoint": endpoint_spec(args.model, args.mode) if args.deploy else None,
            }
        )
        return
    from synthbench.aws.submit import register_and_deploy

    result = register_and_deploy(
        args.model,
        aws,
        model_data=args.model_data,
        image_uri=args.image_uri,
        mode=args.mode,
        metrics=numeric,
        deploy=args.deploy,
    )
    logger.info("registered", extra=result)


# ---------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synthbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log-level", default=os.environ.get("SYNTHBENCH_LOG_LEVEL", "INFO"))
    parser.add_argument(
        "--log-format", choices=["text", "json"], default=os.environ.get("SYNTHBENCH_LOG_FORMAT", "text")
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a benchmark from a YAML config")
    run.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    run.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. data.max_rows=5000"
    )
    run.set_defaults(handler=cmd_run)

    val = sub.add_parser("validate-config", help="validate a config and every generator's hyperparameters")
    val.add_argument("config", type=Path)
    val.set_defaults(handler=cmd_validate_config)

    gen = sub.add_parser("generate", help="sample rows from a saved generator")
    gen.add_argument("--model-dir", type=Path, required=True)
    gen.add_argument("--rows", type=int, required=True)
    gen.add_argument("--label", default=None, help="generate only rows with this target value")
    gen.add_argument("--out", type=Path, required=True)
    gen.set_defaults(handler=cmd_generate)

    srv = sub.add_parser("serve", help="serve a saved generator over HTTP (SageMaker-compatible)")
    srv.add_argument("--model-dir", type=Path, default=None, help="defaults to $SYNTHBENCH_MODEL_DIR")
    srv.add_argument("--host", default="0.0.0.0")  # noqa: S104 - containers must bind all interfaces
    srv.add_argument("--port", type=int, default=8080)
    srv.set_defaults(handler=cmd_serve)

    plot = sub.add_parser("plot", help="render the score chart for a run directory")
    plot.add_argument("run_dir", type=Path)
    plot.set_defaults(handler=cmd_plot)

    _add_sagemaker(sub)
    return parser


def _add_sagemaker(sub: Any) -> None:
    sm = sub.add_parser("sagemaker", help="SageMaker jobs (add --dry-run to print specs without AWS calls)")
    sm_sub = sm.add_subparsers(dest="sm_command", required=True)
    aws = argparse.ArgumentParser(add_help=False)
    aws.add_argument("--bucket", required=True)
    aws.add_argument("--role", required=True, help="SageMaker execution role ARN")
    aws.add_argument("--on-demand", action="store_true", help="disable Managed Spot training")
    aws.add_argument("--dry-run", action="store_true")
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--model", required=True, choices=generators.available())

    prep = sm_sub.add_parser("prepare", parents=[aws], help="write the train/holdout split and upload it to S3")
    prep.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    prep.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    prep.add_argument("--split-dir", type=Path, default=Path("data/split"))
    prep.set_defaults(handler=cmd_sm_prepare)

    train = sm_sub.add_parser("train", parents=[aws, model], help="launch one training job")
    train.add_argument("--params", default="{}", help="JSON hyperparameters, e.g. '{\"epochs\": 300}'")
    train.add_argument("--wait", action="store_true")
    train.set_defaults(handler=cmd_sm_train)

    tune = sm_sub.add_parser("tune", parents=[aws, model], help="launch Bayesian hyperparameter tuning")
    tune.add_argument("--max-jobs", type=int, default=20)
    tune.add_argument("--parallel", type=int, default=4)
    tune.add_argument("--wait", action="store_true")
    tune.set_defaults(handler=cmd_sm_tune)

    reg = sm_sub.add_parser("register", parents=[aws, model], help="register a trained model; optionally deploy it")
    reg.add_argument("--model-data", required=True, help="s3://.../model.tar.gz from a training job")
    reg.add_argument("--image-uri", required=True, help="serving image in ECR (built from docker/Dockerfile)")
    reg.add_argument("--metrics", type=Path, default=None, help="metrics.json to attach to the model package")
    reg.add_argument("--deploy", action="store_true")
    reg.add_argument("--mode", choices=["realtime", "serverless"], default="serverless")
    reg.set_defaults(handler=cmd_sm_register)


# ---------------------------------------------------------------------------------------------- helpers
def _overrides(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SynthBenchError(f"--set expects KEY=VALUE, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def _aws(args: argparse.Namespace) -> Any:
    from synthbench.aws.jobs import AwsSettings

    try:
        return AwsSettings(bucket=args.bucket, role=args.role, use_spot=not args.on_demand)
    except ValueError as err:
        raise SynthBenchError(f"invalid AWS settings: {err}") from err


def _schema() -> Any:
    from synthbench.data import DEFAULT_SCHEMA

    return DEFAULT_SCHEMA


def _dump(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, default=str) + "\n")


if __name__ == "__main__":
    sys.exit(main())
