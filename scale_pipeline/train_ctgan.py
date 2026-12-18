"""CTGAN training in SageMaker script mode (also runs locally).

Reads the train channel (SM_CHANNEL_TRAIN, or --train-dir), checks that the encoded width fits in host
memory, trains CTGAN, prints one metric line per epoch and saves ctgan.pt, schema.json and
train_meta.json to SM_MODEL_DIR (or --model-dir).
Hyperparameters arrive as `--name value` (SageMaker emits underscores; hyphenated flags also work).

Training is bounded and interruptible: --target_steps picks the epoch count from a step budget,
--max_minutes stops cleanly at an epoch boundary, --checkpoint_every writes a usable generator
(not a resumable training state) every N epochs, and SIGTERM (SageMaker stop or runtime cap) writes one
before exiting with status 0, so a stopped job still uploads a model. train_meta.json says "partial".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import resource
import shutil
import signal
import sys
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN

LOG = logging.getLogger("train_ctgan")

TRAIN_CHANNEL_ENV = "SM_CHANNEL_TRAIN"
MODEL_DIR_ENV = "SM_MODEL_DIR"
MODEL_FILE = "ctgan.pt"
SCHEMA_FILE = "schema.json"
META_FILE = "train_meta.json"
METRIC_PREFIX = "[metric]"  # line: [metric] epoch=3 g_loss=-0.123456 d_loss=0.012345 (last batch of the epoch)
REPORT_PREFIX = "[report]"
PLAN_PREFIX = "[plan]"
BYTES_PER_FLOAT64 = 8
BYTES_PER_FLOAT32 = 4
MB = 1024 * 1024
CONTINUOUS_WIDTH = 11  # upper bound for one continuous column in rdt's encoding: 1 value + up to 10 modes
TRANSFORM_PEAK_FACTOR = 2  # ctgan's transform() peaks at about 1.4-1.8x the encoded matrix
DEFAULT_BUDGET_SHARE = 0.5  # share of physical RAM the encoded matrix may use when no budget is given
TRACKED_PACKAGES = ("ctgan", "rdt", "scikit-learn", "pandas", "numpy", "torch")


class TrainError(RuntimeError):
    """Bad inputs or environment; the message says what to fix."""


class TrainingStopped(Exception):  # noqa: N818 (a control-flow signal, not an error)
    """The time budget ended, or SIGTERM arrived; a snapshot was written first."""


def emit(line: str) -> None:
    """The only stdout writer: SageMaker metric regexes and the local test read these lines."""
    print(line, flush=True)  # noqa: T201


def str_to_bool(value: str) -> bool:
    if value.lower() not in {"1", "true", "yes", "0", "false", "no"}:
        raise argparse.ArgumentTypeError(f"not a boolean: {value}")
    return value.lower() in {"1", "true", "yes"}


def dims(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split(","))


# name -> (argparse type, default); the names are ctgan.CTGAN keyword arguments
CTGAN_HYPERPARAMETERS: dict[str, tuple[Any, Any]] = {
    "epochs": (int, 300),
    "batch_size": (int, 500),
    "pac": (int, 10),
    "embedding_dim": (int, 128),
    "generator_dim": (dims, (256, 256)),
    "discriminator_dim": (dims, (256, 256)),
    "log_frequency": (str_to_bool, True),
    "enable_gpu": (str_to_bool, True),
}
# run controls, not CTGAN arguments; 0 turns target_steps / checkpoint_every / max_minutes / host_budget_gb off
RUN_CONTROLS: dict[str, tuple[Any, Any]] = {
    "seed": (int, 42),
    "target_steps": (int, 0),
    "checkpoint_every": (int, 10),
    "max_minutes": (float, 0.0),
    "host_budget_gb": (float, 0.0),
}


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default=None, help="local fallback for SM_CHANNEL_TRAIN")
    parser.add_argument("--model-dir", default=None, help="local fallback for SM_MODEL_DIR")
    parser.add_argument("--schema", default=str(Path(__file__).with_name(SCHEMA_FILE)))
    for name, (kind, default) in {**CTGAN_HYPERPARAMETERS, **RUN_CONTROLS}.items():
        flags = sorted({f"--{name}", f"--{name.replace('_', '-')}"})
        parser.add_argument(*flags, dest=name, type=kind, default=default)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        LOG.warning("ignoring unknown arguments: %s", unknown)
    return args


def resolve_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    train_dir = os.environ.get(TRAIN_CHANNEL_ENV) or args.train_dir
    model_dir = os.environ.get(MODEL_DIR_ENV) or args.model_dir
    if not train_dir or not model_dir:
        raise TrainError(f"set {TRAIN_CHANNEL_ENV}/{MODEL_DIR_ENV} (SageMaker) or --train-dir/--model-dir (local)")
    return Path(train_dir), Path(model_dir)


class EpochLoggingCTGAN(CTGAN):
    """CTGAN that prints a metric line, then calls on_epoch, the moment ctgan records an epoch's losses."""

    @property
    def loss_values(self) -> pd.DataFrame | None:
        return self.__dict__.get("_loss_values")

    @loss_values.setter
    def loss_values(self, frame: pd.DataFrame | None) -> None:
        self.__dict__["_loss_values"] = frame
        if frame is not None and len(frame) > 0:
            last = frame.iloc[-1]
            emit(
                f"{METRIC_PREFIX} epoch={int(last['Epoch'])} g_loss={last['Generator Loss']:.6f} "
                f"d_loss={last['Discriminator Loss']:.6f}"
            )
            hook = self.__dict__.get("on_epoch")
            if hook is not None:
                hook(len(frame))  # may raise TrainingStopped


@contextmanager
def plain_ctgan(model: EpochLoggingCTGAN):
    """Present the model as a plain ctgan.CTGAN while it is pickled, so ctgan.pt does not reference this script."""
    losses = model.__dict__.pop("_loss_values", None)
    hook = model.__dict__.pop("on_epoch", None)
    model.__class__ = CTGAN
    model.__dict__["loss_values"] = losses
    try:
        yield model
    finally:
        model.__dict__.pop("loss_values", None)
        model.__class__ = EpochLoggingCTGAN
        model.__dict__["_loss_values"] = losses
        if hook is not None:
            model.__dict__["on_epoch"] = hook


def load_schema(path: str) -> dict[str, Any]:
    try:
        schema = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise TrainError(f"cannot read schema {path}: {exc!r}") from exc
    if not {"discrete_columns", "continuous_columns"} <= schema.keys():
        raise TrainError(f"schema {path} needs discrete_columns and continuous_columns")
    return schema


def load_training_frame(train_dir: Path, schema: dict[str, Any]) -> pd.DataFrame:
    columns = list(schema["discrete_columns"]) + list(schema["continuous_columns"])
    try:
        frame = pd.read_parquet(train_dir, columns=columns)
    except (OSError, ValueError, KeyError) as exc:
        raise TrainError(f"cannot read training Parquet from {train_dir}: {exc!r}") from exc
    if frame.empty or frame.isna().any().any():
        raise TrainError(f"{train_dir} has no rows or has nulls (ctgan rejects nulls); run the preprocess step first")
    return frame


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def physical_ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def plan_training(frame: pd.DataFrame, schema: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Pre-flight, before fit(): estimate the encoded width and host memory, fix the epoch count, refuse if too big."""
    rows = len(frame)
    categories = {name: int(frame[name].nunique()) for name in schema["discrete_columns"]}
    width = sum(categories.values()) + CONTINUOUS_WIDTH * len(schema["continuous_columns"])
    host_gb = rows * width * BYTES_PER_FLOAT64 * TRANSFORM_PEAK_FACTOR / 1e9
    steps_per_epoch = max(rows // args.batch_size, 1)
    epochs = math.ceil(args.target_steps / steps_per_epoch) if args.target_steps else args.epochs
    ram = physical_ram_gb()
    budget = args.host_budget_gb or (round(ram * DEFAULT_BUDGET_SHARE, 1) if ram else 0.0)
    first_layer_mb = (width + sum(categories.values())) * args.pac * args.discriminator_dim[0] * BYTES_PER_FLOAT32 / MB
    plan = {
        "rows": rows,
        "est_encoded_width": width,
        "categories": categories,
        "est_host_gb": round(host_gb, 2),
        "host_budget_gb": budget,
        "est_discriminator_first_layer_mb": round(first_layer_mb, 1),
        "steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "total_steps": epochs * steps_per_epoch,
    }
    shown = {key: value for key, value in plan.items() if key != "categories"}
    emit(f"{PLAN_PREFIX} " + " ".join(f"{key}={value}" for key, value in shown.items()))
    if budget and host_gb > budget:
        raise TrainError(
            f"estimated encoded width {width} x {rows} rows needs about {host_gb:.1f} GB of host memory, over the "
            f"{budget} GB budget; lower sample_size, raise min_category_count or cap categories in preprocessing. "
            f"Distinct values per discrete column: {categories}"
        )
    return plan


def installed_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def peak_rss_mb(who: int) -> float:
    peak = resource.getrusage(who).ru_maxrss  # bytes on macOS, KiB on Linux
    return round(peak / MB if sys.platform == "darwin" else peak / 1024, 1)


def report(model: CTGAN, rows: int, seconds: float, *, using_gpu: bool) -> dict[str, Any]:
    width = int(model._transformer.output_dimensions)  # private attribute: ctgan has no public accessor
    stats = {
        "train_rows": rows,
        "encoded_width": width,
        "est_encoded_matrix_mb": round(rows * width * BYTES_PER_FLOAT64 / MB, 1),
        "peak_rss_mb": peak_rss_mb(resource.RUSAGE_SELF),
        "peak_worker_rss_mb": peak_rss_mb(resource.RUSAGE_CHILDREN),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / MB, 1) if using_gpu else None,
        "train_seconds": round(seconds, 1),
    }
    emit(f"{REPORT_PREFIX} " + " ".join(f"{key}={value}" for key, value in stats.items()))
    return stats


class Checkpointer:
    """Writes ctgan.pt, schema.json and train_meta.json (each through a temp file and a rename).

    Used for the periodic snapshots, the time budget, SIGTERM and the final save. A snapshot is a usable
    generator, not a resumable training state: ctgan cannot resume.
    """

    def __init__(self, model_dir: Path, schema_path: str, base_meta: dict[str, Any], args: argparse.Namespace) -> None:
        self.model_dir, self.schema_path, self.base_meta = model_dir, schema_path, base_meta
        self.every, self.total_epochs = args.checkpoint_every, args.epochs
        self.max_seconds = args.max_minutes * 60
        self.started = time.monotonic()
        self.busy = False
        self.stop_after_save = False
        self.saved = False

    def write(
        self, model: EpochLoggingCTGAN, *, partial: bool, epochs_done: int, stats: dict[str, Any] | None = None
    ) -> None:
        if self.busy:
            return
        self.busy = True
        try:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.model_dir / f"{MODEL_FILE}.tmp"
            with plain_ctgan(model) as plain:
                plain.save(str(temporary))
            temporary.replace(self.model_dir / MODEL_FILE)
            shutil.copyfile(self.schema_path, self.model_dir / SCHEMA_FILE)
            meta = {**self.base_meta, "partial": partial, "epochs_completed": epochs_done}
            meta["encoded_width"] = int(model._transformer.output_dimensions)
            meta |= stats or {}
            meta_tmp = self.model_dir / f"{META_FILE}.tmp"
            meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
            meta_tmp.replace(self.model_dir / META_FILE)
            self.saved = True
        finally:
            self.busy = False

    def after_epoch(self, model: EpochLoggingCTGAN, epochs_done: int) -> None:
        over_time = bool(self.max_seconds) and time.monotonic() - self.started >= self.max_seconds
        periodic = bool(self.every) and epochs_done % self.every == 0 and epochs_done < self.total_epochs
        if periodic or over_time or self.stop_after_save:
            self.write(model, partial=True, epochs_done=epochs_done)
        if over_time or self.stop_after_save:
            raise TrainingStopped("time budget reached" if over_time else "SIGTERM")

    def on_sigterm(self, model: EpochLoggingCTGAN) -> None:
        if self.busy:  # a snapshot is being written: let it finish, after_epoch() then stops training
            self.stop_after_save = True
            return
        if getattr(model, "_generator", None) is None:
            raise TrainingStopped("SIGTERM before the first training step; nothing to save")
        losses = model.loss_values
        self.write(model, partial=True, epochs_done=0 if losses is None else len(losses))
        raise TrainingStopped("SIGTERM")


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    train_dir, model_dir = resolve_dirs(args)
    schema = load_schema(args.schema)
    frame = load_training_frame(train_dir, schema)
    plan = plan_training(frame, schema, args)
    args.epochs = plan["epochs"]

    seed_everything(args.seed)
    model = EpochLoggingCTGAN(**{name: getattr(args, name) for name in CTGAN_HYPERPARAMETERS}, verbose=False)
    model.set_random_state(int(args.seed))
    hyperparameters = {key: value for key, value in vars(args).items() if key not in {"train_dir", "model_dir"}}
    base_meta = {
        "hyperparameters": hyperparameters,
        "plan": plan,
        "versions": installed_versions(),
        "schema_sha256": hashlib.sha256(Path(args.schema).read_bytes()).hexdigest(),
    }
    checkpointer = Checkpointer(model_dir, args.schema, base_meta, args)
    model.__dict__["on_epoch"] = lambda epochs_done: checkpointer.after_epoch(model, epochs_done)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: checkpointer.on_sigterm(model))

    started = time.monotonic()
    stopped = None
    try:
        model.fit(frame, list(schema["discrete_columns"]))
    except TrainingStopped as stop:
        stopped = str(stop)
    seconds = time.monotonic() - started
    if stopped and not checkpointer.saved:
        sys.exit(f"train_ctgan stopped ({stopped}) before any model was saved")

    using_gpu = str(model._device).startswith("cuda")
    stats = report(model, len(frame), seconds, using_gpu=using_gpu)
    if stopped:
        emit(f"{REPORT_PREFIX} stopped_early=True reason={stopped!r} (snapshot already saved, partial=true)")
        return
    checkpointer.write(model, partial=False, epochs_done=args.epochs, stats=stats)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except TrainError as error:
        sys.exit(f"train_ctgan failed: {error}")
