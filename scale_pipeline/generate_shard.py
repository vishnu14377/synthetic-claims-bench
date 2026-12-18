"""Generate one shard of synthetic rows from a trained CTGAN model.

Runs as a SageMaker Processing script (model under /opt/ml/processing/model, output under
/opt/ml/processing/output) or locally. Writes part-<shard>-<chunk>.parquet files and, last,
shard-<shard>.manifest.json (row count, seeds, chunk_rows, file names, sizes, sha256 checksums).
A shard reproduces byte for byte on CPU only with the same model, base seed AND chunk rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import tarfile
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd
from ctgan import CTGAN

LOG = logging.getLogger("generate_shard")

DEFAULT_MODEL_DIR = "/opt/ml/processing/model"
DEFAULT_OUTPUT_DIR = "/opt/ml/processing/output"
MODEL_FILE = "ctgan.pt"
SCHEMA_FILE = "schema.json"
META_FILE = "train_meta.json"
TARBALL = "model.tar.gz"  # what a SageMaker training job leaves in S3
DEFAULT_CHUNK_ROWS = 250_000
DEFAULT_CHUNK_MEMORY_GB = 16.0  # a quarter of the 64 GB on ml.m5.4xlarge
SAMPLE_COPIES = 3  # ctgan.sample() keeps float32 batches, their concatenation and the inverse transform's input
BYTES_PER_FLOAT32 = 4
# same list as train_ctgan.py; a pickled model is only safe to load under the versions it was trained with
TRACKED_PACKAGES = ("ctgan", "rdt", "scikit-learn", "pandas", "numpy", "torch")
WARN_ONLY_PACKAGES = ("torch",)  # CPU and CUDA builds differ by design; the model is moved to CPU before pickling
SEED_STRIDE = 1_000_000  # chunk seeds are base_seed + shard_index * SEED_STRIDE + chunk_index
HASH_BLOCK_BYTES = 1024 * 1024
PARQUET_CODEC = "snappy"


class GenerateError(RuntimeError):
    """Bad arguments or inputs; the message says what to fix."""


def shard_rows(total_rows: int, num_shards: int, shard_index: int) -> int:
    """Split total_rows over shards; the first (total % num_shards) shards take one extra row."""
    return total_rows // num_shards + (1 if shard_index < total_rows % num_shards else 0)


def chunk_sizes(rows: int, chunk_rows: int) -> list[int]:
    return [min(chunk_rows, rows - start) for start in range(0, rows, chunk_rows)]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_model(model_dir: Path, scratch: Path) -> Path:
    """Return the directory holding ctgan.pt, unpacking model.tar.gz first if that is what we got."""
    if (model_dir / MODEL_FILE).is_file():
        return model_dir
    tarball = model_dir / TARBALL
    if not tarball.is_file():
        raise GenerateError(f"found neither {MODEL_FILE} nor {TARBALL} in {model_dir}")
    with tarfile.open(tarball) as archive:
        archive.extractall(scratch, filter="data")  # "data" filter refuses paths outside scratch
    if not (scratch / MODEL_FILE).is_file():
        raise GenerateError(f"{TARBALL} does not contain {MODEL_FILE}")
    return scratch


def installed_versions() -> dict[str, str]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def major_minor(version: str) -> str:
    return ".".join(version.split("+", maxsplit=1)[0].split(".")[:2])


def check_versions(trained: dict[str, str] | None, allow_mismatch: bool) -> None:
    """Abort when ctgan, rdt, scikit-learn, pandas or numpy differ (major.minor) from training; warn for torch."""
    if not trained:
        LOG.warning("train_meta.json has no library versions; cannot compare them with this container")
        return
    installed = installed_versions()
    for name in TRACKED_PACKAGES:
        if name not in trained or major_minor(trained[name]) == major_minor(installed[name]):
            continue
        message = f"{name}: trained with {trained[name]}, installed {installed[name]}"
        if name in WARN_ONLY_PACKAGES or allow_mismatch:
            LOG.warning("version mismatch (continuing): %s", message)
        else:
            raise GenerateError(f"library version mismatch, {message}; pin both containers to the same versions")


def read_train_meta(model_root: Path) -> tuple[dict[str, Any], str | None]:
    """train_meta.json from the model directory (and its sha256), or ({}, None) when it is absent."""
    path = model_root / META_FILE
    if not path.is_file():
        return {}, None
    return json.loads(path.read_text()), sha256_of(path)


def effective_chunk_rows(requested: int, encoded_width: int | None, budget_gb: float) -> int:
    """Cap chunk rows so one chunk (rows x encoded width x float32 x copies) fits the memory budget."""
    if not encoded_width:
        return requested
    return max(1, min(requested, int(budget_gb * 1e9 // (encoded_width * BYTES_PER_FLOAT32 * SAMPLE_COPIES))))


def check_columns(frame: pd.DataFrame, model_root: Path) -> None:
    schema_path = model_root / SCHEMA_FILE
    if not schema_path.is_file():
        return
    schema = json.loads(schema_path.read_text())
    expected = list(schema["discrete_columns"]) + list(schema["continuous_columns"])
    if sorted(frame.columns) != sorted(expected):
        raise GenerateError(f"generated columns {sorted(frame.columns)} differ from schema {sorted(expected)}")


def write_chunk(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False, compression=PARQUET_CODEC)
    temporary.replace(path)  # a part file is either absent or complete


def generate(model: CTGAN, args: argparse.Namespace, model_root: Path, lineage: dict[str, Any]) -> dict[str, Any]:
    rows = shard_rows(args.total_rows, args.num_shards, args.shard_index)
    sizes = chunk_sizes(rows, args.chunk_rows)
    if len(sizes) >= SEED_STRIDE:
        raise GenerateError("too many chunks for one shard; raise --chunk-rows")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for chunk_index, size in enumerate(sizes):
        seed = int(args.base_seed) + args.shard_index * SEED_STRIDE + chunk_index
        model.set_random_state(seed)  # chunk i is reproducible on its own, so a failed shard can be re-run
        frame = model.sample(size)
        if chunk_index == 0:
            check_columns(frame, model_root)
        path = output_dir / f"part-{args.shard_index:05d}-{chunk_index:05d}.parquet"
        write_chunk(frame, path)
        info = {"name": path.name, "rows": size, "seed": seed, "bytes": path.stat().st_size}
        files.append({**info, "sha256": sha256_of(path)})
        LOG.info("shard %s chunk %s: %s rows", args.shard_index, chunk_index, size)

    return {
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "total_rows": args.total_rows,
        "rows": rows,
        "base_seed": args.base_seed,
        "chunk_rows": args.chunk_rows,
        "chunk_rows_requested": args.chunk_rows_requested,
        **lineage,
        "seed_scheme": f"base_seed + shard_index * {SEED_STRIDE} + chunk_index",
        "device": args.device,
        "files": files,
        "checksum": hashlib.sha256("".join(f["sha256"] for f in files).encode()).hexdigest(),
    }


def write_manifest(manifest: dict[str, Any], output_dir: Path) -> Path:
    path = output_dir / f"shard-{manifest['shard_index']:05d}.manifest.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    temporary.replace(path)
    return path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--total-rows", type=int, required=True)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS, help="upper bound; lowered for wide models"
    )
    parser.add_argument("--chunk-memory-gb", type=float, default=DEFAULT_CHUNK_MEMORY_GB)
    parser.add_argument("--allow-version-mismatch", action="store_true", help="warn instead of abort on a mismatch")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cpu", help="cpu keeps chunks byte-reproducible; cuda is faster but is not")
    args = parser.parse_args(argv)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("need num-shards >= 1 and 0 <= shard-index < num-shards")
    if args.total_rows < 0 or args.chunk_rows < 1 or args.base_seed < 0:
        parser.error("total-rows and base-seed must be >= 0 and chunk-rows >= 1")
    return args


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    with tempfile.TemporaryDirectory() as scratch:
        model_root = locate_model(Path(args.model_dir), Path(scratch))
        meta, meta_sha256 = read_train_meta(model_root)
        check_versions(meta.get("versions"), args.allow_version_mismatch)
        args.chunk_rows_requested = args.chunk_rows
        args.chunk_rows = effective_chunk_rows(args.chunk_rows, meta.get("encoded_width"), args.chunk_memory_gb)
        if args.chunk_rows != args.chunk_rows_requested:
            LOG.info(
                "chunk rows lowered from %s to %s (encoded width %s)",
                args.chunk_rows_requested,
                args.chunk_rows,
                meta.get("encoded_width"),
            )
        lineage = {
            "train_meta_sha256": meta_sha256,
            "schema_sha256": meta.get("schema_sha256"),
            "versions": installed_versions(),
            "model_partial": meta.get("partial"),
        }
        model = CTGAN.load(str(model_root / MODEL_FILE))  # pickle: only load models you trained yourself
        model.set_device(args.device)
        manifest = generate(model, args, model_root, lineage)
    path = write_manifest(manifest, Path(args.output_dir))
    LOG.info("wrote %s (%s rows in %s files)", path.name, manifest["rows"], len(manifest["files"]))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except GenerateError as error:
        sys.exit(f"generate_shard failed: {error}")
