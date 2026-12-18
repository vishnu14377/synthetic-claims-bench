"""Merge shard manifests into manifest.json, then write _SUCCESS last.

    python publish_manifest.py --location <local dir | s3://bucket/prefix/> --total-rows N --num-shards K

Publishes only if every shard is present exactly once with its row quota, every part file exists with the
recorded size and a Parquet footer whose row count matches the manifest (sha256 too with
--verify-checksums), no unlisted part file sits next to them, and the rows add up to --total-rows.
manifest.json carries the lineage the shards recorded (model, schema, library versions) plus any the
caller passes. A prefix without _SUCCESS is incomplete; readers must wait for it.
Works on local directories and on S3 (boto3).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import pyarrow.parquet as pq
from botocore.exceptions import BotoCoreError, ClientError

MANIFEST_NAME = "manifest.json"
SUCCESS_NAME = "_SUCCESS"
SHARD_MANIFEST_RE = re.compile(r"^shard-\d{5}\.manifest\.json$")
PART_FILE_RE = re.compile(r"^part-\d{5}-\d{5}\.parquet$")
SHARD_KEYS = ("shard_index", "num_shards", "total_rows", "rows", "base_seed", "files", "checksum")
HASH_BLOCK_BYTES = 1024 * 1024
LINEAGE_KEYS = ("train_meta_sha256", "schema_sha256", "versions", "model_partial")  # recorded by generate_shard.py


class PublishError(RuntimeError):
    """The shards are not ready to publish; the message says why."""


def sha256_of(blocks: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block)
    return digest.hexdigest()


def shard_rows(total_rows: int, num_shards: int, shard_index: int) -> int:
    """Row quota of one shard; keep identical to generate_shard.shard_rows (a test compares them)."""
    return total_rows // num_shards + (1 if shard_index < total_rows % num_shards else 0)


class LocalStore:
    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise PublishError(f"not a directory: {root}")
        self.root = root

    def listing(self) -> dict[str, int]:
        return {path.name: path.stat().st_size for path in self.root.iterdir() if path.is_file()}

    def read(self, name: str) -> bytes:
        return (self.root / name).read_bytes()

    def write(self, name: str, data: bytes) -> None:
        temporary = self.root / f"{name}.tmp"
        temporary.write_bytes(data)
        temporary.replace(self.root / name)

    def sha256(self, name: str) -> str:
        with (self.root / name).open("rb") as handle:
            return sha256_of(iter(lambda: handle.read(HASH_BLOCK_BYTES), b""))

    def parquet_rows(self, name: str, size: int) -> int:
        return pq.ParquetFile(self.root / name).metadata.num_rows


class S3RangeFile(io.RawIOBase):
    """Read-only file over S3 ranged GETs, so pyarrow reads a Parquet footer without downloading the file."""

    def __init__(self, client: Any, bucket: str, key: str, size: int) -> None:
        super().__init__()
        self._client, self._bucket, self._key, self._size, self._pos = client, bucket, key, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, origin + offset)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        wanted = min(len(buffer), self._size - self._pos)
        if wanted <= 0:
            return 0
        byte_range = f"bytes={self._pos}-{self._pos + wanted - 1}"
        data = self._client.get_object(Bucket=self._bucket, Key=self._key, Range=byte_range)["Body"].read()
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


class S3Store:
    """Flat view of the objects directly under s3://bucket/prefix/ (no recursion)."""

    def __init__(self, uri: str, kms_key_id: str | None = None) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise PublishError(f"not an s3:// location: {uri}")
        self.bucket = parsed.netloc
        stripped = parsed.path.strip("/")
        self.prefix = f"{stripped}/" if stripped else ""
        self.client = boto3.client("s3")
        self.kms_key_id = kms_key_id  # when set, objects written here are SSE-KMS encrypted with this key

    def listing(self) -> dict[str, int]:
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix, Delimiter="/"
        )
        sizes = {item["Key"][len(self.prefix) :]: item["Size"] for page in pages for item in page.get("Contents", [])}
        sizes.pop("", None)
        return sizes

    def read(self, name: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self.prefix + name)["Body"].read()

    def write(self, name: str, data: bytes) -> None:
        extra = {"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": self.kms_key_id} if self.kms_key_id else {}
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + name, Body=data, **extra)

    def sha256(self, name: str) -> str:
        body = self.client.get_object(Bucket=self.bucket, Key=self.prefix + name)["Body"]
        return sha256_of(body.iter_chunks(HASH_BLOCK_BYTES))

    def parquet_rows(self, name: str, size: int) -> int:
        return pq.ParquetFile(S3RangeFile(self.client, self.bucket, self.prefix + name, size)).metadata.num_rows


Store = LocalStore | S3Store  # both offer listing(), read(), write(), sha256() and parquet_rows()


def open_store(location: str, kms_key_id: str | None = None) -> Store:
    return S3Store(location, kms_key_id) if location.startswith("s3://") else LocalStore(Path(location))


def load_shard_manifests(store: Store, names: list[str]) -> list[dict[str, Any]]:
    manifests = []
    for name in names:
        try:
            manifest = json.loads(store.read(name))
        except ValueError as exc:
            raise PublishError(f"{name} is not valid JSON: {exc}") from exc
        if missing := [key for key in SHARD_KEYS if key not in manifest]:
            raise PublishError(f"{name} is missing keys: {missing}")
        manifests.append(manifest)
    return sorted(manifests, key=lambda manifest: manifest["shard_index"])


def check_shards(manifests: list[dict[str, Any]], num_shards: int, total_rows: int) -> None:
    indices = [manifest["shard_index"] for manifest in manifests]
    if indices != list(range(num_shards)):
        raise PublishError(f"expected shards 0..{num_shards - 1} exactly once, found {indices}")
    if len({manifest["base_seed"] for manifest in manifests}) != 1:
        raise PublishError("shards were generated with different base seeds")
    for manifest in manifests:
        index = manifest["shard_index"]
        if manifest["num_shards"] != num_shards or manifest["total_rows"] != total_rows:
            raise PublishError(f"shard {index} was generated for a different num_shards/total_rows")
        listed_rows = sum(item["rows"] for item in manifest["files"])
        if listed_rows != manifest["rows"]:
            raise PublishError(f"shard {index}: files hold {listed_rows} rows, manifest says {manifest['rows']}")
        recomputed = sha256_of(item["sha256"].encode() for item in manifest["files"])
        if recomputed != manifest["checksum"]:
            raise PublishError(f"shard {index}: checksum does not match its file list")
        quota = shard_rows(total_rows, num_shards, index)
        if manifest["rows"] != quota:
            raise PublishError(f"shard {index} holds {manifest['rows']} rows, its quota is {quota}")
    produced = sum(manifest["rows"] for manifest in manifests)
    if produced != total_rows:
        raise PublishError(f"row count mismatch: shards hold {produced} rows, target is {total_rows}")


def check_files(store: Store, manifests: list[dict[str, Any]], listing: dict[str, int], verify_checksums: bool) -> None:
    listed = {item["name"]: item for manifest in manifests for item in manifest["files"]}
    for name, item in listed.items():
        if name not in listing:
            raise PublishError(f"part file listed in a shard manifest is missing: {name}")
        if listing[name] != item["bytes"]:
            raise PublishError(f"{name}: {listing[name]} bytes on storage, manifest says {item['bytes']}")
        if verify_checksums and store.sha256(name) != item["sha256"]:
            raise PublishError(f"{name}: sha256 differs from the shard manifest")
        try:
            footer_rows = store.parquet_rows(name, listing[name])
        except Exception as exc:
            raise PublishError(f"{name}: cannot read the Parquet footer: {exc!r}") from exc
        if footer_rows != item["rows"]:
            raise PublishError(f"{name}: Parquet footer says {footer_rows} rows, manifest says {item['rows']}")
    stray = sorted(name for name in listing if PART_FILE_RE.match(name) and name not in listed)
    if stray:
        raise PublishError(f"part files not listed in any shard manifest (stale run?): {stray[:5]}")


def shard_lineage(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    """Model, schema and library versions recorded by the shards; they must agree across shards."""
    lineage = {}
    for key in LINEAGE_KEYS:
        values = {json.dumps(manifest.get(key), sort_keys=True) for manifest in manifests}
        if len(values) > 1:
            raise PublishError(f"shards disagree on {key}: they were not generated from the same model and containers")
        lineage[key] = json.loads(values.pop())
    return lineage


def merge(manifests: list[dict[str, Any]], total_rows: int, lineage: dict[str, Any] | None = None) -> dict[str, Any]:
    files = [{**item, "shard_index": manifest["shard_index"]} for manifest in manifests for item in manifest["files"]]
    dataset_checksum = sha256_of(manifest["checksum"].encode() for manifest in manifests)
    chunk_rows = sorted({manifest.get("chunk_rows") for manifest in manifests}, key=str)  # one value, or a list
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "total_rows": total_rows,
        "num_shards": len(manifests),
        "base_seed": manifests[0]["base_seed"],
        "chunk_rows": chunk_rows[0] if len(chunk_rows) == 1 else chunk_rows,
        "seed_scheme": manifests[0].get("seed_scheme"),
        "lineage": {**(lineage or {}), **shard_lineage(manifests)},
        "dataset_checksum": dataset_checksum,
        "files": files,
    }


def publish(
    store: Store,
    total_rows: int,
    num_shards: int,
    verify_checksums: bool = False,
    lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    listing = store.listing()
    if SUCCESS_NAME in listing:
        raise PublishError(f"{SUCCESS_NAME} already exists; refusing to overwrite a published dataset")
    names = sorted(name for name in listing if SHARD_MANIFEST_RE.match(name))
    manifests = load_shard_manifests(store, names)
    check_shards(manifests, num_shards, total_rows)
    check_files(store, manifests, listing, verify_checksums)
    merged = merge(manifests, total_rows, lineage)
    store.write(MANIFEST_NAME, json.dumps(merged, indent=2, sort_keys=True).encode())
    store.write(SUCCESS_NAME, b"")  # last: its presence means everything above was written
    return merged


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--location", required=True, help="local directory or s3://bucket/prefix/")
    parser.add_argument("--total-rows", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--verify-checksums", action="store_true", help="re-hash every part file (downloads from S3)")
    args = parser.parse_args(argv)
    if args.num_shards < 1 or args.total_rows < 0:
        parser.error("need --num-shards >= 1 and --total-rows >= 0")
    merged = publish(open_store(args.location), args.total_rows, args.num_shards, args.verify_checksums)
    sys.stdout.write(f"published {merged['total_rows']} rows in {len(merged['files'])} files to {args.location}\n")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (PublishError, ClientError, BotoCoreError, OSError) as error:
        sys.exit(f"publish_manifest failed: {error}")
