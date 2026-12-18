"""PySpark preprocessing for CTGAN: member-level splits, a deterministic stratified sample, rare-category collapse.

Reads only the columns named in the config, writes <output>/{train_sample,validation,holdout}/ and
<output>/profile.json (last, so its presence means the job finished). Works with local paths and
s3:// paths (s3:// is mapped to s3a://).

Order matters: split by member, sample the train split, THEN learn which categories to keep from the
sample (min_category_count counts rows in the training sample, which is what CTGAN sees), and apply
that same keep-list to validation and holdout. The job stops before writing anything if the encoded
width of the sample would not fit in host memory on the training instance.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as fn

OTHER_LABEL = "__OTHER__"
MISSING_LABEL = "__MISSING__"
SPLIT_COLUMN = "_split"
SPLIT_NAMES = ("train", "validation", "holdout")
HASH_BUCKETS = 10_000
SAMPLE_BUCKETS = 1_000_000
# Aim for ~128 MB files. The fake table measured ~15.5 bytes/row (snappy), so 8M rows is ~124 MB.
# Other tables compress differently: measure bytes/row on your own extract and change this number.
TARGET_ROWS_PER_FILE = 8_000_000
MIN_ROWS_PER_STRATUM = 1_000  # keeps small strata from vanishing in the sample
MAX_STRATA = 1_000
CONTINUOUS_WIDTH = 11  # upper bound for one continuous column in rdt's encoding: 1 value + up to 10 modes
BYTES_PER_FLOAT64 = 8
TRANSFORM_PEAK_FACTOR = 2  # ctgan's transform() peaks at about 1.4-1.8x the encoded matrix
DEFAULT_HOST_BUDGET_GB = 32.0  # half of the 64 GB on ml.g5.4xlarge; 0 turns the check off


class ConfigError(ValueError):
    """The config file or the input data does not match what the job expects."""


@dataclass(frozen=True)
class Config:
    id_column: str
    discrete_columns: list[str]
    continuous_columns: list[str]
    drop_columns: list[str]
    min_category_count: int
    split_fractions: dict[str, float]
    split_salt: str
    stratify_column: str
    sample_size: int

    @property
    def feature_columns(self) -> list[str]:
        return [*self.discrete_columns, *self.continuous_columns]


def parse_config(raw: dict[str, Any], sample_size: int | None = None) -> Config:
    names = [field.name for field in fields(Config)]
    missing = [name for name in names if name not in raw]
    if missing:
        raise ConfigError(f"config is missing keys: {missing}")
    config = Config(**{name: raw[name] for name in names} | {"sample_size": sample_size or raw["sample_size"]})
    fractions = config.split_fractions
    if set(fractions) != set(SPLIT_NAMES) or not math.isclose(sum(fractions.values()), 1.0):
        raise ConfigError(f"split_fractions must have keys {SPLIT_NAMES} and sum to 1")
    if set(config.discrete_columns) & set(config.continuous_columns):
        raise ConfigError("a column cannot be both discrete and continuous")
    if config.stratify_column not in config.discrete_columns:
        raise ConfigError("stratify_column must be one of discrete_columns")
    if config.min_category_count < 1 or config.sample_size < 1:
        raise ConfigError("min_category_count and sample_size must be positive")
    return config


def normalize_uri(uri: str) -> str:
    return "s3a://" + uri[len("s3://") :] if uri.startswith("s3://") else uri


def join_uri(base: str, name: str) -> str:
    return f"{base.rstrip('/')}/{name}"


def read_text(spark: SparkSession, uri: str) -> str:
    return "\n".join(spark.sparkContext.textFile(normalize_uri(uri)).collect())


def write_text(spark: SparkSession, uri: str, text: str) -> None:
    """Write one small file through the Hadoop FileSystem API, so local and s3a:// behave the same."""
    path = spark._jvm.org.apache.hadoop.fs.Path(normalize_uri(uri))
    with closing(path.getFileSystem(spark._jsc.hadoopConfiguration()).create(path, True)) as stream:
        stream.write(bytearray(text.encode("utf-8")))


def read_input(spark: SparkSession, uri: str, config: Config) -> DataFrame:
    """Column-pruned read: only the id and the feature columns leave storage."""
    wanted = [config.id_column, *config.feature_columns]
    frame = spark.read.parquet(normalize_uri(uri))
    absent = [column for column in wanted if column not in frame.columns]
    if absent:
        raise ConfigError(f"input is missing columns: {absent}")
    return frame.select(*wanted)


def normalized_id(config: Config) -> Column:
    """Member key used for hashing: trimmed, upper-case; all-digit ids lose leading zeros ('000123' == ' 123 ')."""
    text = fn.upper(fn.trim(fn.col(config.id_column).cast("string")))
    return fn.when(text.rlike("^[0-9]+$"), fn.regexp_replace(text, "^0+(?=[0-9])", "")).otherwise(text)


def id_problems(raw: DataFrame, config: Config) -> dict[str, int]:
    """Row count plus rows whose member id is null or blank (those rows are dropped by clean())."""
    text = fn.trim(fn.col(config.id_column).cast("string"))
    row = raw.agg(
        fn.count(fn.lit(1)).alias("rows"),
        fn.sum(fn.col(config.id_column).isNull().cast("int")).alias("null_id"),
        fn.sum((text == "").cast("int")).alias("blank_id"),
    ).first()
    return {"rows_read": row["rows"], "rows_null_id": row["null_id"] or 0, "rows_blank_id": row["blank_id"] or 0}


def clean(frame: DataFrame, config: Config) -> DataFrame:
    """Drop rows with a null/blank id or null/NaN continuous value; discrete nulls become their own label."""
    member = normalized_id(config)
    valid = member.isNotNull() & (fn.length(member) > 0)
    for name in config.continuous_columns:
        valid &= fn.col(name).isNotNull() & ~fn.isnan(fn.col(name))
    text = {name: fn.trim(fn.col(name).cast("string")) for name in config.discrete_columns}
    columns = [member.alias(config.id_column)]
    columns += [
        fn.coalesce(fn.when(fn.length(text[name]) > 0, text[name]), fn.lit(MISSING_LABEL)).alias(name)
        for name in config.discrete_columns
    ]
    columns += [fn.col(name) for name in config.continuous_columns]
    return frame.where(valid).select(*columns)


def stable_bucket(salt: str, key: Column, buckets: int) -> Column:
    """Bucket from sha2-256 (first 15 hex digits): unlike xxhash64 its output is fixed across Spark versions.

    Plain Python equivalent: int(hashlib.sha256(f"{salt}|{key}".encode()).hexdigest()[:15], 16) % buckets
    """
    digest = fn.sha2(fn.concat_ws("|", fn.lit(salt), key), 256)
    return fn.pmod(fn.conv(fn.substring(digest, 1, 15), 16, 10).cast("long"), fn.lit(buckets))


def split_expression(config: Config) -> Column:
    """Deterministic member-level split: the same (normalized) id always hashes into the same bucket."""
    bucket = stable_bucket(config.split_salt, fn.col(config.id_column), HASH_BUCKETS)
    train_end = round(config.split_fractions["train"] * HASH_BUCKETS)
    validation_end = round((config.split_fractions["train"] + config.split_fractions["validation"]) * HASH_BUCKETS)
    return fn.when(bucket < train_end, "train").when(bucket < validation_end, "validation").otherwise("holdout")


def check_members_in_one_split(base: DataFrame, config: Config) -> dict[str, Any]:
    """The per-split distinct member counts must add up to the global distinct count (no member in two splits)."""
    per_split = {row[0]: row[1] for row in base.groupBy(SPLIT_COLUMN).agg(fn.countDistinct(config.id_column)).collect()}
    total = base.select(config.id_column).distinct().count()
    if sum(per_split.values()) != total:
        raise ConfigError(f"a member id landed in more than one split: {per_split} vs {total} distinct ids")
    return {"distinct_members": total, "distinct_members_by_split": per_split}


def stratified_sample(train: DataFrame, config: Config) -> tuple[DataFrame, dict[str, float], dict[str, int]]:
    """Deterministic member-level sample: keep a row when sha2(salt, member) falls under its stratum's threshold.

    Unlike sampleBy, the rows picked do not depend on partitioning or cluster size. Whole members are in or
    out together. Strata smaller than MIN_ROWS_PER_STRATUM are over-sampled, so the class prior of the
    sample differs from the real one: profile.json records both so consumers can reweight.
    """
    counts = {row[0]: row[1] for row in train.groupBy(config.stratify_column).count().collect()}
    if len(counts) > MAX_STRATA:
        raise ConfigError(f"stratify_column {config.stratify_column} has {len(counts)} values (max {MAX_STRATA})")
    base_fraction = min(1.0, config.sample_size / sum(counts.values()))
    fractions = {key: min(1.0, max(base_fraction, MIN_ROWS_PER_STRATUM / n)) for key, n in counts.items()}
    pairs = [part for key, f in fractions.items() for part in (fn.lit(key), fn.lit(round(f * SAMPLE_BUCKETS)))]
    threshold = fn.create_map(*pairs)[fn.col(config.stratify_column)]
    bucket = stable_bucket(f"{config.split_salt}|sample", fn.col(config.id_column), SAMPLE_BUCKETS)
    return train.where(bucket < threshold), fractions, counts


def keep_tables(fit_on: DataFrame, config: Config) -> dict[str, DataFrame]:
    """Per discrete column, the categories seen at least min_category_count times in `fit_on` (the train sample)."""
    return {
        column: fit_on.groupBy(column)
        .count()
        .where(fn.col("count") >= config.min_category_count)
        .select(column, fn.lit(True).alias("_keep"))
        for column in config.discrete_columns
    }


def collapse(frame: DataFrame, keeps: dict[str, DataFrame]) -> DataFrame:
    """Everything outside the keep-list becomes __OTHER__; the same lists are applied to every split."""
    columns = frame.columns
    for column, keep in keeps.items():
        joined = frame.join(fn.broadcast(keep), on=column, how="left")
        value = fn.when(fn.col("_keep"), fn.col(column)).otherwise(fn.lit(OTHER_LABEL))
        frame = joined.withColumn(column, value).drop("_keep")
    return frame.select(*columns)


def width_estimate(sample: DataFrame, config: Config, rows: int) -> dict[str, Any]:
    """Upper bound of CTGAN's encoded width for this sample, and the host memory its matrix needs."""
    row = sample.agg(*[fn.countDistinct(name).alias(name) for name in config.discrete_columns]).first()
    categories = {name: int(row[name]) for name in config.discrete_columns}
    width = sum(categories.values()) + CONTINUOUS_WIDTH * len(config.continuous_columns)
    return {
        "categories_after_collapse": categories,
        "est_encoded_width": width,
        "est_host_gb": round(rows * width * BYTES_PER_FLOAT64 * TRANSFORM_PEAK_FACTOR / 1e9, 2),
    }


def write_parquet(frame: DataFrame, uri: str, n_rows: int) -> None:
    n_files = max(1, math.ceil(n_rows / TARGET_ROWS_PER_FILE))
    frame.repartition(n_files).write.mode("overwrite").option("compression", "snappy").parquet(normalize_uri(uri))


def run(spark: SparkSession, input_uri: str, output_uri: str, config: Config, host_budget_gb: float) -> dict[str, Any]:
    raw = read_input(spark, input_uri, config)
    id_stats = id_problems(raw, config)
    # one disk-backed copy of the cleaned table; the sample is small enough for the default level
    base = clean(raw, config).withColumn(SPLIT_COLUMN, split_expression(config)).persist(StorageLevel.DISK_ONLY)
    sample_raw = sample = None
    try:
        split_rows = dict.fromkeys(SPLIT_NAMES, 0) | {
            row[0]: row[1] for row in base.groupBy(SPLIT_COLUMN).count().collect()
        }
        if split_rows["train"] == 0:
            raise ConfigError("the train split is empty; check the input and the split fractions")
        members = check_members_in_one_split(base, config)

        sample_raw, fractions, train_strata = stratified_sample(base.where(fn.col(SPLIT_COLUMN) == "train"), config)
        sample_raw = sample_raw.persist()
        keeps = keep_tables(sample_raw, config)
        sample = collapse(sample_raw, keeps).persist()
        sample_rows = sample.count()
        if sample_rows == 0:
            raise ConfigError("the train sample is empty; check sample_size and the input")
        sample_strata = {row[0]: row[1] for row in sample_raw.groupBy(config.stratify_column).count().collect()}
        width = width_estimate(sample, config, sample_rows)
        if host_budget_gb and width["est_host_gb"] > host_budget_gb:
            raise ConfigError(
                f"estimated encoded width {width['est_encoded_width']} x {sample_rows} rows needs about "
                f"{width['est_host_gb']} GB of host memory, over the {host_budget_gb} GB budget; lower sample_size, "
                f"raise min_category_count or cap the categories. Per-column categories: "
                f"{width['categories_after_collapse']}"
            )

        write_parquet(
            sample.drop(SPLIT_COLUMN, *config.drop_columns), join_uri(output_uri, "train_sample"), sample_rows
        )
        for name in ("validation", "holdout"):
            held_out = collapse(base.where(fn.col(SPLIT_COLUMN) == name), keeps).drop(
                SPLIT_COLUMN, *config.drop_columns
            )
            write_parquet(held_out, join_uri(output_uri, name), split_rows[name])
    finally:
        for cached in (sample, sample_raw, base):
            if cached is not None:
                cached.unpersist()
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "spark_version": spark.version,
        **id_stats,
        "rows_dropped_null": id_stats["rows_read"] - sum(split_rows.values()),
        "split_rows": split_rows,
        "split_hash": f"sha2-256 first 15 hex digits mod {HASH_BUCKETS}, salt {config.split_salt!r}",
        **members,
        "train_sample_rows": sample_rows,
        "sample_method": f"member-level sha2 hash filter, {SAMPLE_BUCKETS} buckets (deterministic)",
        "sample_fraction_by_stratum": fractions,
        "train_rows_by_stratum": train_strata,
        "sample_rows_by_stratum": sample_strata,
        "min_category_count": config.min_category_count,
        "min_category_count_applies_to": "rows in the train sample",
        **width,
        "host_budget_gb": host_budget_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Parquet file or directory (local or s3://)")
    parser.add_argument("--output", required=True, help="output prefix (local or s3://)")
    parser.add_argument("--config", required=True, help="schema.json (local or s3://)")
    parser.add_argument("--sample-size", type=int, default=None, help="override sample_size from the config")
    parser.add_argument("--host-budget-gb", type=float, default=DEFAULT_HOST_BUDGET_GB, help="0 disables the check")
    parser.add_argument("--image-uri", default=None, help="container image this job runs in; recorded in profile.json")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("ctganlab-preprocess").getOrCreate()
    try:
        config = parse_config(json.loads(read_text(spark, args.config)), args.sample_size)
        profile = run(spark, args.input, args.output, config, args.host_budget_gb) | {"spark_image": args.image_uri}
        write_text(spark, join_uri(args.output, "profile.json"), json.dumps(profile, indent=2, sort_keys=True))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
