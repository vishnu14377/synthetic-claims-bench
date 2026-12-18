"""Compare synthetic rows with real held-out rows; the launcher runs this before publishing.

Reads up to --max-rows rows from each of: synthetic part files, validation, train sample and holdout
(local directories or s3:// prefixes, columns from schema.json). Reports
  - per discrete column: total variation distance (TVD) between category frequencies, synthetic vs validation;
  - per continuous column: the largest gap at the 5/25/50/75/95% quantiles, as a share of the real 5-95% span;
  - exact-row match rate of synthetic rows in the train sample (copies) and in the holdout (chance level).
Fails (exit status 1, "failures" non-empty) when a threshold is exceeded. The default thresholds are
placeholders: set them from a pilot run and from the data-use agreement, not from this file.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.fs as pafs
import pyarrow.parquet as pq

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
BATCH_ROWS = 50_000


@dataclass(frozen=True)
class Thresholds:
    max_tvd: float = 0.10
    max_quantile_gap: float = 0.10
    max_match_excess: float = 0.001  # share of synthetic rows copied from the train sample beyond the chance level


def read_sample(uri: str, columns: list[str], max_rows: int) -> pd.DataFrame:
    """First max_rows rows of the *.parquet files directly under a local directory or s3:// prefix."""
    location = uri if uri.startswith("s3://") else str(Path(uri).resolve())
    fs, path = pafs.FileSystem.from_uri(location)
    infos = fs.get_file_info(pafs.FileSelector(path.rstrip("/"), recursive=False))
    files = sorted(i.path for i in infos if i.type == pafs.FileType.File and i.path.endswith(".parquet"))
    if not files:
        raise ValueError(f"no .parquet files under {uri}")
    pieces, rows = [], 0
    for file in files:
        with fs.open_input_file(file) as handle:
            for batch in pq.ParquetFile(handle).iter_batches(batch_size=BATCH_ROWS, columns=columns):
                pieces.append(batch.to_pandas())
                rows += batch.num_rows
                if rows >= max_rows:
                    return pd.concat(pieces, ignore_index=True).head(max_rows)
    return pd.concat(pieces, ignore_index=True)


def tvd(synthetic: pd.Series, real: pd.Series) -> float:
    gap = synthetic.value_counts(normalize=True).sub(real.value_counts(normalize=True), fill_value=0)
    return float(0.5 * gap.abs().sum())


def quantile_gap(synthetic: pd.Series, real: pd.Series) -> float:
    real_q, synthetic_q = real.quantile(list(QUANTILES)), synthetic.quantile(list(QUANTILES))
    span = real_q.iloc[-1] - real_q.iloc[0]
    return float((synthetic_q - real_q).abs().max() / span) if span > 0 else 0.0


def match_rate(synthetic: pd.DataFrame, reference: pd.DataFrame) -> float:
    known = set(pd.util.hash_pandas_object(reference, index=False).to_numpy().tolist())
    return float(pd.util.hash_pandas_object(synthetic, index=False).isin(known).mean())


def typed(frame: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    """Same dtypes on every side, so row hashes are comparable."""
    discrete, continuous = list(schema["discrete_columns"]), list(schema["continuous_columns"])
    return frame[discrete + continuous].astype(
        {**dict.fromkeys(discrete, "str"), **dict.fromkeys(continuous, "float64")}
    )


def evaluate(
    schema: dict[str, Any],
    *,
    synthetic: str,
    validation: str,
    train_sample: str,
    holdout: str,
    max_rows: int = 200_000,
    thresholds: Thresholds = Thresholds(),
) -> dict[str, Any]:
    columns = list(schema["discrete_columns"]) + list(schema["continuous_columns"])
    frames = {
        name: typed(read_sample(uri, columns, max_rows), schema)
        for name, uri in {
            "synthetic": synthetic,
            "validation": validation,
            "train_sample": train_sample,
            "holdout": holdout,
        }.items()
    }
    syn, real = frames["synthetic"], frames["validation"]
    metrics: dict[str, Any] = {
        "rows_compared": {name: len(frame) for name, frame in frames.items()},
        "tvd": {name: round(tvd(syn[name], real[name]), 4) for name in schema["discrete_columns"]},
        "quantile_gap": {name: round(quantile_gap(syn[name], real[name]), 4) for name in schema["continuous_columns"]},
        "match_rate_train_sample": round(match_rate(syn, frames["train_sample"]), 6),
        "match_rate_holdout": round(match_rate(syn, frames["holdout"]), 6),
    }
    metrics["match_excess"] = round(metrics["match_rate_train_sample"] - metrics["match_rate_holdout"], 6)
    failures = [
        f"tvd {name}={value} > {thresholds.max_tvd}"
        for name, value in metrics["tvd"].items()
        if value > thresholds.max_tvd
    ]
    failures += [
        f"quantile_gap {name}={value} > {thresholds.max_quantile_gap}"
        for name, value in metrics["quantile_gap"].items()
        if value > thresholds.max_quantile_gap
    ]
    if metrics["match_excess"] > thresholds.max_match_excess:
        failures.append(f"match_excess={metrics['match_excess']} > {thresholds.max_match_excess}: copies of train rows")
    return {"metrics": metrics, "thresholds": asdict(thresholds), "failures": failures}


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schema", default=str(Path(__file__).with_name("schema.json")))
    for name in ("synthetic", "validation", "train-sample", "holdout"):
        parser.add_argument(f"--{name}", required=True, help="directory or s3:// prefix with .parquet files")
    parser.add_argument("--max-rows", type=int, default=200_000)
    for field, default in asdict(Thresholds()).items():
        parser.add_argument(f"--{field.replace('_', '-')}", type=float, default=default)
    args = parser.parse_args(argv)
    result = evaluate(
        json.loads(Path(args.schema).read_text()),
        synthetic=args.synthetic,
        validation=args.validation,
        train_sample=args.train_sample,
        holdout=args.holdout,
        max_rows=args.max_rows,
        thresholds=Thresholds(args.max_tvd, args.max_quantile_gap, args.max_match_excess),
    )
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if result["failures"]:
        sys.exit("evaluate_synthetic failed: " + "; ".join(result["failures"]))


if __name__ == "__main__":
    main(sys.argv[1:])
