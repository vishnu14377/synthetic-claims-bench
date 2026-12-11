"""Data contract checks run at every system boundary (ingest, training input, generated output).

Failing fast with every violation listed is cheaper than debugging a generator that silently
learned from a malformed column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from synthbench.data.schema import Schema
from synthbench.exceptions import DataContractError


def contract_violations(
    frame: pd.DataFrame, schema: Schema, *, min_rows: int = 1, allow_negative: bool = False
) -> list[str]:
    """List every way `frame` breaks the contract.

    `allow_negative` is for generator output: a model may emit slightly negative counts, which `conform`
    clips to zero by design. Everything else (missing columns, nulls, non-numeric or infinite numbers,
    unknown target labels) is a real defect in either direction.
    """
    violations: list[str] = []
    missing = [c for c in schema.columns if c not in frame.columns]
    if missing:
        violations.append(f"missing columns: {missing}")
    if len(frame) < min_rows:
        violations.append(f"expected at least {min_rows} rows, got {len(frame)}")
    present = [c for c in schema.columns if c in frame.columns]
    nulls = {c: int(n) for c, n in frame[present].isna().sum().items() if n}
    if nulls:
        violations.append(f"null values: {nulls}")
    for col in (c for c in schema.numeric if c in frame.columns):
        values = pd.to_numeric(frame[col], errors="coerce")
        if values.isna().any() and not frame[col].isna().any():
            violations.append(f"{col}: non-numeric values")
        elif np.isinf(values).any():
            violations.append(f"{col}: infinite values")
        elif not allow_negative and (values < 0).any():
            violations.append(f"{col}: negative values")
    if schema.target in frame.columns:
        unknown = set(frame[schema.target].astype(str).unique()) - set(schema.target_labels)
        if unknown:
            violations.append(f"{schema.target}: unexpected labels {sorted(unknown)}")
    return violations


def validate(frame: pd.DataFrame, schema: Schema, *, min_rows: int = 1, allow_negative: bool = False) -> pd.DataFrame:
    """Return `frame` unchanged if it satisfies the contract, else raise `DataContractError`."""
    violations = contract_violations(frame, schema, min_rows=min_rows, allow_negative=allow_negative)
    if violations:
        raise DataContractError(violations)
    return frame


def conform(frame: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Return a copy with schema column order and canonical dtypes (int counts, string categoricals)."""
    out = frame.loc[:, schema.columns].copy()
    for col in schema.numeric:
        out[col] = pd.to_numeric(out[col]).round().clip(lower=0).astype("int64")
    for col in schema.categorical:
        out[col] = out[col].astype(str)
    return out.reset_index(drop=True)
