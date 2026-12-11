from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from synthbench.data import (
    DEFAULT_SCHEMA,
    TARGET,
    Schema,
    conform,
    contract_violations,
    fingerprint,
    icd9_group,
    prepare,
    read_raw,
    sample_rows,
    split,
    validate,
)
from synthbench.data.prepare import discharge_group
from synthbench.exceptions import ConfigError, DataContractError


@pytest.mark.parametrize(
    ("code", "group"),
    [
        ("250.83", "Diabetes"),
        ("428", "Circulatory"),
        ("785", "Circulatory"),
        ("486", "Respiratory"),
        ("V57", "Other"),
        ("?", "Missing"),
        ("174", "Neoplasms"),
        ("998", "Injury"),
        ("abc", "Other"),
        (None, "Missing"),
        ("100", "Other"),
    ],
)
def test_icd9_grouping(code: str | None, group: str) -> None:
    assert icd9_group(code) == group


@pytest.mark.parametrize(
    ("code", "group"), [(1, "Home"), (6, "Home Health"), (3, "Facility"), (11, "Expired/Hospice"), (99, "Other")]
)
def test_discharge_grouping(code: int, group: str) -> None:
    assert discharge_group(code) == group


def raw_rows() -> pd.DataFrame:
    base = {
        "race": "Caucasian", "gender": "Female", "age": "[70-80)", "admission_type_id": 1,
        "discharge_disposition_id": 1, "admission_source_id": 7, "payer_code": "?",
        "medical_specialty": "Cardiology", "diag_1": "428", "A1Cresult": "None", "insulin": "No",
        "change": "No", "diabetesMed": "Yes", "time_in_hospital": 3, "num_lab_procedures": 40,
        "num_procedures": 1, "num_medications": 12, "number_outpatient": 0, "number_emergency": 0,
        "number_inpatient": 1, "number_diagnoses": 9,
    }  # fmt: skip
    return pd.DataFrame(
        [
            {**base, "patient_nbr": 1, "readmitted": "<30"},
            {**base, "patient_nbr": 1, "readmitted": "NO"},  # second encounter of the same patient: dropped
            {**base, "patient_nbr": 2, "readmitted": ">30", "payer_code": "MD"},
        ]
    )


def test_prepare_keeps_first_encounter_per_patient_and_derives_target() -> None:
    out = prepare(raw_rows(), DEFAULT_SCHEMA)
    assert len(out) == 2
    assert out[TARGET].tolist() == ["1", "0"]  # only "<30" is a 30-day readmission
    assert out["payer_code"].tolist() == ["Unknown", "MD"]
    assert out["age"].iloc[0] == "70_80"
    assert out["admission_source"].iloc[0] == "Emergency Room"
    assert list(out.columns) == DEFAULT_SCHEMA.columns


def test_prepare_rejects_raw_input_missing_columns() -> None:
    with pytest.raises(DataContractError, match="raw input missing"):
        prepare(raw_rows().drop(columns=["diag_1"]), DEFAULT_SCHEMA)


def test_contract_reports_every_violation(table: pd.DataFrame, schema: Schema) -> None:
    bad = table.drop(columns=["race"]).copy()
    bad.loc[0, "num_medications"] = -1
    bad.loc[1, "gender"] = None
    bad.loc[2, TARGET] = "maybe"
    violations = contract_violations(bad, schema)
    assert len(violations) == 4
    with pytest.raises(DataContractError) as err:
        validate(bad, schema)
    assert err.value.violations == violations


def test_contract_flags_non_numeric_and_too_few_rows(table: pd.DataFrame, schema: Schema) -> None:
    bad = table.astype({"num_procedures": object}).copy()
    bad.loc[0, "num_procedures"] = "many"
    assert any("non-numeric" in v for v in contract_violations(bad, schema))
    assert any("at least" in v for v in contract_violations(table.head(3), schema, min_rows=10))


def test_contract_flags_infinite_counts(table: pd.DataFrame, schema: Schema) -> None:
    bad = table.astype({"num_procedures": float}).copy()
    bad.loc[0, "num_procedures"] = float("inf")
    assert contract_violations(bad, schema) == ["num_procedures: infinite values"]


def test_negative_counts_can_be_allowed_for_generator_output(table: pd.DataFrame, schema: Schema) -> None:
    raw = table.astype({"num_procedures": float}).copy()
    raw.loc[0, "num_procedures"] = -0.4  # generators may undershoot; conform clips to 0
    assert contract_violations(raw, schema) == ["num_procedures: negative values"]
    assert contract_violations(raw, schema, allow_negative=True) == []


def test_conform_orders_columns_and_canonicalises_types(table: pd.DataFrame, schema: Schema) -> None:
    shuffled = table[list(reversed(table.columns))].astype({"time_in_hospital": float})
    shuffled.loc[0, "time_in_hospital"] = 2.6
    out = conform(shuffled, schema)
    assert list(out.columns) == schema.columns
    assert out["time_in_hospital"].dtype == "int64" and out["time_in_hospital"].iloc[0] == 3


def test_schema_rejects_inconsistent_definitions() -> None:
    with pytest.raises(ValueError, match="both numeric and categorical"):
        Schema(numeric=("a",), categorical=("a", "y"), target="y")
    with pytest.raises(ValueError, match="must be a categorical"):
        Schema(numeric=("a",), categorical=("b",), target="y")


def test_split_is_stratified_and_disjoint(table: pd.DataFrame, schema: Schema) -> None:
    parts = split(table, schema, holdout_fraction=0.3, seed=1)
    rate = lambda f: (f[TARGET] == "1").mean()  # noqa: E731
    assert abs(rate(parts.train) - rate(parts.holdout)) < 0.02
    assert len(parts.train) + len(parts.holdout) == len(table)


def test_sample_rows_caps_and_is_deterministic(table: pd.DataFrame) -> None:
    assert sample_rows(table, None, 0) is table
    a, b = sample_rows(table, 100, 3), sample_rows(table, 100, 3)
    assert len(a) == 100 and a.equals(b)


def test_fingerprint_changes_with_content(table: pd.DataFrame) -> None:
    assert fingerprint(table) == fingerprint(table.copy())
    changed = table.copy()
    changed.loc[0, "race"] = "Other"
    assert fingerprint(table) != fingerprint(changed)


def test_read_raw_local_csv_and_missing_path(tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    raw_rows().to_csv(path, index=False)
    assert len(read_raw(str(path), tmp_path)) == 3
    with pytest.raises(ConfigError, match="not found"):
        read_raw(str(tmp_path / "nope.csv"), tmp_path)
