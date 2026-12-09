"""Turn raw UCI encounters into the modeling table: one row per patient, grouped codes, binary target."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from synthbench.data.contract import conform, validate
from synthbench.data.schema import NUMERIC_COLUMNS, POSITIVE_LABEL, TARGET, Schema
from synthbench.exceptions import DataContractError

RAW_REQUIRED = (
    "patient_nbr",
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "diag_1",
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
    "readmitted",
    *NUMERIC_COLUMNS,
)
TOP_SPECIALTIES = 12

# ICD-9 chapter grouping following Strack et al. (2014), the paper that published this dataset.
_ICD9_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("Circulatory", ((390, 459), (785, 785))),
    ("Respiratory", ((460, 519), (786, 786))),
    ("Digestive", ((520, 579), (787, 787))),
    ("Injury", ((800, 999),)),
    ("Musculoskeletal", ((710, 739),)),
    ("Genitourinary", ((580, 629), (788, 788))),
    ("Neoplasms", ((140, 239),)),
)
_ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective"}
_ADMISSION_SOURCE = {1: "Referral", 2: "Referral", 3: "Referral", 7: "Emergency Room"}
_DISCHARGE_GROUPS: dict[str, frozenset[int]] = {
    "Home": frozenset({1}),
    "Home Health": frozenset({6, 8}),
    "Facility": frozenset({2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30}),
    "Expired/Hospice": frozenset({11, 13, 14, 19, 20, 21}),
}


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    holdout: pd.DataFrame


def icd9_group(code: object) -> str:
    """Map an ICD-9 diagnosis code to its clinical chapter."""
    if not isinstance(code, str) or code in {"", "?"}:
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    try:
        whole = int(float(code))
    except ValueError:
        return "Other"
    if whole == 250:
        return "Diabetes"
    for label, spans in _ICD9_RANGES:
        if any(lo <= whole <= hi for lo, hi in spans):
            return label
    return "Other"


def discharge_group(code: int) -> str:
    return next((label for label, codes in _DISCHARGE_GROUPS.items() if code in codes), "Other")


def prepare(raw: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Deduplicate to each patient's first encounter and derive the claims-style feature table.

    Keeping only the first encounter prevents one patient from landing in both the train and the
    holdout split, which would inflate utility scores and make the privacy check meaningless.
    """
    missing = [c for c in RAW_REQUIRED if c not in raw.columns]
    if missing:
        raise DataContractError([f"raw input missing columns: {missing}"])
    df = raw.drop_duplicates(subset="patient_nbr", keep="first")
    specialty = df["medical_specialty"].replace("?", "Unknown")
    top = specialty.value_counts().nlargest(TOP_SPECIALTIES).index
    out = pd.DataFrame(
        {
            "race": df["race"].replace("?", "Unknown"),
            "gender": df["gender"].replace("Unknown/Invalid", "Unknown"),
            "age": df["age"].str.strip("[)").str.replace("-", "_"),
            "admission_type": df["admission_type_id"].map(_ADMISSION_TYPE).fillna("Other"),
            "discharge_group": df["discharge_disposition_id"].map(discharge_group),
            "admission_source": df["admission_source_id"].map(_ADMISSION_SOURCE).fillna("Other"),
            "payer_code": df["payer_code"].replace("?", "Unknown"),
            "medical_specialty": specialty.where(specialty.isin(top), "Other"),
            "primary_dx_group": df["diag_1"].map(icd9_group),
            "a1c_result": df["A1Cresult"].replace("", "None").fillna("None").astype(str),
            "insulin": df["insulin"],
            "med_change": df["change"],
            "diabetes_med": df["diabetesMed"],
            TARGET: np.where(df["readmitted"] == "<30", POSITIVE_LABEL, "0"),
        }
    )
    for col in NUMERIC_COLUMNS:
        out[col] = df[col]
    return validate(conform(out, schema), schema)


def sample_rows(table: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows is None or len(table) <= max_rows:
        return table
    return table.sample(n=max_rows, random_state=seed).reset_index(drop=True)


def split(table: pd.DataFrame, schema: Schema, holdout_fraction: float, seed: int) -> Split:
    """Stratified train/holdout split. The holdout is never shown to a generator."""
    train, holdout = train_test_split(
        table, test_size=holdout_fraction, random_state=seed, stratify=table[schema.target]
    )
    return Split(train.reset_index(drop=True), holdout.reset_index(drop=True))
