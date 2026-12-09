"""Load and prepare the UCI "Diabetes 130-US Hospitals" encounter dataset.

The raw file has ~100k inpatient encounters with payer, diagnosis, utilization
and medication fields. We keep a claims-style subset, collapse high-cardinality
codes into analyst-friendly groups, and derive a binary 30-day readmission
target (the classic payer analytics question).
"""

from __future__ import annotations

import io
import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
RAW_FILENAME = "diabetic_data.csv"
TARGET = "readmit_30d"

NUMERIC_COLUMNS: tuple[str, ...] = (
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)
CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "race",
    "gender",
    "age",
    "admission_type",
    "discharge_group",
    "admission_source",
    "payer_code",
    "medical_specialty",
    "primary_dx_group",
    "a1c_result",
    "insulin",
    "med_change",
    "diabetes_med",
    TARGET,
)
TOP_SPECIALTIES = 12


@dataclass(frozen=True)
class Schema:
    """Column roles shared by generators and evaluators."""

    numeric: tuple[str, ...] = NUMERIC_COLUMNS
    categorical: tuple[str, ...] = CATEGORICAL_COLUMNS
    target: str = TARGET

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    holdout: pd.DataFrame


def download_raw(cache_dir: Path) -> Path:
    """Download the UCI archive once and return the path to the raw CSV."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / RAW_FILENAME
    if csv_path.exists():
        return csv_path
    logger.info("Downloading %s", DATASET_URL)
    with urllib.request.urlopen(DATASET_URL, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as outer:
        member = _find_member(outer, RAW_FILENAME)
        data = outer.read(member)
        if member.endswith(".zip"):  # archive sometimes nests a second zip
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                data = inner.read(_find_member(inner, RAW_FILENAME))
    csv_path.write_bytes(data)
    return csv_path


def _find_member(archive: zipfile.ZipFile, filename: str) -> str:
    names = archive.namelist()
    for name in names:
        if name.endswith(filename):
            return name
    for name in names:
        if name.endswith(".zip"):
            return name
    raise FileNotFoundError(f"{filename} not found in archive: {names}")


def icd9_group(code: object) -> str:
    """Map an ICD-9 code to a clinical chapter (Strack et al., 2014 grouping)."""
    if not isinstance(code, str) or code in {"", "?"}:
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    if int(value) == 250:
        return "Diabetes"
    ranges = (
        ("Circulatory", ((390, 459), (785, 785))),
        ("Respiratory", ((460, 519), (786, 786))),
        ("Digestive", ((520, 579), (787, 787))),
        ("Injury", ((800, 999),)),
        ("Musculoskeletal", ((710, 739),)),
        ("Genitourinary", ((580, 629), (788, 788))),
        ("Neoplasms", ((140, 239),)),
    )
    whole = int(value)
    for label, spans in ranges:
        if any(lo <= whole <= hi for lo, hi in spans):
            return label
    return "Other"


_ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective"}
_ADMISSION_SOURCE = {1: "Referral", 2: "Referral", 3: "Referral", 7: "Emergency Room"}
_DISCHARGE_HOME = {1}
_DISCHARGE_HOME_HEALTH = {6, 8}
_DISCHARGE_FACILITY = {2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30}
_DISCHARGE_EXPIRED_OR_HOSPICE = {11, 13, 14, 19, 20, 21}


def _discharge_group(code: int) -> str:
    if code in _DISCHARGE_HOME:
        return "Home"
    if code in _DISCHARGE_HOME_HEALTH:
        return "Home Health"
    if code in _DISCHARGE_FACILITY:
        return "Facility"
    if code in _DISCHARGE_EXPIRED_OR_HOSPICE:
        return "Expired/Hospice"
    return "Other"


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw encounters into the modeling table (one row per patient)."""
    df = raw.drop_duplicates(subset="patient_nbr", keep="first")
    specialty = df["medical_specialty"].replace("?", "Unknown")
    top = specialty.value_counts().nlargest(TOP_SPECIALTIES).index
    out = pd.DataFrame(
        {
            "race": df["race"].replace("?", "Unknown"),
            "gender": df["gender"].replace("Unknown/Invalid", "Unknown"),
            "age": df["age"].str.strip("[)").str.replace("-", "_"),
            "admission_type": df["admission_type_id"].map(_ADMISSION_TYPE).fillna("Other"),
            "discharge_group": df["discharge_disposition_id"].map(_discharge_group),
            "admission_source": df["admission_source_id"].map(_ADMISSION_SOURCE).fillna("Other"),
            "payer_code": df["payer_code"].replace("?", "Unknown"),
            "medical_specialty": specialty.where(specialty.isin(top), "Other"),
            "primary_dx_group": df["diag_1"].map(icd9_group),
            "a1c_result": df["A1Cresult"].fillna("None").astype(str),
            "insulin": df["insulin"],
            "med_change": df["change"],
            "diabetes_med": df["diabetesMed"],
            TARGET: np.where(df["readmitted"] == "<30", "1", "0"),
        }
    )
    for col in NUMERIC_COLUMNS:
        out[col] = df[col].astype(int)
    schema = Schema()
    return out[schema.columns].reset_index(drop=True)


def load_dataset(cache_dir: Path, max_rows: int | None = None, seed: int = 7) -> pd.DataFrame:
    raw = pd.read_csv(download_raw(cache_dir), na_values=[], keep_default_na=False)
    table = prepare(raw)
    if max_rows is not None and len(table) > max_rows:
        table = table.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return table


def split(table: pd.DataFrame, holdout_frac: float = 0.3, seed: int = 7) -> Split:
    """Stratified train/holdout split. Holdout is never shown to a generator."""
    train, holdout = train_test_split(
        table, test_size=holdout_frac, random_state=seed, stratify=table[TARGET]
    )
    return Split(train.reset_index(drop=True), holdout.reset_index(drop=True))
