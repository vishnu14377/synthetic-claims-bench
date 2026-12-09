"""Shared fixtures: a small deterministic stand-in for the prepared table, so tests run in seconds offline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthbench.config import BenchmarkConfig, ModelConfig, TrackingConfig
from synthbench.data import DEFAULT_SCHEMA, Schema, Split, split

CHOICES = {
    "race": ["Caucasian", "AfricanAmerican", "Hispanic", "Unknown"],
    "gender": ["Female", "Male"],
    "age": ["50_60", "60_70", "70_80", "80_90"],
    "admission_type": ["Emergency", "Urgent", "Elective", "Other"],
    "discharge_group": ["Home", "Home Health", "Facility", "Other"],
    "admission_source": ["Emergency Room", "Referral", "Other"],
    "payer_code": ["MC", "MD", "HM", "Unknown"],
    "medical_specialty": ["InternalMedicine", "Cardiology", "Unknown", "Other"],
    "primary_dx_group": ["Circulatory", "Diabetes", "Respiratory", "Other"],
    "a1c_result": ["None", ">8", "Norm", ">7"],
    "insulin": ["No", "Steady", "Up", "Down"],
    "med_change": ["No", "Ch"],
    "diabetes_med": ["Yes", "No"],
}


def make_table(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    inpatient = rng.poisson(0.6, n)
    frame = pd.DataFrame(
        {
            "time_in_hospital": rng.integers(1, 15, n),
            "num_lab_procedures": rng.integers(1, 100, n),
            "num_procedures": rng.integers(0, 7, n),
            "num_medications": rng.integers(1, 60, n),
            "number_outpatient": rng.poisson(0.3, n),
            "number_emergency": rng.poisson(0.2, n),
            "number_inpatient": inpatient,
            "number_diagnoses": rng.integers(1, 17, n),
        }
    )
    for col, values in CHOICES.items():
        frame[col] = rng.choice(values, n)
    # Target correlated with prior inpatient visits so utility metrics have real signal to find.
    p = 1 / (1 + np.exp(-(-2.8 + 1.8 * inpatient)))
    frame[DEFAULT_SCHEMA.target] = np.where(rng.random(n) < p, "1", "0")
    return frame[DEFAULT_SCHEMA.columns]


@pytest.fixture
def schema() -> Schema:
    return DEFAULT_SCHEMA


@pytest.fixture
def table() -> pd.DataFrame:
    return make_table()


@pytest.fixture
def split_data(table: pd.DataFrame, schema: Schema) -> Split:
    return split(table, schema, holdout_fraction=0.3, seed=7)


@pytest.fixture
def tiny_config(tmp_path: Path) -> BenchmarkConfig:
    """Fast config: Gaussian Copula plus a few-epoch diffusion model, tracked under tmp_path."""
    return BenchmarkConfig(
        models=[
            ModelConfig(name="gaussian_copula"),
            ModelConfig(name="diffusion", params={"epochs": 2, "timesteps": 20, "hidden_dim": 32, "n_layers": 1}),
        ],
        tracking=TrackingConfig(output_dir=tmp_path / "runs", sample_rows_to_save=50),
    )


@pytest.fixture
def saved_copula(table: pd.DataFrame, schema: Schema, tmp_path: Path) -> Path:
    from synthbench import generators

    return generators.create("gaussian_copula", schema).fit(table).save(tmp_path / "copula")
