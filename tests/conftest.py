"""Small, deterministic stand-in for the prepared table so tests run in seconds without downloads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthbench.data import Schema


def make_table(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    schema = Schema()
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
    choices = {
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
    for col, values in choices.items():
        frame[col] = rng.choice(values, n)
    # target correlated with prior inpatient visits so utility metrics have signal
    p = 1 / (1 + np.exp(-(-2.8 + 1.8 * inpatient)))
    frame[schema.target] = np.where(rng.random(n) < p, "1", "0")
    return frame[schema.columns]


@pytest.fixture
def schema() -> Schema:
    return Schema()


@pytest.fixture
def table() -> pd.DataFrame:
    return make_table()
