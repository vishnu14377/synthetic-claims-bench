import numpy as np
import pandas as pd
import pytest

from synthbench.data import TARGET, icd9_group, prepare, split
from synthbench.encoding import TabularEncoder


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
    ],
)
def test_icd9_grouping(code: str, group: str) -> None:
    assert icd9_group(code) == group


def _raw_rows() -> pd.DataFrame:
    base = {
        "race": "Caucasian", "gender": "Female", "age": "[70-80)", "admission_type_id": 1,
        "discharge_disposition_id": 1, "admission_source_id": 7, "payer_code": "?",
        "medical_specialty": "Cardiology", "diag_1": "428", "A1Cresult": "None", "insulin": "No",
        "change": "No", "diabetesMed": "Yes", "time_in_hospital": 3, "num_lab_procedures": 40,
        "num_procedures": 1, "num_medications": 12, "number_outpatient": 0, "number_emergency": 0,
        "number_inpatient": 1, "number_diagnoses": 9,
    }
    rows = [
        {**base, "patient_nbr": 1, "readmitted": "<30"},
        {**base, "patient_nbr": 1, "readmitted": "NO"},  # second encounter, same patient: dropped
        {**base, "patient_nbr": 2, "readmitted": ">30", "payer_code": "MD"},
    ]
    return pd.DataFrame(rows)


def test_prepare_dedupes_patients_and_derives_target() -> None:
    out = prepare(_raw_rows())
    assert len(out) == 2
    assert out[TARGET].tolist() == ["1", "0"]  # only "<30" counts as a 30-day readmission
    assert out["payer_code"].tolist() == ["Unknown", "MD"]
    assert out["age"].iloc[0] == "70_80"
    assert out["admission_source"].iloc[0] == "Emergency Room"


def test_split_is_stratified(table: pd.DataFrame) -> None:
    parts = split(table, holdout_frac=0.3)
    rate = lambda f: (f[TARGET] == "1").mean()  # noqa: E731
    assert abs(rate(parts.train) - rate(parts.holdout)) < 0.02
    assert len(parts.train) + len(parts.holdout) == len(table)


def test_encoder_round_trip(table: pd.DataFrame, schema) -> None:
    enc = TabularEncoder(schema).fit(table)
    matrix = enc.transform(table)
    assert matrix.shape == (len(table), enc.width)
    back = enc.inverse_transform(matrix)
    for col in schema.categorical:
        assert (back[col] == table[col]).all()
    for col in schema.numeric:
        assert np.allclose(back[col].round(), table[col], atol=1)
