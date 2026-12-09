"""Column roles for the readmission table, shared by every generator and evaluator."""

from __future__ import annotations

from dataclasses import dataclass

TARGET = "readmit_30d"
POSITIVE_LABEL = "1"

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


@dataclass(frozen=True)
class Schema:
    """Immutable description of a tabular dataset: which columns are numeric, categorical, and the target."""

    numeric: tuple[str, ...] = NUMERIC_COLUMNS
    categorical: tuple[str, ...] = CATEGORICAL_COLUMNS
    target: str = TARGET
    target_labels: tuple[str, ...] = ("0", POSITIVE_LABEL)

    def __post_init__(self) -> None:
        overlap = set(self.numeric) & set(self.categorical)
        if overlap:
            raise ValueError(f"columns declared both numeric and categorical: {sorted(overlap)}")
        if self.target not in self.categorical:
            raise ValueError(f"target {self.target!r} must be a categorical column")

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    @property
    def feature_categoricals(self) -> tuple[str, ...]:
        return tuple(c for c in self.categorical if c != self.target)


DEFAULT_SCHEMA = Schema()
