"""Write FAKE claims-like data to Parquet.

Every value is invented, drawn from a seeded random generator. Member ids look like FAKE000123,
county codes like CTY007, diagnosis codes like DX0042 and procedure codes like PR007.
None of these are actual code sets.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("make_fake_data")

DEFAULT_ROWS = 200_000
DEFAULT_SEED = 20261217
MEAN_CLAIMS_PER_MEMBER = 10
N_COUNTIES = 88
N_DX_CODES = 2_000
N_PROC_CODES = 500
DX_ZIPF_EXPONENT = 1.1  # long tail: the last codes appear only a handful of times
PROC_ZIPF_EXPONENT = 0.8
ZERO_PAID_SHARE = 0.15
READMIT_RATE = 0.09
SEXES = np.array(["F", "M", "U"])
SEX_WEIGHTS = np.array([0.55, 0.44, 0.01])
PLAN_TYPES = np.array(["PLAN_A", "PLAN_B", "PLAN_C", "PLAN_D", "FFS"])
PLAN_WEIGHTS = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
POS_CODES = np.array(["11", "12", "21", "22", "23", "24", "31", "32", "81", "99"])
POS_WEIGHTS = np.array([0.40, 0.10, 0.12, 0.18, 0.08, 0.03, 0.02, 0.02, 0.03, 0.02])


def zipf_weights(n: int, exponent: float) -> np.ndarray:
    weights = 1.0 / np.arange(1, n + 1) ** exponent
    return weights / weights.sum()


def build_members(rng: np.random.Generator, n_members: int) -> pd.DataFrame:
    age_group = rng.choice(3, size=n_members, p=[0.40, 0.50, 0.10])
    low = np.array([0, 19, 65])[age_group]
    high = np.array([19, 65, 91])[age_group]
    counties = np.array([f"CTY{i:03d}" for i in range(N_COUNTIES)])
    return pd.DataFrame(
        {
            "member_id": [f"FAKE{i:06d}" for i in range(n_members)],
            "sex": rng.choice(SEXES, size=n_members, p=SEX_WEIGHTS),
            "age": rng.integers(low, high),
            "county_code": rng.choice(counties, size=n_members, p=zipf_weights(N_COUNTIES, 0.7)),
            "plan_type": rng.choice(PLAN_TYPES, size=n_members, p=PLAN_WEIGHTS),
        }
    )


def claim_member_index(rng: np.random.Generator, n_members: int, rows: int) -> np.ndarray:
    counts = rng.poisson(MEAN_CLAIMS_PER_MEMBER - 1, size=n_members) + 1
    index = np.repeat(np.arange(n_members), counts)
    if index.size < rows:
        index = np.concatenate([index, rng.integers(0, n_members, rows - index.size)])
    return rng.permutation(index)[:rows]  # shuffled, so a member's claims are not adjacent


def build_claims(rng: np.random.Generator, members: pd.DataFrame, rows: int) -> pd.DataFrame:
    claims = members.iloc[claim_member_index(rng, len(members), rows)].reset_index(drop=True)
    dx_index = rng.choice(N_DX_CODES, size=rows, p=zipf_weights(N_DX_CODES, DX_ZIPF_EXPONENT))
    proc_index = rng.choice(N_PROC_CODES, size=rows, p=zipf_weights(N_PROC_CODES, PROC_ZIPF_EXPONENT))
    months = np.arange(1, 13)
    month_weights = 1 + 0.2 * np.cos(2 * np.pi * (months - 1) / 12)

    log_cost = rng.normal(4.0, 0.8, N_PROC_CODES)[proc_index] + 0.5 * rng.standard_normal(rows)
    allowed = np.exp(log_cost)
    paid = allowed * rng.uniform(0.6, 1.0, rows)
    paid[rng.random(rows) < ZERO_PAID_SHARE] = 0.0

    risk = 1.0 + 1.5 * (claims["age"].to_numpy() >= 65) + 1.0 * (dx_index < 20)
    readmit_probability = READMIT_RATE * risk / risk.mean()

    claims["dx_primary"] = np.array([f"DX{i:04d}" for i in range(N_DX_CODES)])[dx_index]
    claims["proc_code"] = np.array([f"PR{i:03d}" for i in range(N_PROC_CODES)])[proc_index]
    claims["place_of_service"] = rng.choice(POS_CODES, size=rows, p=POS_WEIGHTS)
    claims["service_month"] = rng.choice(months, size=rows, p=month_weights / month_weights.sum())
    claims["paid_amount"] = paid.round(2)
    claims["allowed_amount"] = allowed.round(2)
    claims["readmit_flag"] = (rng.random(rows) < readmit_probability).astype("int64")
    return claims


def build_dataset(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_members = max(1, rows // MEAN_CLAIMS_PER_MEMBER)
    return build_claims(rng, build_members(rng, n_members), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/claims_fake.parquet"))
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    frame = build_dataset(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    LOG.info(
        "wrote %s rows, %s members to %s (paid==0: %.1f%%, readmit: %.1f%%, distinct dx: %s)",
        len(frame),
        frame["member_id"].nunique(),
        args.output,
        100 * (frame["paid_amount"] == 0).mean(),
        100 * frame["readmit_flag"].mean(),
        frame["dx_primary"].nunique(),
    )


if __name__ == "__main__":
    main()
