"""
Loading the dataset safely.

Beginner note
-------------
Every later step (cleaning, EDA, SQL, models, dashboard) starts by loading data.
If the file were wrong - a missing column, text in a numeric column, a label
other than 0/1 - every number after that would be wrong too, often silently.
So this module does two jobs:

1. ``load_raw_data``  : read creditcard.csv with explicit data types and
                        check its structure before handing it to anyone.
2. ``load_processed_data`` : read the cleaned file that data_cleaning.py
                        produces, for use in later phases.

It also adds ``transaction_id``: the row's position in the original file
(1, 2, 3, ...). The dataset has no ID column, but SQL joins, the dashboard and
"which transaction was flagged?" questions all need a stable key. It is an
identifier only - it is never given to a model as a feature.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config

V_COLUMNS = [f"V{i}" for i in range(1, 29)]

# Explicit dtypes: pandas does not have to guess, and a text value in a
# numeric column raises an error immediately instead of silently creating
# an "object" column.
RAW_DTYPES = {"Time": "float64", **{c: "float64" for c in V_COLUMNS}, "Amount": "float64", "Class": "int64"}

PROCESSED_PATH = config.PROCESSED_DIR / "transactions_clean.csv"

# Columns added by data_cleaning.py, with the type each must have when re-loaded.
PROCESSED_DTYPES = {
    "transaction_id": "int64",
    "is_exact_duplicate": "bool",
    "feature_group_id": "int64",
    "is_amount_outlier": "bool",
    "is_zero_amount": "bool",
    "split": "str",
    "time_split": "str",
}
SPLIT_VALUES = ("train", "validation", "test", "excluded_duplicate")


class SchemaError(ValueError):
    """Raised when a DataFrame does not have the structure this project expects."""


def validate_schema(df: pd.DataFrame) -> None:
    """Check columns, numeric types and the 0/1 label. Raise SchemaError if anything is off."""
    missing = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing columns: {missing}")

    non_numeric = [c for c in config.EXPECTED_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise SchemaError(f"Columns that are not numeric: {non_numeric}")

    labels = set(df[config.TARGET_COLUMN].dropna().unique().tolist())
    if not labels.issubset({0, 1}):
        raise SchemaError(f"Class must contain only 0 and 1, found: {sorted(labels)}")


def load_raw_data(path: str | Path = config.RAW_DATA_PATH, add_transaction_id: bool = True) -> pd.DataFrame:
    """Read the original Kaggle CSV, validate it and (optionally) add ``transaction_id``.

    Parameters
    ----------
    path : location of creditcard.csv (defaults to dataset/creditcard.csv)
    add_transaction_id : add a 1-based row number from the original file as the first column

    Returns
    -------
    DataFrame with the 31 original columns (plus ``transaction_id``), rows in original order.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run  python scripts/download_dataset.py --download  "
            "or see dataset/README.md for the manual Kaggle download."
        )

    df = pd.read_csv(path, dtype=RAW_DTYPES)
    validate_schema(df)

    if add_transaction_id:
        df.insert(0, "transaction_id", pd.RangeIndex(1, len(df) + 1))
    return df


def load_processed_data(path: str | Path = PROCESSED_PATH) -> pd.DataFrame:
    """Read the cleaned dataset written by ``python -m src.data_cleaning`` and check that the
    columns it adds are present, correctly typed and contain only allowed values.

    Later phases must REUSE the saved split columns, never recompute them, so every phase
    evaluates on exactly the same rows.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run  python -m src.data_cleaning  first.")

    missing = [c for c in PROCESSED_DTYPES if c not in pd.read_csv(path, nrows=0).columns]
    if missing:
        raise SchemaError(f"{path.name} is not a processed file - missing columns: {missing}")

    df = pd.read_csv(path, dtype={**RAW_DTYPES, **PROCESSED_DTYPES})
    validate_schema(df)
    for col in ("split", "time_split"):
        unexpected = set(df[col].unique()) - set(SPLIT_VALUES)
        if unexpected:
            raise SchemaError(f"Column '{col}' has unexpected values: {sorted(unexpected)}")
    return df
