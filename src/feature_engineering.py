"""
Which columns a model may see, and how they are prepared.

Feature sets
------------
* ``base``  = V1..V28 + Amount. Used by every model that can be saved and deployed.
              Raw ``Time`` is left out on purpose: it means "seconds since the first row of this
              file", which says nothing about a transaction that happens tomorrow.
* ``base_plus_time`` = base + the ASSUMED hour of day (a whole hour, 0-23), as two numbers (sine and
              cosine) so that 23:00 and 00:00 are close together. It assumes the file starts at
              midnight, which the publisher does not state. Whole hours, not seconds: with only two
              days of data, second-level time would let a tree model memorise the exact minutes of
              fraud bursts it saw in training. It is used only in an experiment (the chronological
              validation and test rows contain no night hours, so it cannot be checked there) and is
              never part of the saved model.

Nothing here looks at the fraud label or at other rows, so building features cannot leak
information between train, validation and test. Fitted steps (scaling) live in the model
pipeline and therefore learn from training rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data_loader import V_COLUMNS

SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3_600
TIME_FEATURES = ["hour_sin", "hour_cos"]
FEATURE_SETS = {
    "base": V_COLUMNS + ["Amount"],
    "base_plus_time": V_COLUMNS + ["Amount"] + TIME_FEATURES,
}


def add_time_of_day(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with hour_sin / hour_cos of the whole assumed hour (assumes the file starts at midnight)."""
    if "Time" not in df.columns:
        raise KeyError("Column 'Time' is needed to derive the time-of-day features.")
    hour = np.floor((df["Time"].to_numpy(dtype=float) % SECONDS_PER_DAY) / SECONDS_PER_HOUR)
    angle = 2 * np.pi * hour / 24
    return df.assign(hour_sin=np.sin(angle), hour_cos=np.cos(angle))


def feature_frame(df: pd.DataFrame, feature_set: str = "base") -> pd.DataFrame:
    """The model input columns for one feature set (derived columns are added when needed)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {sorted(FEATURE_SETS)}")
    columns = FEATURE_SETS[feature_set]
    if any(c in TIME_FEATURES for c in columns) and not set(TIME_FEATURES) <= set(df.columns):
        df = add_time_of_day(df)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing input columns: {missing}")
    return df[columns]


def build_preprocessor(feature_set: str = "base") -> ColumnTransformer:
    """Unfitted scaling recipe (same as Phase 2's data_cleaning.build_preprocessor for the base set).

    * V1..V28 -> StandardScaler (equal footing for Logistic Regression).
    * Amount  -> log(1 + Amount), then StandardScaler (tames the long right tail).
    * hour_sin / hour_cos (only in base_plus_time) -> passed through; they are already in [-1, 1].
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {sorted(FEATURE_SETS)}")
    amount = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", StandardScaler())])
    parts = [("pca_features", StandardScaler(), V_COLUMNS), ("amount", amount, ["Amount"])]
    if feature_set == "base_plus_time":
        parts.append(("time_of_day", "passthrough", TIME_FEATURES))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
