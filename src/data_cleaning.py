"""
Data quality checks, duplicate and outlier flagging, class-imbalance summary,
leakage-aware train / validation / test splits, and the preprocessing recipe.

Run the whole cleaning step from the project root:

    python -m src.data_cleaning

It writes:
    data/processed/transactions_clean.csv   every original row + quality flags + two split labels
    reports/data_quality_summary.json       every number computed here (machine-readable)
    reports/data_quality_report.md          the same numbers explained in plain English

Guiding principles (beginner notes)
-----------------------------------
* **Flag, don't silently delete.** This dataset has no missing or invalid values,
  so "cleaning" here is mostly about *deciding how to treat* duplicates and outliers.
  We add True/False columns that describe each row and keep every row, so nobody
  loses information they might need (for example the dashboard's loss totals).
* **Never delete outliers blindly.** In fraud data the unusual rows are often the
  very rows we are looking for. ``outlier_impact`` measures what deleting them would cost.
* **Who may influence what (data leakage rules).**
    - Fitted parameters (scaling statistics, SMOTE, model weights) come from TRAINING rows.
    - Model choice and the fraud-alert threshold come from VALIDATION rows.
    - TEST rows are used once, at the end, and influence nothing.
  These rules cover everything this project fits. One thing is outside our control:
  the publisher computed the PCA behind V1-V28 on all 284,807 rows (test rows included).
  It is unsupervised (no labels), so its effect should be small, but it is disclosed.
* **Random split != future.** The main split is a random sample of the same 48 hours,
  not "future" data. A chronological split (``time_split``) is kept alongside it, and
  later phases report both.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.data_loader import PROCESSED_PATH, SPLIT_VALUES, V_COLUMNS, load_raw_data

TARGET = config.TARGET_COLUMN
CONTENT_COLUMNS = config.EXPECTED_COLUMNS  # the 31 original columns (no transaction_id)

# Features a model may use. Raw `Time` is deliberately excluded: it means "seconds since
# the first transaction in this file", which has no meaning for a new transaction tomorrow.
# A time-of-day feature is derived from it later, in feature_engineering.py (Phase 5).
MODEL_FEATURES = V_COLUMNS + ["Amount"]

ALL_SPLIT_VALUES = SPLIT_VALUES                 # ("train", "validation", "test", "excluded_duplicate")
SPLIT_LABELS = ALL_SPLIT_VALUES[:3]
EXCLUDED_LABEL = ALL_SPLIT_VALUES[3]
SPLIT_COLUMNS = ("split", "time_split")
SECONDS_PER_DAY = 86_400
MIN_FRAUD_GROUPS = 10  # below this a stratified 3-way split cannot give every part some fraud
DAY_SHIFT_MIN_STD = 0.2  # a mean shift of at least 0.2 standard deviations counts as "the days differ"

SUMMARY_PATH = config.REPORTS_DIR / "data_quality_summary.json"
REPORT_PATH = config.REPORTS_DIR / "data_quality_report.md"


def _ratio(numerator: float, denominator: float, scale: float = 1.0) -> float | None:
    """numerator / denominator * scale, or None when the denominator is 0 (avoids NaN / inf)."""
    return float(numerator) / float(denominator) * scale if denominator else None


def _row_order(df: pd.DataFrame) -> np.ndarray:
    """Positions that sort the rows by transaction_id (original file order), so results
    never depend on how the DataFrame happens to be ordered."""
    key = df["transaction_id"].to_numpy() if "transaction_id" in df.columns else np.arange(len(df))
    return np.argsort(key, kind="stable")


# ---------------------------------------------------------------------------
# 1. Basic quality reports
# ---------------------------------------------------------------------------
def data_type_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: data type, non-null count and number of distinct values."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "unique_values": df.nunique(),
    })


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column, largest first."""
    counts = df.isna().sum()
    pct = counts / len(df) * 100 if len(df) else counts * 0.0
    return (pd.DataFrame({"missing_count": counts, "missing_pct": pct})
            .sort_values("missing_count", ascending=False))


def consistency_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Business-rule checks. Each row: rule, number of violating rows, passed?"""
    numeric = df.select_dtypes("number").to_numpy(dtype="float64")
    checks = [
        ("Amount is never negative", int((df["Amount"] < 0).sum())),
        ("Time is never negative", int((df["Time"] < 0).sum())),
        ("Time is in chronological order", int((df["Time"].diff() < 0).sum())),
        ("Class is 0 or 1", int((~df[TARGET].isin([0, 1])).sum())),
        ("No infinite values", int(np.isinf(numeric).sum())),
        ("No missing values", int(df.isna().sum().sum())),
    ]
    if "transaction_id" in df.columns:
        checks.append(("transaction_id is unique", int(df["transaction_id"].duplicated().sum())))
    out = pd.DataFrame(checks, columns=["check", "violations"])
    out["passed"] = out["violations"] == 0
    return out


# ---------------------------------------------------------------------------
# 2. Duplicates
# ---------------------------------------------------------------------------
def flag_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Add duplicate information WITHOUT removing any row.

    is_exact_duplicate : True for every copy after the first (lowest transaction_id) of a row
                         whose 31 original values, including Time, are all identical.
    feature_group_id   : the same number for every row with identical V1..V28 + Amount,
                         even at a different Time. The MAIN split (split_data) keeps each
                         group in one part, so it never tests on a copy of a training row.
                         The chronological split deliberately does not (see time_split).

    Both results are independent of the order of the rows in ``df``.
    """
    out = df.copy()
    order = _row_order(out)
    dup_in_order = out.iloc[order].duplicated(subset=CONTENT_COLUMNS, keep="first").to_numpy()
    is_dup = np.empty(len(out), dtype=bool)
    is_dup[order] = dup_in_order
    out["is_exact_duplicate"] = is_dup
    # sort=True numbers groups by their feature values, not by where they first appear.
    out["feature_group_id"] = out.groupby(MODEL_FEATURES, sort=True, dropna=False).ngroup().to_numpy() + 1
    return out


def duplicate_summary(df: pd.DataFrame) -> dict:
    """Counts that describe the duplicates (expects the columns added by flag_duplicates)."""
    extra = df["is_exact_duplicate"]
    fraud = df[TARGET] == 1
    labels_per_group = df.groupby("feature_group_id")[TARGET].nunique()
    feature_copies = df.duplicated(subset=MODEL_FEATURES, keep="first")
    return {
        "exact_duplicate_extra_copies": int(extra.sum()),
        "rows_in_exact_duplicate_groups": int(df.duplicated(subset=CONTENT_COLUMNS, keep=False).sum()),
        "fraud_extra_copies": int((extra & fraud).sum()),
        "fraud_rate_extra_copies_pct": _ratio((extra & fraud).sum(), extra.sum(), 100),
        "rows_after_dedup": int((~extra).sum()),
        "frauds_after_dedup": int((~extra & fraud).sum()),
        "feature_duplicate_extra_copies_ignoring_time": int(feature_copies.sum()),
        "feature_copies_at_different_time": int((feature_copies & ~extra).sum()),
        "feature_groups": int(df["feature_group_id"].nunique()),
        "feature_groups_with_conflicting_labels": int((labels_per_group > 1).sum()),
    }


# ---------------------------------------------------------------------------
# 3. Outliers
# ---------------------------------------------------------------------------
def iqr_bounds(values: pd.Series | pd.DataFrame, k: float = 1.5):
    """Tukey's rule: a value is an outlier if it is below Q1 - k*IQR or above Q3 + k*IQR."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def flag_amount_outliers(df: pd.DataFrame, k: float = 1.5) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Add descriptive flags for unusual amounts. No row is removed.

    is_amount_outlier : Amount outside the IQR fences
    is_zero_amount    : Amount == 0. The dataset does not say what these are; zero-value
                        authorisations are used in the industry to verify cards (and by
                        fraudsters to test stolen ones), but that is context, not a fact
                        about these rows.

    These flags describe the WHOLE dataset for EDA and the dashboard. They are never
    used as model features: their fences were computed with test rows included.
    """
    out = df.copy()
    low, high = iqr_bounds(out["Amount"], k)
    out["is_amount_outlier"] = (out["Amount"] < low) | (out["Amount"] > high)
    out["is_zero_amount"] = out["Amount"] == 0
    return out, (float(low), float(high))


def outlier_impact(df: pd.DataFrame, columns: list[str] | None = None, k: float = 1.5) -> tuple[pd.DataFrame, dict]:
    """What would we lose if we deleted IQR outliers?

    Returns a per-column table and a summary of deleting every row that is an outlier
    in ANY of the columns (the "blind cleaning" approach this project argues against).
    """
    columns = columns or MODEL_FEATURES
    low, high = iqr_bounds(df[columns], k)
    is_out = df[columns].lt(low, axis=1) | df[columns].gt(high, axis=1)
    fraud = df[TARGET] == 1

    rows = []
    for col in columns:
        mask = is_out[col]
        rows.append({
            "column": col,
            "outlier_rows": int(mask.sum()),
            "outlier_pct": _ratio(mask.sum(), len(df), 100),
            "frauds_in_outliers": int((mask & fraud).sum()),
            "fraud_rate_outliers_pct": _ratio((mask & fraud).sum(), mask.sum(), 100),
            "fraud_rate_others_pct": _ratio((~mask & fraud).sum(), (~mask).sum(), 100),
        })
    per_column = pd.DataFrame(rows).set_index("column")

    any_out = is_out.any(axis=1)
    summary = {
        "rule": f"row is an IQR outlier (k={k}) in any of {len(columns)} model features",
        "rows_removed": int(any_out.sum()),
        "rows_removed_pct": _ratio(any_out.sum(), len(df), 100),
        "frauds_removed": int((any_out & fraud).sum()),
        "frauds_removed_pct": _ratio((any_out & fraud).sum(), fraud.sum(), 100),
        "frauds_total": int(fraud.sum()),
    }
    return per_column, summary


# ---------------------------------------------------------------------------
# 4. Class imbalance
# ---------------------------------------------------------------------------
def class_balance(df: pd.DataFrame) -> dict:
    """Counts, fraud share, imbalance ratio and the accuracy of a useless 'always legitimate' model."""
    n = len(df)
    frauds = int(df[TARGET].sum())
    legit = n - frauds
    return {
        "rows": n,
        "legitimate": legit,
        "fraud": frauds,
        "fraud_pct": _ratio(frauds, n, 100),
        "legit_per_fraud": _ratio(legit, frauds),
        # A "model" that labels EVERY transaction legitimate catches zero fraud,
        # yet scores this accuracy - which is why accuracy alone is misleading here.
        "always_legit_accuracy_pct": _ratio(legit, n, 100),
    }


# ---------------------------------------------------------------------------
# 5. Splits
# ---------------------------------------------------------------------------
def _check_sizes(test_size: float, val_size: float) -> None:
    if not (0 < test_size < 1 and 0 < val_size < 1 and test_size + val_size < 1):
        raise ValueError("test_size and val_size must be between 0 and 1 and add up to less than 1.")


def _require_columns(df: pd.DataFrame, columns) -> None:
    for col in columns:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' missing - run flag_duplicates() first.")


def split_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2,
               random_state: int = config.RANDOM_STATE) -> pd.Series:
    """MAIN split: random, stratified and grouped. Labels each row 'train', 'validation',
    'test' or 'excluded_duplicate'.

    * Extra exact-duplicate copies are excluded, so one record is never counted twice.
    * Grouped: we split *feature groups* (rows with identical V1..V28 + Amount), not single
      rows, and every row follows its group, so the model is never tested on a copy of a
      row it was trained on.
    * Stratified: each part keeps (almost) the overall fraud share. A group counts as
      "fraud" if it contains a fraud row (in this dataset no group mixes labels).

    Important: this is a random sample of the SAME 48 hours, not "future" data. See
    ``time_split`` for the chronological alternative.
    The result does not depend on row order (groups are numbered by their values).
    """
    _require_columns(df, ("is_exact_duplicate", "feature_group_id"))
    _check_sizes(test_size, val_size)

    keep = ~df["is_exact_duplicate"].to_numpy()
    groups = df["feature_group_id"].to_numpy()[keep]
    labels = df[TARGET].to_numpy()[keep]
    group_is_fraud = pd.Series(labels, index=groups).groupby(level=0).max()  # sorted by group id

    n_fraud_groups = int(group_is_fraud.sum())
    if n_fraud_groups < MIN_FRAUD_GROUPS or len(group_is_fraud) - n_fraud_groups < MIN_FRAUD_GROUPS:
        raise ValueError(f"Need at least {MIN_FRAUD_GROUPS} fraud and {MIN_FRAUD_GROUPS} legitimate feature groups "
                         f"to make a stratified 3-way split (found {n_fraud_groups} fraud groups).")

    rest_groups, test_groups = train_test_split(
        group_is_fraud.index, test_size=test_size, stratify=group_is_fraud, random_state=random_state)
    train_groups, val_groups = train_test_split(
        rest_groups, test_size=val_size / (1 - test_size),
        stratify=group_is_fraud.loc[rest_groups], random_state=random_state)

    group_split = pd.concat([
        pd.Series("train", index=train_groups),
        pd.Series("validation", index=val_groups),
        pd.Series("test", index=test_groups),
    ])
    values = np.full(len(df), EXCLUDED_LABEL, dtype=object)
    values[keep] = group_split.reindex(groups).to_numpy()
    split = pd.Series(values, index=df.index, name="split")
    _assert_every_part_has_fraud(split, df[TARGET])
    return split


def time_split(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2) -> pd.Series:
    """CHRONOLOGICAL split: the earliest rows (by Time) are train, the next are validation,
    the latest are test. Extra exact-duplicate copies are excluded, as in ``split_data``.

    This imitates real use: a model is trained on the past and judged on what came after.
    Look-alike rows are NOT forced together here - seeing an identical transaction earlier
    is something that genuinely happens in production.
    """
    _require_columns(df, ("is_exact_duplicate",))
    _check_sizes(test_size, val_size)

    keep_pos = np.flatnonzero(~df["is_exact_duplicate"].to_numpy())
    tie_break = (df["transaction_id"].to_numpy() if "transaction_id" in df.columns else np.arange(len(df)))[keep_pos]
    ordered = keep_pos[np.lexsort((tie_break, df["Time"].to_numpy()[keep_pos]))]

    n = len(ordered)
    n_train = int(round(n * (1 - test_size - val_size)))
    n_val = int(round(n * val_size))
    values = np.full(len(df), EXCLUDED_LABEL, dtype=object)
    values[ordered[:n_train]] = "train"
    values[ordered[n_train:n_train + n_val]] = "validation"
    values[ordered[n_train + n_val:]] = "test"
    split = pd.Series(values, index=df.index, name="time_split")
    _assert_every_part_has_fraud(split, df[TARGET])
    return split


def _assert_every_part_has_fraud(split: pd.Series, target: pd.Series) -> None:
    for part in SPLIT_LABELS:
        mask = (split == part).to_numpy()
        if not mask.any() or target.to_numpy()[mask].sum() == 0:
            raise ValueError(f"{split.name}: the '{part}' part has no rows or no fraud - the data is too small "
                             "(or the frauds too concentrated in time) to split.")


def split_summary(df: pd.DataFrame, column: str = "split") -> pd.DataFrame:
    """Rows, frauds and fraud rate per split label (plus the Time range each part covers)."""
    grouped = df.groupby(column).agg(
        rows=(TARGET, "size"), frauds=(TARGET, "sum"), first_hour=("Time", "min"), last_hour=("Time", "max"))
    grouped["first_hour"] /= 3600
    grouped["last_hour"] /= 3600
    grouped["fraud_rate_pct"] = grouped["frauds"] / grouped["rows"] * 100
    grouped["share_of_rows_pct"] = grouped["rows"] / len(df) * 100
    order = [s for s in ALL_SPLIT_VALUES if s in grouped.index]
    return grouped.loc[order, ["rows", "frauds", "fraud_rate_pct", "share_of_rows_pct", "first_hour", "last_hour"]]


def groups_shared_between_splits(df: pd.DataFrame, column: str = "split") -> int:
    """How many feature groups appear in more than one of train/validation/test."""
    used = df[df[column].isin(SPLIT_LABELS)]
    return int((used.groupby("feature_group_id")[column].nunique() > 1).sum())


def _near(times: np.ndarray, reference_sorted: np.ndarray, window: float) -> np.ndarray:
    """For each time, is there a reference time within `window` seconds?"""
    pos = np.searchsorted(reference_sorted, times)
    left = reference_sorted[np.clip(pos - 1, 0, len(reference_sorted) - 1)]
    right = reference_sorted[np.clip(pos, 0, len(reference_sorted) - 1)]
    return np.minimum(np.abs(times - left), np.abs(right - times)) <= window


def nearby_train_fraud_pct(df: pd.DataFrame, column: str = "split", window_seconds: float = 60,
                           hour_shuffle_draws: int = 0, random_state: int = config.RANDOM_STATE) -> dict:
    """Share of TEST rows that occur within `window_seconds` of a TRAINING fraud.

    Fraud often comes in bursts (several attempts within seconds). If a random split puts
    some of a burst in train and the rest in test, the test score can look better than it
    would on genuinely new data.

    Two comparisons make the number meaningful:
    * test LEGITIMATE rows - how often any row is that close to a training fraud;
    * (optional) an hour-preserving baseline - training-fraud times moved to a random second
      within the SAME hour, `hour_shuffle_draws` times. Frauds also cluster in certain hours;
      this baseline shows how close test frauds would be from that hourly pattern alone.
      Only a share above this baseline points to bursts seconds apart.
    """
    train_fraud_times = np.sort(df.loc[(df[column] == "train") & (df[TARGET] == 1), "Time"].to_numpy())
    test = df[df[column] == "test"]
    result = {"test_frauds_pct": None, "test_legitimate_pct": None, "window_seconds": window_seconds,
              "hour_shuffled_frauds_pct": None, "hour_shuffled_low_pct": None, "hour_shuffled_high_pct": None}
    if len(train_fraud_times) == 0 or len(test) == 0:
        return result
    t = test["Time"].to_numpy()
    is_fraud = test[TARGET].to_numpy() == 1
    near = _near(t, train_fraud_times, window_seconds)
    result["test_frauds_pct"] = _ratio(near[is_fraud].sum(), is_fraud.sum(), 100)
    result["test_legitimate_pct"] = _ratio(near[~is_fraud].sum(), (~is_fraud).sum(), 100)

    if hour_shuffle_draws and is_fraud.any():
        rng = np.random.default_rng(random_state)
        hour_start = np.floor(train_fraud_times / 3600) * 3600
        draws = [100 * _near(t[is_fraud], np.sort(hour_start + rng.uniform(0, 3600, len(hour_start))),
                             window_seconds).mean() for _ in range(hour_shuffle_draws)]
        result["hour_shuffled_frauds_pct"] = float(np.mean(draws))
        result["hour_shuffled_low_pct"] = float(np.percentile(draws, 2.5))
        result["hour_shuffled_high_pct"] = float(np.percentile(draws, 97.5))
    return result


def day_shift(df: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """How much each V feature's average differs between day 1 and day 2 (in standard deviations).

    Uses no labels. A large shift means the features 'know' which day a row is from, so a
    random split (both days in train and test) is easier than predicting a new day.
    """
    rows = df[~df["is_exact_duplicate"]] if "is_exact_duplicate" in df.columns else df
    day2 = rows["Time"].to_numpy() >= SECONDS_PER_DAY
    if day2.all() or not day2.any():   # data covers only one day -> nothing to compare
        return pd.DataFrame(columns=["mean_day1", "mean_day2", "shift_in_std"], dtype="float64")
    means1, means2 = rows.loc[~day2, V_COLUMNS].mean(), rows.loc[day2, V_COLUMNS].mean()
    std = rows[V_COLUMNS].std()
    out = pd.DataFrame({"mean_day1": means1, "mean_day2": means2, "shift_in_std": (means2 - means1) / std})
    return out.reindex(out["shift_in_std"].abs().sort_values(ascending=False).index).head(top)


def get_xy(df: pd.DataFrame, split: str, column: str = "split") -> tuple[pd.DataFrame, pd.Series]:
    """Model inputs (X) and the actual label (y) for one part of a split."""
    if split not in SPLIT_LABELS:
        raise ValueError(f"split must be one of {SPLIT_LABELS}")
    if column not in SPLIT_COLUMNS:
        raise ValueError(f"column must be one of {SPLIT_COLUMNS}")
    part = df[df[column] == split]
    if part.empty:
        raise ValueError(f"No rows have {column} == '{split}'.")
    return part[MODEL_FEATURES], part[TARGET]


# ---------------------------------------------------------------------------
# 6. Preprocessing recipe (fitted later, on TRAINING rows only)
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Unfitted scaling recipe for the model features.

    * V1..V28: already centred by the publisher's PCA but with different spreads ->
      StandardScaler puts them on one scale, which helps Logistic Regression.
      (Disclosure: that PCA was fitted by the publisher on all rows, including rows that
      are now in our test set. It used no labels, and we cannot undo it.)
    * Amount: very right-skewed (most purchases are small, a few are huge) ->
      log(1 + Amount) compresses the extremes, then StandardScaler.

    Returned UNFITTED on purpose. Put it inside an sklearn Pipeline with the model, so
    ``pipeline.fit(X_train, y_train)`` learns means and spreads from training rows only.
    Tree models (Random Forest, XGBoost) do not need scaling, but it does not hurt them.
    """
    amount_pipeline = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [("pca_features", StandardScaler(), V_COLUMNS),
         ("amount", amount_pipeline, ["Amount"])],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# 7. Whole pipeline + outputs
# ---------------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Cannot serialise {type(obj)}")


def _records(table: pd.DataFrame, index_name: str) -> list[dict]:
    """DataFrame -> list of dicts with NaN replaced by None (keeps the JSON strictly valid)."""
    clean = table.reset_index().rename(columns={"index": index_name}).astype(object)
    return clean.where(pd.notna(clean), None).to_dict("records")


def run_cleaning_pipeline(raw_path: str | Path = config.RAW_DATA_PATH, save: bool = True,
                          processed_path: Path = PROCESSED_PATH, summary_path: Path = SUMMARY_PATH,
                          report_path: Path = REPORT_PATH) -> tuple[pd.DataFrame, dict]:
    """Load -> check -> flag -> split -> (save). Returns the flagged DataFrame and a summary dict."""
    df = load_raw_data(raw_path)
    summary: dict = {
        "source_file": Path(raw_path).name,
        "rows_raw": len(df),
        "columns_raw": len(CONTENT_COLUMNS),
        "dtypes": df[CONTENT_COLUMNS].dtypes.astype(str).value_counts().to_dict(),
        "missing_values_total": int(df.isna().sum().sum()),
        "time_hours_covered": float(df["Time"].max() / 3600),
    }

    summary["consistency_checks"] = consistency_checks(df).to_dict("records")

    df = flag_duplicates(df)
    summary["duplicates"] = duplicate_summary(df)

    df, (low, high) = flag_amount_outliers(df)
    amt, fraud, out = df["Amount"], df[TARGET] == 1, df["is_amount_outlier"]
    summary["amount"] = {
        "min": float(amt.min()), "max": float(amt.max()),
        "median": float(amt.median()), "mean": float(amt.mean()),
        "zero_amount_rows": int(df["is_zero_amount"].sum()),
        "zero_amount_frauds": int((df["is_zero_amount"] & fraud).sum()),
        "zero_amount_fraud_rate_pct": _ratio((df["is_zero_amount"] & fraud).sum(), df["is_zero_amount"].sum(), 100),
        "iqr_lower_fence": low, "iqr_upper_fence": high,
        "outlier_rows": int(out.sum()),
        "outlier_pct": _ratio(out.sum(), len(df), 100),
        "frauds_among_outliers": int((out & fraud).sum()),
        "frauds_among_outliers_pct_of_all_frauds": _ratio((out & fraud).sum(), fraud.sum(), 100),
        "fraud_rate_outliers_pct": _ratio((out & fraud).sum(), out.sum(), 100),
        "fraud_rate_non_outliers_pct": _ratio((~out & fraud).sum(), (~out).sum(), 100),
    }
    _, summary["delete_all_outliers_impact"] = outlier_impact(df)

    summary["class_balance_all_rows"] = class_balance(df)
    summary["class_balance_after_dedup"] = class_balance(df[~df["is_exact_duplicate"]])

    df["split"] = split_data(df)
    df["time_split"] = time_split(df)
    summary["split"] = _records(split_summary(df, "split"), "split")
    summary["time_split"] = _records(split_summary(df, "time_split"), "time_split")
    summary["feature_groups_shared_between_splits"] = groups_shared_between_splits(df, "split")
    ts_train_groups = set(df.loc[df["time_split"] == "train", "feature_group_id"])
    ts_test = df[df["time_split"] == "test"]
    seen_before = ts_test["feature_group_id"].isin(ts_train_groups)
    summary["time_split_look_alikes"] = {
        "feature_groups_shared_between_parts": groups_shared_between_splits(df, "time_split"),
        "test_rows_with_features_seen_in_train": int(seen_before.sum()),
        "frauds_among_them": int(ts_test.loc[seen_before, TARGET].sum()),
    }
    summary["temporal_checks"] = {
        "random_split": nearby_train_fraud_pct(df, "split", hour_shuffle_draws=200),
        "time_split": nearby_train_fraud_pct(df, "time_split"),
        "day_shift_top_features": _records(day_shift(df), "feature"),
    }
    summary["random_state"] = config.RANDOM_STATE

    if save:
        # Build every output in memory first, so a failure cannot leave a mix of new and stale files.
        report_text = build_quality_report(summary)
        summary_text = json.dumps(summary, indent=2, default=_json_default, allow_nan=False)
        Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)
        Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
        # allow_nan=False above: a NaN/inf would produce a file other tools cannot read -> fail loudly instead.
        Path(summary_path).write_text(summary_text, encoding="utf-8")
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(report_text, encoding="utf-8")
    return df, summary


def _fmt(value, spec: str, suffix: str = "") -> str:
    """Format a number, or 'n/a' when it could not be computed (None)."""
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


def write_quality_report(summary: dict, path: Path = REPORT_PATH) -> None:
    """Write the Markdown report for `summary` to `path`."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(build_quality_report(summary), encoding="utf-8")


def build_quality_report(summary: dict) -> str:
    """Turn the summary dict into Markdown. Every number AND every conclusion that depends
    on the data is derived from `summary`."""
    d, a, imp = summary["duplicates"], summary["amount"], summary["delete_all_outliers_impact"]
    cb, cbd = summary["class_balance_all_rows"], summary["class_balance_after_dedup"]
    tc = summary["temporal_checks"]

    checks = summary["consistency_checks"]
    check_rows = "\n".join(f"| {c['check']} | {c['violations']:,} | {'✅' if c['passed'] else '❌'} |" for c in checks)
    failed = [c["check"] for c in checks if not c["passed"]]
    if failed or summary["missing_values_total"]:
        check_conclusion = ("**Conclusion:** the file FAILS these rules: " + "; ".join(failed)
                            + ". They must be investigated before any analysis is trusted.")
    else:
        check_conclusion = ("**Conclusion:** the file is technically clean: no missing, invalid or out-of-range "
                            "values. The real cleaning decisions are about duplicates, outliers and class imbalance.")

    def split_rows(records, key):
        return "\n".join(
            f"| {s[key]} | {s['rows']:,} | {s['frauds']:,} | {_fmt(s['fraud_rate_pct'], '.3f', '%')} | "
            f"{_fmt(s['share_of_rows_pct'], '.1f', '%')} | {s['first_hour']:.1f}–{s['last_hour']:.1f} |"
            for s in records)

    dtypes = ", ".join(f"{n} × {t}" for t, n in summary["dtypes"].items())

    if a["iqr_lower_fence"] < a["min"]:
        fence_text = (f"above {a['iqr_upper_fence']:,.2f} (the lower fence, {a['iqr_lower_fence']:,.2f}, "
                      "is below the smallest amount, so only large amounts can be outliers)")
    else:
        fence_text = f"below {a['iqr_lower_fence']:,.2f} or above {a['iqr_upper_fence']:,.2f}"

    lost = imp["frauds_removed_pct"]
    if lost is None:
        loss_sentence = "There are no frauds in this file, so the loss cannot be measured."
    elif lost >= 75:
        loss_sentence = "With that broad rule, the analysis would lose most of the cases it exists to find."
    else:
        loss_sentence = f"With that broad rule, the analysis would lose {lost:.1f}% of the cases it exists to find."

    shift = tc["day_shift_top_features"][0] if tc["day_shift_top_features"] else None
    shift_text = (f"`{shift['feature']}` averages {shift['mean_day1']:+.2f} on day 1 and {shift['mean_day2']:+.2f} on day 2 "
                  f"({shift['shift_in_std']:+.2f} standard deviations)") if shift else "n/a"
    rnd, chrono = tc["random_split"], tc["time_split"]
    window = f"{rnd['window_seconds']:.0f} seconds"

    # --- 6b: look-alikes in the chronological split
    la = summary["time_split_look_alikes"]
    look_alike_text = (
        f"Unlike the main split, look-alike rows are **not** kept together here: "
        f"{la['test_rows_with_features_seen_in_train']:,} test rows ({la['frauds_among_them']:,} of them fraud) have exactly "
        "the same features as a training row. This is deliberate. An identical repeat of an earlier transaction (a "
        "recurring payment, for example) genuinely happens in production, so the chronological split leaves it in place. "
        "It is disclosed because, in a random split, the same overlap would be leakage.")

    # --- 6c: burst check, compared with legitimate rows AND an hour-preserving baseline
    rf, rl = rnd["test_frauds_pct"], rnd["test_legitimate_pct"]
    null_mid, null_lo, null_hi = (rnd["hour_shuffled_frauds_pct"], rnd["hour_shuffled_low_pct"],
                                  rnd["hour_shuffled_high_pct"])
    burst_found = rf is not None and rl is not None and rf > rl and (null_hi is None or rf > null_hi)
    if rf is None or rl is None:
        burst_text = "- **Fraud bursts:** cannot be measured (no frauds in the training or test part)."
    elif burst_found:
        baseline = (f" Part of that gap comes from frauds concentrating in certain hours: if the training-fraud times "
                    f"are moved to a random second within the same hour, the figure is about {null_mid:.1f}% (95% of "
                    f"200 draws between {null_lo:.1f}% and {null_hi:.1f}%). The observed {rf:.1f}% is above that range, "
                    "so frauds seconds apart (possibly the same attack) land on both sides of the split."
                    if null_mid is not None else " Parts of the same burst can sit on both sides of the split.")
        burst_text = (f"- **Fraud arrives in bursts.** With the random split, {rf:.1f}% of test frauds occur within "
                      f"{window} of a *training* fraud, against {rl:.1f}% of test legitimate rows.{baseline}")
    else:
        baseline = f", and an hour-preserving baseline of {null_mid:.1f}% (up to {null_hi:.1f}%)" if null_mid is not None else ""
        burst_text = (f"- **No clear burst effect.** {rf:.1f}% of test frauds occur within {window} of a training "
                      f"fraud, against {rl:.1f}% of test legitimate rows{baseline}.")
    cf = chrono["test_frauds_pct"]
    if cf is not None:
        burst_text += (f" With the chronological split the figure is {cf:.1f}%"
                       + (", because the validation period separates the training period from the test period."
                          if cf == 0 else "."))

    # --- 6c: day-to-day shift of the features (no labels used)
    shift_found = shift is not None and abs(shift["shift_in_std"]) >= DAY_SHIFT_MIN_STD
    if shift is None:
        day_text = "- **Day-to-day shift:** cannot be measured; the data covers only one day."
    elif shift_found:
        day_text = (f"- **The features differ between the two days.** For example, {shift_text}. A random split puts "
                    "both days into training *and* test, so the model never has to handle a day it has not seen. "
                    "A real deployment always does.")
    else:
        day_text = (f"- **No feature shifts by {DAY_SHIFT_MIN_STD} standard deviations or more between the two days** "
                    f"(largest: {shift_text}).")
    signals = int(burst_found) + int(shift_found)
    realism_intro = {
        2: "It is not \"future\" data, and two measurements suggest it may be easier than predicting genuinely new "
           "transactions:",
        1: "It is not \"future\" data, and one of the two measurements below suggests it may be easier than "
           "predicting genuinely new transactions:",
        0: "It is not \"future\" data, although neither measurement below shows that it is easier than predicting "
           "new transactions:",
    }[signals]

    # --- 6d: uncertainty, from the actual smallest test set
    test_frauds = [r["frauds"] for key in ("split", "time_split") for r in summary[key] if r[key] == "test"]
    smallest = min(test_frauds) if test_frauds else 0
    uncertainty_text = (f"The smallest test set has only **{smallest} frauds**, so a single score can move noticeably "
                        "by chance." if smallest < 500 else
                        f"The smallest test set has {smallest} frauds; scores are still reported with uncertainty.")

    text = f"""# Data Quality Report

*Generated by `python -m src.data_cleaning` from `{summary['source_file']}`. Every number and every
data-dependent conclusion below is computed from the data. Rerunning the script regenerates this file.*

## 1. Overview

| Item | Value |
|---|---|
| Rows | {summary['rows_raw']:,} |
| Original columns | {summary['columns_raw']} ({dtypes}) |
| Missing values | {summary['missing_values_total']:,} |
| Time span covered | {summary['time_hours_covered']:.1f} hours |
| Actual frauds (Class = 1) | {cb['fraud']:,} ({_fmt(cb['fraud_pct'], '.4f', '%')}) |

## 2. Consistency checks

| Rule | Violating rows | Passed |
|---|---|---|
{check_rows}

{check_conclusion}

## 3. Duplicates

| Measure | Count |
|---|---|
| Extra copies of an identical row (all 31 values equal, including Time) | {d['exact_duplicate_extra_copies']:,} |
| Rows involved in those duplicate groups | {d['rows_in_exact_duplicate_groups']:,} |
| Extra copies that are fraud | {d['fraud_extra_copies']:,} ({_fmt(d['fraud_rate_extra_copies_pct'], '.3f', '%')} of extra copies) |
| Rows / frauds if extra copies are ignored | {d['rows_after_dedup']:,} / {d['frauds_after_dedup']:,} |
| Extra copies with identical V1–V28 and Amount, ignoring Time (includes the exact copies above) | {d['feature_duplicate_extra_copies_ignoring_time']:,} |
| ... of which at a different Time | {d['feature_copies_at_different_time']:,} |
| Identical-feature groups whose rows have *different* labels | {d['feature_groups_with_conflicting_labels']:,} |

**Decision:** keep every row and add the flag `is_exact_duplicate`. We cannot prove whether an identical
record is a data-capture error or a genuine repeated transaction. So:

- **Business reporting** (counts, amounts, loss exposure in EDA, SQL and the dashboard) uses all rows, matching
  the published dataset, and shows deduplicated figures where they matter.
- **Modelling** excludes the extra copies, so one record is never counted twice. The random split also keeps rows
  with identical features in the same part, so the model is never tested on a copy of a training row.

## 4. Outliers

`Amount` ranges from {a['min']:,.2f} to {a['max']:,.2f} (median {a['median']:,.2f}, mean {a['mean']:,.2f}).
By Tukey's IQR rule, {a['outlier_rows']:,} rows ({_fmt(a['outlier_pct'], '.1f', '%')}) are amount outliers:
{fence_text}. They contain {a['frauds_among_outliers']:,} frauds ({_fmt(a['frauds_among_outliers_pct_of_all_frauds'], '.1f', '%')} of all frauds).
The fraud rate among them is {_fmt(a['fraud_rate_outliers_pct'], '.3f', '%')}, against
{_fmt(a['fraud_rate_non_outliers_pct'], '.3f', '%')} for the other rows.

**What blind cleaning would do:** applying the rule "{imp['rule']}" and deleting those rows would remove
{imp['rows_removed']:,} rows ({_fmt(imp['rows_removed_pct'], '.1f', '%')}) and
**{imp['frauds_removed']:,} of the {imp['frauds_total']:,} frauds ({_fmt(imp['frauds_removed_pct'], '.1f', '%')})**.
{loss_sentence}

Even the narrow rule, deleting only the `Amount` outliers, would remove {_fmt(a['frauds_among_outliers_pct_of_all_frauds'], '.1f', '%')} of the frauds.

**Decision:** keep all outliers. Add `is_amount_outlier` and `is_zero_amount` as descriptive flags for EDA and the
dashboard. There are {a['zero_amount_rows']:,} zero-amount rows, {a['zero_amount_frauds']:,} of them fraud
({_fmt(a['zero_amount_fraud_rate_pct'], '.2f', '%')}); the dataset does not say what zero-amount transactions are.
Extreme amounts are handled in models with a log transform, not by deletion.

## 5. Class imbalance

| | All rows | Extra duplicate copies ignored |
|---|---|---|
| Legitimate | {cb['legitimate']:,} | {cbd['legitimate']:,} |
| Fraud | {cb['fraud']:,} | {cbd['fraud']:,} |
| Fraud share | {_fmt(cb['fraud_pct'], '.4f', '%')} | {_fmt(cbd['fraud_pct'], '.4f', '%')} |
| Legitimate per fraud | {_fmt(cb['legit_per_fraud'], ',.0f', ' : 1')} | {_fmt(cbd['legit_per_fraud'], ',.0f', ' : 1')} |
| Accuracy of "always say legitimate" | {_fmt(cb['always_legit_accuracy_pct'], '.2f', '%')} | {_fmt(cbd['always_legit_accuracy_pct'], '.2f', '%')} |

A model that never detects a single fraud still scores {_fmt(cb['always_legit_accuracy_pct'], '.2f', '%')} accuracy.
So models are judged on precision, recall, F1, PR-AUC and ROC-AUC (Phase 5).

## 6. Train / validation / test splits

Who may influence what:
- **train**: fitted parameters (scaling statistics, SMOTE, model weights) are learned here.
- **validation**: model choice and the fraud-alert threshold are decided here.
- **test**: used once at the end; it influences nothing.

### 6a. Main split (`split`): random, stratified, grouped (seed {summary['random_state']})

| Part | Rows | Frauds | Fraud rate | Share of all rows | Hours covered |
|---|---|---|---|---|---|
{split_rows(summary['split'], 'split')}

Feature groups appearing in more than one part: **{summary['feature_groups_shared_between_splits']}**.

### 6b. Chronological split (`time_split`): train on the past, test on what came after

| Part | Rows | Frauds | Fraud rate | Share of all rows | Hours covered |
|---|---|---|---|---|---|
{split_rows(summary['time_split'], 'time_split')}

{look_alike_text}

### 6c. Is the random split realistic?

The random split samples train and test from the **same {summary['time_hours_covered']:.0f} hours**. {realism_intro}

{burst_text}

{day_text}

**Decision:** Phase 5 reports test performance on **both** splits. The chronological result is the more realistic
estimate for a bank deploying the model on future transactions.

### 6d. Uncertainty

{uncertainty_text} Phase 5 reports bootstrap confidence intervals, and differences smaller than that noise are
not treated as real.

## 7. Preprocessing

- `V1`–`V28`: standard scaling. They are already centred by the publisher's PCA, but have different spreads.
- `Amount`: `log(1 + Amount)`, then standard scaling. This handles the heavy right skew without deleting rows.
- Everything this project fits (scaling now, SMOTE and models later) is fitted on **training rows only**,
  inside an sklearn `Pipeline`.
- **Disclosure:** the publisher computed the PCA that produced `V1`–`V28` on all rows, including rows now in our
  validation and test parts. It used no labels and cannot be undone. Its effect is expected to be small, but test
  scores are not 100% free of shared information.
- Raw `Time` is **not** a model feature. It counts seconds since the first transaction in this file, which means
  nothing for a new transaction. A time-of-day feature is derived in Phase 5.
- The quality flags (`is_amount_outlier`, etc.) are **not** model features. Their fences were computed on all rows.

## 8. Rule for the next phase (EDA)

Exploratory analysis that could **guide modelling** (which features separate fraud, which transformations or new
features to try) uses **training rows only**. Business figures (counts, amounts, loss exposure) may use all rows,
but no modelling decision is taken from them.
"""
    return text


def main() -> None:
    df, summary = run_cleaning_pipeline()
    d, imp = summary["duplicates"], summary["delete_all_outliers_impact"]
    print(f"Rows: {summary['rows_raw']:,} | frauds: {summary['class_balance_all_rows']['fraud']:,}")
    print(f"Exact duplicate extra copies: {d['exact_duplicate_extra_copies']:,} "
          f"({d['fraud_extra_copies']} fraud) -> {d['frauds_after_dedup']} unique frauds")
    print(f"Deleting all IQR outliers would remove {imp['frauds_removed']} of {imp['frauds_total']} frauds")
    fmt = {"float_format": lambda v: f"{v:,.3f}"}
    print("\nMain split (random, grouped):\n" + split_summary(df, "split").to_string(**fmt))
    print("\nChronological split:\n" + split_summary(df, "time_split").to_string(**fmt))
    print(f"\nFeature groups shared between parts of the main split: {summary['feature_groups_shared_between_splits']}")
    print(f"Saved: {PROCESSED_PATH}\n       {SUMMARY_PATH}\n       {REPORT_PATH}")


if __name__ == "__main__":
    main()
