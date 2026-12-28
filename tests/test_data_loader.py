"""Tests for src/data_loader.py: the loader must refuse files with the wrong structure."""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_loader import SchemaError, load_processed_data, load_raw_data, validate_schema


def test_load_adds_transaction_id_in_original_order(tmp_path, make_transactions):
    raw = make_transactions(n_legit=40, n_fraud=10)
    path = tmp_path / "creditcard.csv"
    raw.to_csv(path, index=False)

    df = load_raw_data(path)

    assert df.columns[0] == "transaction_id"
    assert df["transaction_id"].tolist() == list(range(1, len(raw) + 1))
    assert list(df.columns[1:]) == config.EXPECTED_COLUMNS
    pd.testing.assert_series_equal(df["Amount"], raw["Amount"], check_names=True)


def test_load_uses_explicit_numeric_dtypes(tmp_path, make_transactions):
    path = tmp_path / "creditcard.csv"
    make_transactions(n_legit=20, n_fraud=5).to_csv(path, index=False)
    df = load_raw_data(path, add_transaction_id=False)
    assert (df.drop(columns="Class").dtypes == "float64").all()
    assert df["Class"].dtype == "int64"


def test_missing_file_gives_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_dataset.py"):
        load_raw_data(tmp_path / "nope.csv")


def test_missing_column_is_rejected(make_transactions):
    with pytest.raises(SchemaError, match="Missing columns"):
        validate_schema(make_transactions(n_legit=10, n_fraud=2).drop(columns="V7"))


def test_label_other_than_0_or_1_is_rejected(make_transactions):
    df = make_transactions(n_legit=10, n_fraud=2)
    df.loc[0, "Class"] = 2
    with pytest.raises(SchemaError, match="only 0 and 1"):
        validate_schema(df)


def test_text_in_numeric_column_is_rejected(tmp_path, make_transactions):
    df = make_transactions(n_legit=10, n_fraud=2).astype({"Amount": "object"})
    df.loc[3, "Amount"] = "ten dollars"
    path = tmp_path / "creditcard.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_raw_data(path)


def test_processed_file_missing_gives_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.data_cleaning"):
        load_processed_data(tmp_path / "missing.csv")


def test_integer_formatted_numbers_still_load_as_float(tmp_path, make_transactions):
    """Without explicit dtypes pandas would read whole-number columns as int64."""
    df = make_transactions(n_legit=20, n_fraud=5)
    df["Time"] = np.arange(len(df))          # written as 0, 1, 2, ... (no decimal point)
    df["V1"] = 1
    path = tmp_path / "creditcard.csv"
    df.to_csv(path, index=False)
    loaded = load_raw_data(path)
    assert loaded["Time"].dtype == "float64" and loaded["V1"].dtype == "float64"


def test_validate_schema_rejects_a_text_column(make_transactions):
    df = make_transactions(n_legit=10, n_fraud=2).astype({"Amount": "object"})
    df.loc[0, "Amount"] = "ten dollars"
    with pytest.raises(SchemaError, match="not numeric"):
        validate_schema(df)


@pytest.fixture
def processed_csv(tmp_path, make_transactions):
    from src import data_cleaning as dc
    raw = tmp_path / "creditcard.csv"
    make_transactions(n_legit=950, n_fraud=50, seed=2).to_csv(raw, index=False)
    out = tmp_path / "clean.csv"
    df, _ = dc.run_cleaning_pipeline(raw, save=True, processed_path=out,
                                     summary_path=tmp_path / "s.json", report_path=tmp_path / "r.md")
    return out, df


def test_processed_file_round_trip_keeps_types_and_splits(processed_csv):
    path, original = processed_csv
    loaded = load_processed_data(path)
    for col in ("is_exact_duplicate", "is_amount_outlier", "is_zero_amount"):
        assert loaded[col].dtype == bool
    assert loaded["feature_group_id"].dtype == "int64"
    assert (loaded["split"].to_numpy() == original["split"].to_numpy()).all()
    assert (loaded["time_split"].to_numpy() == original["time_split"].to_numpy()).all()


def test_raw_file_is_not_accepted_as_processed(tmp_path, make_transactions):
    path = tmp_path / "raw.csv"
    make_transactions(n_legit=10, n_fraud=2).to_csv(path, index=False)
    with pytest.raises(SchemaError, match="not a processed file"):
        load_processed_data(path)


def test_unknown_split_label_is_rejected(processed_csv):
    path, _ = processed_csv
    df = pd.read_csv(path)
    df.loc[0, "split"] = "Train"
    df.to_csv(path, index=False)
    with pytest.raises(SchemaError, match="unexpected values"):
        load_processed_data(path)
