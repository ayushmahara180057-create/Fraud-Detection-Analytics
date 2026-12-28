"""Tests for src/feature_engineering.py."""
import numpy as np
import pandas as pd
import pytest

from src import data_cleaning as dc
from src import feature_engineering as fe
from src.data_loader import V_COLUMNS


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, 28)), columns=V_COLUMNS)
    df.insert(0, "Time", rng.integers(0, 172_800, 200).astype(float))
    df["Amount"] = rng.lognormal(3, 1, 200).round(2)
    df["Class"] = (rng.random(200) < 0.1).astype(int)
    return df


def test_base_features_exclude_time_and_label(frame):
    X = fe.feature_frame(frame)
    assert list(X.columns) == V_COLUMNS + ["Amount"]
    assert "Time" not in X.columns and "Class" not in X.columns


def test_time_of_day_uses_whole_assumed_hours_and_wraps_at_midnight():
    df = pd.DataFrame({"Time": [0.0, 3599.0, 3600.0, 86_400.0, 6 * 3600.0, 18 * 3600.0 + 59]})
    out = fe.add_time_of_day(df)
    assert out.loc[0, "hour_sin"] == out.loc[1, "hour_sin"] and out.loc[0, "hour_cos"] == out.loc[1, "hour_cos"]
    assert out.loc[2, "hour_sin"] != out.loc[0, "hour_sin"]                    # next hour differs
    assert out.loc[3, ["hour_sin", "hour_cos"]].tolist() == pytest.approx(out.loc[0, ["hour_sin", "hour_cos"]].tolist())
    assert out.loc[4, ["hour_sin", "hour_cos"]].tolist() == pytest.approx([1.0, 0.0], abs=1e-12)   # 06:00
    assert out.loc[5, ["hour_sin", "hour_cos"]].tolist() == pytest.approx([-1.0, 0.0], abs=1e-12)  # 18:00
    assert "hour_sin" not in df.columns                                         # input is not modified
    with pytest.raises(KeyError):
        fe.add_time_of_day(pd.DataFrame({"Amount": [1.0]}))


def test_feature_frame_adds_time_columns_only_for_the_time_set(frame):
    X = fe.feature_frame(frame, "base_plus_time")
    assert list(X.columns) == V_COLUMNS + ["Amount", "hour_sin", "hour_cos"]
    with pytest.raises(ValueError):
        fe.feature_frame(frame, "nope")
    with pytest.raises(KeyError, match="Missing"):
        fe.feature_frame(frame.drop(columns="V3"))


def test_base_preprocessor_equals_the_phase2_recipe(frame):
    a = fe.build_preprocessor("base").fit(fe.feature_frame(frame)).transform(fe.feature_frame(frame))
    b = dc.build_preprocessor().fit(frame[dc.MODEL_FEATURES]).transform(frame[dc.MODEL_FEATURES])
    assert np.allclose(a, b)


def test_preprocessor_learns_only_from_the_rows_it_is_fitted_on(frame):
    train, other = frame.iloc[:100], frame.iloc[100:].copy()
    other[V_COLUMNS] += 50                                        # wildly different rows must not move the scaler
    pre = fe.build_preprocessor("base").fit(fe.feature_frame(train))
    scaler = pre.named_transformers_["pca_features"]
    assert np.allclose(scaler.mean_, train[V_COLUMNS].mean().to_numpy())
    both = fe.build_preprocessor("base").fit(fe.feature_frame(pd.concat([train, other])))
    assert not np.allclose(scaler.mean_, both.named_transformers_["pca_features"].mean_)   # the check can tell the difference
    # scoring other rows uses the TRAIN statistics: the +50 shift shows up as huge standardised values
    assert pre.transform(fe.feature_frame(other))[:, :28].mean() > 10
    amount_scaler = pre.named_transformers_["amount"].named_steps["scale"]
    assert amount_scaler.mean_[0] == pytest.approx(np.log1p(train["Amount"]).mean())


def test_time_features_pass_through_unchanged(frame):
    X = fe.feature_frame(frame, "base_plus_time")
    out = fe.build_preprocessor("base_plus_time").fit(X).transform(X)
    assert np.allclose(out[:, -2:], X[["hour_sin", "hour_cos"]].to_numpy())
    with pytest.raises(ValueError):
        fe.build_preprocessor("nope")
