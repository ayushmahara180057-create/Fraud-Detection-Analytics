"""
Tests for src/data_cleaning.py.

Most tests use small artificial tables with planted problems (see conftest.py).
Each test is written so it FAILS if the behaviour it names is broken (this was checked
by deliberately breaking the code). The last group runs on the REAL dataset (skipped if
dataset/creditcard.csv is absent) and pins the key facts, so a future change cannot
silently alter them.
"""
import json
import re

import numpy as np
import pandas as pd
import pytest

from src import config
from src import data_cleaning as dc
from src.data_loader import V_COLUMNS


def with_ids(df):
    """Add transaction_id 1..n, as load_raw_data does."""
    return df.reset_index(drop=True).assign(transaction_id=lambda d: np.arange(1, len(d) + 1))


# ---------------------------------------------------------------- basic reports
def test_data_type_report_describes_every_column(make_transactions):
    df = make_transactions(n_legit=45, n_fraud=5)
    report = dc.data_type_report(df)
    assert list(report.index) == list(df.columns)
    assert report.loc["Class", "dtype"] == "int64" and report.loc["Amount", "dtype"] == "float64"
    assert report.loc["Class", "unique_values"] == 2
    assert (report["non_null"] == len(df)).all()


def test_missing_value_report_counts_nans(make_transactions):
    df = make_transactions(n_legit=95, n_fraud=5)
    df.loc[[1, 2, 3], "V12"] = np.nan
    report = dc.missing_value_report(df)
    assert report.loc["V12", "missing_count"] == 3
    assert report.loc["V12", "missing_pct"] == pytest.approx(3.0)
    assert report.index[0] == "V12"  # sorted, largest first


# ---------------------------------------------------------------- consistency checks
def test_consistency_checks_pass_on_clean_data(make_transactions):
    checks = dc.consistency_checks(with_ids(make_transactions()))
    assert checks["passed"].all(), checks
    assert len(checks) == 7


@pytest.mark.parametrize("break_data, rule", [
    (lambda d: d.assign(Amount=d["Amount"].where(d.index != 5, -1.0)), "Amount is never negative"),
    (lambda d: d.assign(Time=d["Time"].where(d.index != 0, -1.0)), "Time is never negative"),
    (lambda d: d.assign(Time=d["Time"][::-1].to_numpy()), "Time is in chronological order"),
    (lambda d: d.assign(Class=d["Class"].where(d.index != 4, 3)), "Class is 0 or 1"),
    (lambda d: d.assign(V3=d["V3"].where(d.index != 7, np.inf)), "No infinite values"),
    (lambda d: d.assign(V9=d["V9"].where(d.index != 2, np.nan)), "No missing values"),
    (lambda d: d.assign(transaction_id=d["transaction_id"].where(d.index != 9, 1)), "transaction_id is unique"),
])
def test_consistency_checks_catch_planted_problems(make_transactions, break_data, rule):
    checks = dc.consistency_checks(break_data(with_ids(make_transactions()))).set_index("check")
    assert not checks.loc[rule, "passed"]
    assert checks.loc[rule, "violations"] >= 1


# ---------------------------------------------------------------- duplicates
@pytest.fixture
def frame_with_duplicates(make_transactions):
    """Row 3 copied exactly; row 5 copied with a different Time (same features)."""
    df = make_transactions(n_legit=90, n_fraud=10)
    exact_copy = df.loc[[3]]
    later_copy = df.loc[[5]].assign(Time=df["Time"].max() + 10)
    return with_ids(pd.concat([df, exact_copy, later_copy], ignore_index=True))


def test_flag_duplicates_keeps_every_row(frame_with_duplicates):
    assert len(dc.flag_duplicates(frame_with_duplicates)) == len(frame_with_duplicates)


def test_only_the_extra_exact_copy_is_flagged(frame_with_duplicates):
    flagged = dc.flag_duplicates(frame_with_duplicates)
    n = len(flagged)
    assert flagged["is_exact_duplicate"].sum() == 1
    assert flagged.loc[n - 2, "is_exact_duplicate"]       # the appended exact copy
    assert not flagged.loc[3, "is_exact_duplicate"]       # the original stays unflagged
    assert not flagged.loc[n - 1, "is_exact_duplicate"]   # different Time -> not an exact copy


def test_same_features_at_different_time_share_a_group(frame_with_duplicates):
    flagged = dc.flag_duplicates(frame_with_duplicates)
    n = len(flagged)
    assert flagged.loc[5, "feature_group_id"] == flagged.loc[n - 1, "feature_group_id"]
    assert flagged.loc[3, "feature_group_id"] == flagged.loc[n - 2, "feature_group_id"]
    assert flagged["feature_group_id"].nunique() == n - 2


def test_duplicate_summary_counts(frame_with_duplicates):
    summary = dc.duplicate_summary(dc.flag_duplicates(frame_with_duplicates))
    assert summary["exact_duplicate_extra_copies"] == 1
    assert summary["rows_in_exact_duplicate_groups"] == 2
    assert summary["rows_after_dedup"] == len(frame_with_duplicates) - 1
    assert summary["feature_duplicate_extra_copies_ignoring_time"] == 2
    assert summary["feature_copies_at_different_time"] == 1
    assert summary["feature_groups_with_conflicting_labels"] == 0


def test_conflicting_labels_are_counted_and_kept_together(make_transactions):
    df = make_transactions(n_legit=300, n_fraud=40, seed=4)
    twin = df.loc[[0]].assign(Time=df["Time"].max() + 5, Class=1 - df.loc[0, "Class"])
    flagged = dc.flag_duplicates(with_ids(pd.concat([df, twin], ignore_index=True)))
    assert dc.duplicate_summary(flagged)["feature_groups_with_conflicting_labels"] == 1
    split = dc.split_data(flagged)
    assert split.iloc[0] == split.iloc[-1]


def test_duplicate_flags_do_not_depend_on_row_order(frame_with_duplicates):
    original = dc.flag_duplicates(frame_with_duplicates).set_index("transaction_id")
    shuffled = dc.flag_duplicates(frame_with_duplicates.sample(frac=1, random_state=3)).set_index("transaction_id")
    shuffled = shuffled.loc[original.index]
    assert shuffled["is_exact_duplicate"].equals(original["is_exact_duplicate"])
    assert shuffled["feature_group_id"].equals(original["feature_group_id"])


# ---------------------------------------------------------------- outliers
def test_iqr_bounds_on_known_values():
    low, high = dc.iqr_bounds(pd.Series([1, 2, 3, 4, 100]))
    assert (low, high) == (-1.0, 7.0)  # Q1=2, Q3=4, IQR=2 -> 2-3, 4+3


def test_amount_flags_do_not_remove_rows(make_transactions):
    df = make_transactions(n_legit=95, n_fraud=5)
    df.loc[0, "Amount"] = 0.0
    df.loc[1, "Amount"] = 1_000_000.0
    flagged, (low, high) = dc.flag_amount_outliers(df)
    assert len(flagged) == len(df)
    assert flagged.loc[0, "is_zero_amount"] and flagged["is_zero_amount"].sum() == 1
    assert flagged.loc[1, "is_amount_outlier"]
    assert high < 1_000_000.0


def test_outlier_impact_counts_lost_frauds():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 100, 2, 3], "B": [5, 5, 6, 5, 5, -50, 6],
                       "Class": [0, 0, 0, 0, 1, 1, 0]})
    per_col, summary = dc.outlier_impact(df, columns=["A", "B"])
    assert per_col.loc["A", "outlier_rows"] == 1 and per_col.loc["A", "frauds_in_outliers"] == 1
    assert per_col.loc["B", "outlier_rows"] == 1 and per_col.loc["B", "frauds_in_outliers"] == 1
    assert summary["rows_removed"] == 2
    assert summary["frauds_removed"] == 2 and summary["frauds_removed_pct"] == pytest.approx(100.0)


def test_outlier_impact_without_frauds_gives_none_not_nan():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 100], "Class": [0, 0, 0, 0, 0]})
    per_col, summary = dc.outlier_impact(df, columns=["A"])
    assert summary["frauds_removed_pct"] is None
    assert per_col.loc["A", "fraud_rate_outliers_pct"] == 0.0


# ---------------------------------------------------------------- class balance
def test_class_balance_and_always_legit_accuracy(make_transactions):
    cb = dc.class_balance(make_transactions(n_legit=990, n_fraud=10))
    assert cb["fraud"] == 10 and cb["legitimate"] == 990
    assert cb["fraud_pct"] == pytest.approx(1.0)
    assert cb["legit_per_fraud"] == pytest.approx(99.0)
    assert cb["always_legit_accuracy_pct"] == pytest.approx(99.0)


def test_class_balance_handles_no_fraud_and_empty_data(make_transactions):
    no_fraud = dc.class_balance(make_transactions(n_legit=50, n_fraud=0))
    assert no_fraud["legit_per_fraud"] is None and no_fraud["fraud_pct"] == 0.0
    empty = dc.class_balance(make_transactions(n_legit=50, n_fraud=0).iloc[0:0])
    assert empty["rows"] == 0 and empty["fraud_pct"] is None


# ---------------------------------------------------------------- main (random, grouped) split
@pytest.fixture
def flagged_for_split(make_transactions):
    df = make_transactions(n_legit=4_000, n_fraud=200, seed=1)
    # plant look-alike rows (same features, later time) and exact copies
    look_alikes = df.sample(150, random_state=1).assign(Time=lambda d: d["Time"] + 1)
    exact = df.sample(40, random_state=2)
    return dc.flag_duplicates(with_ids(pd.concat([df, look_alikes, exact], ignore_index=True)))


def test_split_labels_every_row_and_excludes_extra_copies(flagged_for_split):
    split = dc.split_data(flagged_for_split)
    assert split.notna().all()
    assert set(split.unique()) == {"train", "validation", "test", "excluded_duplicate"}
    assert (split == "excluded_duplicate").sum() == flagged_for_split["is_exact_duplicate"].sum()
    assert split[flagged_for_split["is_exact_duplicate"]].eq("excluded_duplicate").all()


def test_split_proportions(flagged_for_split):
    split = dc.split_data(flagged_for_split)
    shares = split[split != "excluded_duplicate"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.6, abs=0.02)
    assert shares["validation"] == pytest.approx(0.2, abs=0.02)
    assert shares["test"] == pytest.approx(0.2, abs=0.02)


def test_split_is_stratified_on_fraud_groups(flagged_for_split):
    """Counts, not rates: removing `stratify` shifts these counts by several groups."""
    df = flagged_for_split.assign(split=dc.split_data(flagged_for_split))
    used = df[df["split"] != "excluded_duplicate"]
    fraud_groups = used[used["Class"] == 1].groupby("split")["feature_group_id"].nunique()
    total = fraud_groups.sum()
    for part, share in {"train": 0.6, "validation": 0.2, "test": 0.2}.items():
        assert abs(fraud_groups[part] - share * total) <= 1, fraud_groups


def test_look_alike_rows_always_share_a_split(flagged_for_split):
    df = flagged_for_split.assign(split=dc.split_data(flagged_for_split))
    used = df[df["split"] != "excluded_duplicate"]
    # independent of the helper under test: every group must map to exactly one split
    assert used.groupby("feature_group_id")["split"].nunique().max() == 1
    assert dc.groups_shared_between_splits(df) == 0


def test_groups_shared_between_splits_detects_a_leak():
    leaky = pd.DataFrame({"feature_group_id": [1, 1, 2, 3, 3],
                          "split": ["train", "test", "train", "validation", "validation"]})
    assert dc.groups_shared_between_splits(leaky) == 1


def test_split_is_reproducible_and_seed_dependent(flagged_for_split):
    a = dc.split_data(flagged_for_split, random_state=42)
    b = dc.split_data(flagged_for_split, random_state=42)
    c = dc.split_data(flagged_for_split, random_state=7)
    assert a.equals(b)
    assert not a.equals(c)


def test_split_does_not_depend_on_row_order(flagged_for_split):
    base = flagged_for_split.assign(split=dc.split_data(flagged_for_split)).set_index("transaction_id")["split"]
    shuffled_raw = flagged_for_split.drop(columns=["is_exact_duplicate", "feature_group_id"]).sample(frac=1, random_state=9)
    shuffled = dc.flag_duplicates(shuffled_raw)
    shuffled_split = shuffled.assign(split=dc.split_data(shuffled)).set_index("transaction_id")["split"]
    assert shuffled_split.loc[base.index].equals(base)


def test_split_works_with_a_non_unique_index(flagged_for_split):
    expected = dc.split_data(flagged_for_split).to_numpy()
    odd_index = flagged_for_split.set_axis(np.zeros(len(flagged_for_split), dtype=int))
    assert (dc.split_data(odd_index).to_numpy() == expected).all()


def test_split_refuses_data_with_too_few_frauds(make_transactions):
    tiny = dc.flag_duplicates(with_ids(make_transactions(n_legit=200, n_fraud=3)))
    with pytest.raises(ValueError, match="at least"):
        dc.split_data(tiny)


def test_split_requires_duplicate_flags_and_valid_sizes(make_transactions, flagged_for_split):
    with pytest.raises(KeyError):
        dc.split_data(make_transactions())
    with pytest.raises(ValueError):
        dc.split_data(flagged_for_split, test_size=0.5, val_size=0.5)


def test_split_summary_counts_and_shares(flagged_for_split):
    df = flagged_for_split.assign(split=dc.split_data(flagged_for_split))
    summary = dc.split_summary(df)
    assert list(summary.index) == ["train", "validation", "test", "excluded_duplicate"]
    assert summary["rows"].sum() == len(df)
    assert summary["frauds"].sum() == df["Class"].sum()
    assert summary["share_of_rows_pct"].sum() == pytest.approx(100.0)
    assert summary.loc["train", "rows"] == (df["split"] == "train").sum()


# ---------------------------------------------------------------- chronological split
def test_time_split_is_chronological(flagged_for_split):
    df = flagged_for_split.assign(time_split=dc.time_split(flagged_for_split))
    t = df.groupby("time_split")["Time"].agg(["min", "max"])
    assert t.loc["train", "max"] <= t.loc["validation", "min"]
    assert t.loc["validation", "max"] <= t.loc["test", "min"]
    used = df[df["time_split"] != "excluded_duplicate"]["time_split"].value_counts(normalize=True)
    assert used["train"] == pytest.approx(0.6, abs=0.01) and used["test"] == pytest.approx(0.2, abs=0.01)
    assert df.loc[df["is_exact_duplicate"], "time_split"].eq("excluded_duplicate").all()


def test_nearby_train_fraud_pct_on_known_times():
    df = pd.DataFrame({
        "Time":  [100, 5_000, 130, 1_000, 9_000],
        "Class": [1,   0,     1,   0,     1],
        "split": ["train", "train", "test", "test", "test"],
    })
    result = dc.nearby_train_fraud_pct(df, window_seconds=60)
    assert result["test_frauds_pct"] == pytest.approx(50.0)   # t=130 is near t=100; t=9000 is not
    assert result["test_legitimate_pct"] == pytest.approx(0.0)


def test_day_shift_finds_the_feature_that_changes_between_days(make_transactions):
    df = make_transactions(n_legit=950, n_fraud=50, seed=6)
    df.loc[df["Time"] >= dc.SECONDS_PER_DAY, "V7"] += 3
    shift = dc.day_shift(df, top=3)
    assert shift.index[0] == "V7" and shift.loc["V7", "shift_in_std"] > 1


# ---------------------------------------------------------------- model inputs and leakage
def test_get_xy_returns_only_model_features(flagged_for_split):
    df = flagged_for_split.assign(split=dc.split_data(flagged_for_split), time_split=dc.time_split(flagged_for_split))
    X, y = dc.get_xy(df, "train")
    assert list(X.columns) == V_COLUMNS + ["Amount"]
    assert "Time" not in X.columns and "is_exact_duplicate" not in X.columns
    assert len(X) == len(y) == (df["split"] == "train").sum()
    X_t, _ = dc.get_xy(df, "test", column="time_split")
    assert len(X_t) == (df["time_split"] == "test").sum()
    with pytest.raises(ValueError):
        dc.get_xy(df, "everything")
    with pytest.raises(ValueError, match="No rows"):
        dc.get_xy(df.assign(split="Train"), "train")


def test_preprocessor_learns_from_training_rows_only(make_transactions):
    df = make_transactions(n_legit=950, n_fraud=50, seed=3)
    train, test = df.iloc[:800].copy(), df.iloc[800:].copy()
    test["V1"] += 25            # make "future" data look very different
    test["Amount"] *= 40

    pre = dc.build_preprocessor().fit(train)

    v_scaler = pre.named_transformers_["pca_features"]
    amount_scaler = pre.named_transformers_["amount"].named_steps["scale"]
    all_rows_v1_mean = pd.concat([train["V1"], test["V1"]]).mean()
    assert v_scaler.mean_[0] == pytest.approx(train["V1"].mean())
    assert v_scaler.mean_[0] != pytest.approx(all_rows_v1_mean)  # test rows did not leak in
    assert amount_scaler.mean_[0] == pytest.approx(np.log1p(train["Amount"]).mean())


def test_preprocessor_ignores_time_and_flags(make_transactions):
    df = dc.flag_duplicates(make_transactions(n_legit=190, n_fraud=10))
    df, _ = dc.flag_amount_outliers(df)
    pre = dc.build_preprocessor().fit(df)
    assert list(pre.get_feature_names_out()) == V_COLUMNS + ["Amount"]
    assert pre.transform(df).shape == (len(df), 29)


# ---------------------------------------------------------------- end-to-end on artificial data
def _strict_json(text):
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")
    return json.loads(text, parse_constant=reject)


def test_pipeline_writes_all_outputs(tmp_path, make_transactions):
    raw = tmp_path / "creditcard.csv"
    make_transactions(n_legit=1_900, n_fraud=100, seed=5).to_csv(raw, index=False)
    out_csv, out_json, out_md = tmp_path / "clean.csv", tmp_path / "summary.json", tmp_path / "report.md"

    df, summary = dc.run_cleaning_pipeline(raw, save=True, processed_path=out_csv,
                                           summary_path=out_json, report_path=out_md)

    saved = pd.read_csv(out_csv)
    assert len(saved) == len(df) == 2_000
    assert {"transaction_id", "is_exact_duplicate", "feature_group_id", "is_amount_outlier",
            "is_zero_amount", "split", "time_split"} <= set(saved.columns)
    data = _strict_json(out_json.read_text(encoding="utf-8"))   # no NaN / Infinity allowed
    assert data["rows_raw"] == 2_000
    # this artificial table has no duplicates, so there is no "excluded_duplicate" part
    assert [r["split"] for r in data["split"]] == ["train", "validation", "test"]
    assert [r["time_split"] for r in data["time_split"]] == ["train", "validation", "test"]
    report = out_md.read_text(encoding="utf-8")
    assert "# Data Quality Report" in report and "technically clean" in report
    assert not re.search(r"\bnan\b|\binf\b|\{|\}", report, flags=re.IGNORECASE)  # every placeholder filled
    for part in ("train", "validation", "test"):  # split tables are filled in
        assert re.search(rf"\| {part} \| [\d,]+ \| [\d,]+ \|", report)


def test_report_conclusion_follows_the_data(tmp_path, make_transactions):
    bad = make_transactions(n_legit=1_900, n_fraud=100, seed=5)
    bad.loc[10, "Amount"] = -5.0
    raw = tmp_path / "creditcard.csv"
    bad.to_csv(raw, index=False)
    out_md = tmp_path / "report.md"
    _, summary = dc.run_cleaning_pipeline(raw, save=True, processed_path=tmp_path / "c.csv",
                                          summary_path=tmp_path / "s.json", report_path=out_md)
    report = out_md.read_text(encoding="utf-8")
    assert "technically clean" not in report
    assert "FAILS these rules: Amount is never negative" in report
    lost = summary["delete_all_outliers_impact"]["frauds_removed_pct"]
    assert ("lose most of the cases" in report) == (lost >= 75)


# ---------------------------------------------------------------- facts about the REAL dataset
real_data = pytest.mark.skipif(not config.RAW_DATA_PATH.exists(), reason="dataset/creditcard.csv not downloaded")


@pytest.fixture(scope="module")
def real_result():
    return dc.run_cleaning_pipeline(save=False)


@real_data
def test_real_data_key_facts(real_result):
    df, s = real_result
    assert s["rows_raw"] == config.EXPECTED_ROWS
    assert s["class_balance_all_rows"]["fraud"] == config.EXPECTED_FRAUD_ROWS
    assert s["missing_values_total"] == 0
    assert all(c["passed"] for c in s["consistency_checks"])
    assert s["duplicates"]["exact_duplicate_extra_copies"] == 1_081
    assert s["duplicates"]["fraud_extra_copies"] == 19
    assert s["duplicates"]["frauds_after_dedup"] == 473
    assert s["duplicates"]["feature_groups_with_conflicting_labels"] == 0


@real_data
def test_real_data_main_split_is_pinned_and_leak_free(real_result):
    df, s = real_result
    used = df[df["split"] != "excluded_duplicate"]
    assert used.groupby("feature_group_id")["split"].nunique().max() == 1
    assert s["feature_groups_shared_between_splits"] == 0
    assert df.loc[df["is_exact_duplicate"], "split"].eq("excluded_duplicate").all()
    counts = {r["split"]: (r["rows"], r["frauds"]) for r in s["split"]}
    assert counts == PINNED_MAIN_SPLIT


@real_data
def test_real_data_time_split_is_pinned(real_result):
    _, s = real_result
    counts = {r["time_split"]: (r["rows"], r["frauds"]) for r in s["time_split"]}
    assert counts == PINNED_TIME_SPLIT


@real_data
def test_real_data_blind_outlier_removal_would_lose_most_fraud(real_result):
    _, s = real_result
    assert s["delete_all_outliers_impact"]["frauds_removed"] == 477
    assert s["amount"]["frauds_among_outliers"] == 91


# (rows, frauds) per part, recorded from the real data with RANDOM_STATE = 42.
PINNED_MAIN_SPLIT = {"train": (169_911, 283), "validation": (56_836, 95), "test": (56_979, 95),
                     "excluded_duplicate": (1_081, 19)}
PINNED_TIME_SPLIT = {"train": (170_236, 342), "validation": (56_745, 57), "test": (56_745, 74),
                     "excluded_duplicate": (1_081, 19)}


# ---------------------------------------------------------------- report robustness (added after the fix review)
def _run(tmp_path, df):
    raw = tmp_path / "creditcard.csv"
    df.to_csv(raw, index=False)
    out = {"processed_path": tmp_path / "c.csv", "summary_path": tmp_path / "s.json", "report_path": tmp_path / "r.md"}
    _, summary = dc.run_cleaning_pipeline(raw, save=True, **out)
    return summary, out["report_path"].read_text(encoding="utf-8")


def test_report_handles_data_covering_a_single_day(tmp_path, make_transactions):
    one_day = make_transactions(n_legit=1_900, n_fraud=100, seed=8)
    one_day["Time"] = np.sort(np.random.default_rng(8).uniform(0, 80_000, len(one_day))).round()
    summary, report = _run(tmp_path, one_day)
    assert summary["temporal_checks"]["day_shift_top_features"] == []
    assert "covers only one day" in report


def test_burst_and_day_sentences_follow_the_measurements(tmp_path, make_transactions):
    summary, report = _run(tmp_path, make_transactions(n_legit=1_900, n_fraud=100, seed=5))
    rnd = summary["temporal_checks"]["random_split"]
    burst = rnd["test_frauds_pct"] > rnd["test_legitimate_pct"] and rnd["test_frauds_pct"] > rnd["hour_shuffled_high_pct"]
    assert ("Fraud arrives in bursts" in report) == burst
    shift = summary["temporal_checks"]["day_shift_top_features"][0]["shift_in_std"]
    assert ("The features differ between the two days" in report) == (abs(shift) >= dc.DAY_SHIFT_MIN_STD)
    smallest = min(r["frauds"] for k in ("split", "time_split") for r in summary[k] if r[k] == "test")
    assert f"only **{smallest} frauds**" in report


def test_hour_shuffled_baseline_is_reproducible_and_bounded(flagged_for_split):
    df = flagged_for_split.assign(split=dc.split_data(flagged_for_split))
    a = dc.nearby_train_fraud_pct(df, hour_shuffle_draws=50)
    b = dc.nearby_train_fraud_pct(df, hour_shuffle_draws=50)
    assert a == b
    assert 0 <= a["hour_shuffled_low_pct"] <= a["hour_shuffled_frauds_pct"] <= a["hour_shuffled_high_pct"] <= 100


def test_time_split_look_alikes_are_counted(tmp_path, make_transactions):
    df = make_transactions(n_legit=1_900, n_fraud=100, seed=5)
    early = df[df["Time"] < 20_000].head(5)
    repeats = early.assign(Time=df["Time"].max() + 1)     # identical features, at the very end -> test part
    summary, report = _run(tmp_path, pd.concat([df, repeats], ignore_index=True))
    la = summary["time_split_look_alikes"]
    assert la["test_rows_with_features_seen_in_train"] >= 5
    assert la["feature_groups_shared_between_parts"] >= 5
    assert f"{la['test_rows_with_features_seen_in_train']:,} test rows" in report


def test_failed_report_writes_no_files(tmp_path, make_transactions, monkeypatch):
    def broken(summary):
        raise RuntimeError("report failed")
    monkeypatch.setattr(dc, "build_quality_report", broken)
    with pytest.raises(RuntimeError):
        _run(tmp_path, make_transactions(n_legit=1_900, n_fraud=100, seed=5))
    assert not (tmp_path / "c.csv").exists() and not (tmp_path / "s.json").exists()
