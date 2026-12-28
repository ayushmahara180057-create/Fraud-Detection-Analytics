"""
Tests for src/eda.py.

Hand-built tables with known answers check each calculation; a small artificial
"processed" table checks charts, texts and the full run; the last group pins key facts of
the REAL data (skipped if the processed file is missing). Each test is meant to FAIL when the
behaviour in its name breaks (checked by deliberately breaking the code in memory).
"""
import copy
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from src import config
from src import data_cleaning as dc
from src import eda
from src.data_loader import PROCESSED_PATH


@pytest.fixture
def processed(make_transactions):
    """Artificial table with every column Phase 2 adds (flags + both splits)."""
    df = make_transactions(n_legit=3_800, n_fraud=200, seed=11)
    df.loc[df.index[:30], "Amount"] = 0.0                           # some zero amounts
    df = df.assign(transaction_id=np.arange(1, len(df) + 1))
    df = dc.flag_duplicates(df)
    df, _ = dc.flag_amount_outliers(df)
    df["split"] = dc.split_data(df)
    df["time_split"] = dc.time_split(df)
    return df


@pytest.fixture(scope="module")
def processed_eda(tmp_path_factory):
    """compute_eda on a fixed artificial table, computed once (bootstraps take a few seconds)."""
    from tests.conftest import _make_transactions
    df = _make_transactions(n_legit=3_800, n_fraud=200, seed=11)
    df.loc[df.index[:30], "Amount"] = 0.0
    df = dc.flag_duplicates(df.assign(transaction_id=np.arange(1, len(df) + 1)))
    df, _ = dc.flag_amount_outliers(df)
    df["split"], df["time_split"] = dc.split_data(df), dc.time_split(df)
    tables, summary = eda.compute_eda(df)
    return df, tables, summary


# ---------------------------------------------------------------- statistics helpers
def test_wilson_interval_known_values():
    lo, hi = eda.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = eda.wilson_interval(5, 10)
    assert lo == pytest.approx(1 - hi) and lo < 0.5 < hi
    assert eda.wilson_interval(0, 0) == (None, None)


def test_wilson_interval_narrows_with_more_data():
    small, large = eda.wilson_interval(2, 100), eda.wilson_interval(200, 10_000)
    assert (large[1] - large[0]) < (small[1] - small[0])


@pytest.mark.parametrize("low, high, expected", [(1.2, 3.0, "higher"), (0.2, 0.8, "lower"), (0.8, 1.5, "unclear"),
                                                 (None, 2.0, "unclear"), (float("nan"), 2.0, "unclear")])
def test_verdict_from_interval(low, high, expected):
    assert eda._verdict(low, high) == expected


def test_noise_baseline_for_correlations():
    assert eda.noise_mean_abs_r(205) == pytest.approx(0.0559, abs=1e-3)
    rng = np.random.default_rng(0)
    simulated = np.mean([abs(np.corrcoef(rng.normal(size=205), rng.normal(size=205))[0, 1]) for _ in range(2000)])
    assert simulated == pytest.approx(eda.noise_mean_abs_r(205), rel=0.1)


def test_ks_from_sorted_samples_matches_scipy():
    rng = np.random.default_rng(1)
    for _ in range(5):
        legit = np.round(rng.normal(size=2_000), 1)          # rounding creates ties
        fraud = np.round(rng.normal(0.7, 1.3, size=60), 1)
        ls = np.sort(legit)
        ecdf = np.searchsorted(ls, ls, side="right") / len(ls)
        assert eda._ks_sorted(ls, np.sort(fraud), ecdf) == pytest.approx(ks_2samp(legit, fraud).statistic)


# ---------------------------------------------------------------- scopes and derived columns
def test_modelling_sample_is_train_in_both_splits():
    df = pd.DataFrame({"split": ["train", "train", "test", "validation", "train"],
                       "time_split": ["train", "test", "train", "train", "excluded_duplicate"]})
    assert list(eda.modelling_sample(df).index) == [0]
    with pytest.raises(KeyError):
        eda.modelling_sample(df.drop(columns="time_split"))


def test_time_columns():
    out = eda.add_time_columns(pd.DataFrame({"Time": [0, 3599, 3600, 86_399, 86_400, 90_000]}))
    assert out["elapsed_hour"].tolist() == [0, 0, 1, 23, 24, 25]
    assert out["day"].tolist() == [1, 1, 1, 1, 2, 2]
    assert out["hour_of_day_assumed"].tolist() == [0, 0, 1, 23, 0, 1]


@pytest.mark.parametrize("amount, band", [
    (0.0, "0 (zero)"), (0.5, ">0 to 1"), (1.0, ">0 to 1"), (1.01, ">1 to 10"),
    (100.0, ">50 to 100"), (1000.0, ">500 to 1,000"), (1000.01, ">1,000"),
])
def test_amount_band_boundaries(amount, band):
    assert eda.amount_band(pd.Series([amount])).iloc[0] == band


def test_negative_amounts_are_rejected_not_hidden():
    with pytest.raises(ValueError, match="Negative"):
        eda.amount_band(pd.Series([-5.0, 0.0]))


# ---------------------------------------------------------------- business view
@pytest.fixture
def tiny():
    """10 transactions, 3 frauds; row 8 (a fraud of 2,000) is an exact-duplicate copy."""
    return pd.DataFrame({
        "Amount": [0.0, 0.5, 5, 20, 20, 200, 200, 600, 2_000, 2_000],
        "Class":  [1,   0,   0, 0,  0,  1,   0,   0,   1,     0],
        "Time":   [0, 10, 3_600, 3_700, 7_200, 7_300, 86_400, 90_000, 90_100, 172_000],
        "is_exact_duplicate": [False] * 8 + [True, False],
    })


def test_kpis_on_known_data(tiny):
    k = eda.kpis(tiny)
    assert k["transactions"] == 10 and k["fraud_transactions"] == 3
    assert k["fraud_rate_pct"] == pytest.approx(30.0)
    assert k["fraud_amount"] == pytest.approx(2_200.0)
    assert k["fraud_share_of_value_pct"] == pytest.approx(2_200 / 5_045.5 * 100)
    assert k["fraud_amount_median"] == pytest.approx(200.0)
    assert k["fraud_amount_mean"] == pytest.approx(2_200 / 3)
    assert k["legit_amount_mean"] == pytest.approx((0.5 + 5 + 20 + 20 + 200 + 600 + 2_000) / 7)
    assert k["fraud_transactions_dedup"] == 2 and k["fraud_amount_dedup"] == pytest.approx(200.0)


def test_amount_band_table_keeps_band_order_and_shares(tiny):
    t = eda.amount_band_table(tiny)
    assert list(t.index.astype(str)) == eda.AMOUNT_BAND_LABELS          # NOT alphabetical
    assert t.loc["0 (zero)", "frauds"] == 1 and t.loc["0 (zero)", "fraud_rate_pct"] == pytest.approx(100.0)
    assert t.loc[">1,000", "fraud_rate_pct"] == pytest.approx(50.0)
    assert t["share_of_frauds_pct"].sum() == pytest.approx(100.0)
    assert t["share_of_fraud_value_pct"].sum() == pytest.approx(100.0)
    assert t.loc[">1,000", "share_of_fraud_value_pct"] == pytest.approx(2_000 / 2_200 * 100)
    assert t.loc[">0 to 1", "lift"] == pytest.approx(0.0)
    assert t.loc["0 (zero)", "lift"] == pytest.approx(100 / 30)
    assert np.isnan(t.loc[">50 to 100", "fraud_rate_pct"])              # empty band: unknown, not 0%


def test_exact_one_check():
    df = pd.DataFrame({"Amount": [1.0, 1.0, 1.0, 0.5, 0.5, 2.0], "Class": [1, 1, 0, 0, 0, 1],
                       "Time": [0, 4_000, 8_000, 12_000, 16_000, 20_000]})
    out = eda.exact_one_check(df)
    assert out["exactly_1"]["transactions"] == 3 and out["exactly_1"]["frauds"] == 2
    assert out["between_0_and_1"]["fraud_rate_pct"] == pytest.approx(0.0)


def test_hourly_table_has_every_hour_and_unknown_rate_for_empty_hours(tiny):
    t = eda.hourly_table(tiny)
    assert list(t.index) == list(range(48))
    assert t["transactions"].sum() == len(tiny)
    assert t.loc[0, "frauds"] == 1 and t.loc[2, "frauds"] == 1
    assert t.loc[5, "transactions"] == 0 and np.isnan(t.loc[5, "fraud_rate_pct"]) and np.isnan(t.loc[5, "ci_high_pct"])


def test_hour_of_day_table_has_24_hours_at_most(tiny):
    t = eda.hour_of_day_table(tiny)
    assert set(t.index) <= set(range(24))
    assert t.loc[0, "transactions"] == 3        # Time 0, 10 and 86,400 are all hour 0


def test_fraud_value_concentration():
    df = pd.DataFrame({"Amount": [100, 50, 30, 20, 999], "Class": [1, 1, 1, 1, 0]})
    curve, summary = eda.fraud_value_concentration(df, top_shares=(0.25, 0.5))
    assert summary["top_25pct"]["frauds"] == 1
    assert summary["top_25pct"]["share_of_fraud_value_pct"] == pytest.approx(50.0)
    assert summary["top_25pct"]["smallest_amount_in_group"] == pytest.approx(100.0)
    assert summary["top_50pct"]["share_of_fraud_value_pct"] == pytest.approx(75.0)
    assert summary["top_50pct"]["smallest_amount_in_group"] == pytest.approx(50.0)
    assert curve["share_of_fraud_value_pct"].iloc[-1] == pytest.approx(100.0)
    assert curve["share_of_fraud_value_pct"].is_monotonic_increasing


def _hourly(transactions, frauds):
    return pd.DataFrame({"transactions": transactions, "frauds": frauds})


def test_quiet_hours_higher():
    q = eda.quiet_hours_comparison(_hourly([100, 100, 1000, 1000, 1000, 1000, 1000, 1000],
                                           [5, 5, 2, 2, 2, 2, 2, 2]), quantile=0.25, n_boot=500)
    assert q["quiet_hours"] == [0, 1]
    assert q["quiet"]["fraud_rate_pct"] == pytest.approx(5.0)
    assert q["other"]["fraud_rate_pct"] == pytest.approx(0.2)
    assert q["rate_ratio"] == pytest.approx(25.0)
    assert q["volume_ratio"] == pytest.approx(0.1)
    assert q["fraud_count_ratio"] == pytest.approx(2.5)
    assert q["direction"] == "higher" and q["rate_ratio_ci_low"] > 1


def test_quiet_hours_lower_and_unclear():
    lower = eda.quiet_hours_comparison(_hourly([100] * 4 + [1000] * 12, [0] * 4 + [50] * 12), n_boot=500)
    assert lower["direction"] == "lower"
    unclear = eda.quiet_hours_comparison(_hourly([100] * 4 + [1000] * 12,
                                                 [0, 2, 0, 7] + [40, 0, 0, 30, 0, 50, 0, 0, 60, 0, 30, 30]), n_boot=500)
    assert unclear["direction"] == "unclear"


def test_quiet_hours_ignore_empty_hours_and_include_the_threshold():
    q = eda.quiet_hours_comparison(_hourly([0, 100, 100, 500, 500, 500, 500, 500], [0, 1, 1, 1, 1, 1, 1, 1]),
                                   quantile=0.25, n_boot=200)
    assert 0 not in q["quiet_hours"]                       # an hour with no transactions is not "quiet"
    assert q["quiet_hours"] == [1, 2]                      # volume == threshold counts as quiet


def test_quiet_hours_report_each_day_separately():
    transactions = [100] * 3 + [1000] * 21 + [100] * 3 + [1000] * 21
    frauds = [1] * 3 + [2] * 21 + [6] * 3 + [2] * 21
    q = eda.quiet_hours_comparison(_hourly(transactions, frauds), quantile=0.1, n_boot=200)  # 6 of 48 hours are quiet
    assert q["quiet_hours"] == [0, 1, 2, 24, 25, 26]
    assert q["per_day"]["day_1"]["fraud_count_ratio"] == pytest.approx(0.5)
    assert q["per_day"]["day_2"]["fraud_count_ratio"] == pytest.approx(3.0)


def test_hour_bootstrap_interval_contains_the_estimate(processed):
    mask = (processed["Amount"] <= 1).to_numpy()
    lift = processed.loc[mask, "Class"].mean() / processed["Class"].mean()
    lo, hi = eda.lift_interval_hour_bootstrap(processed, mask, n_boot=500)
    assert lo <= lift <= hi
    assert eda.lift_interval_hour_bootstrap(processed, mask, n_boot=500) == (lo, hi)   # reproducible
    everything = np.ones(len(processed), dtype=bool)
    assert eda.lift_interval_hour_bootstrap(processed, everything, n_boot=200) == pytest.approx((1.0, 1.0))


@pytest.fixture
def segment_frame():
    """Exact boundaries for every segment definition."""
    rows = [  # Amount, Class, Time, feature_group_id, is_exact_duplicate
        (0.0, 1, 30_000, 1, False), (1.0, 0, 30_000, 2, False), (0.99, 0, 30_000, 3, False),
        (500.0, 0, 30_000, 4, False), (500.01, 1, 30_000, 5, False), (50.0, 0, 21_599, 6, False),
        (50.0, 0, 21_600, 7, False), (60.0, 0, 30_000, 8, False), (60.0, 0, 30_000, 8, True),
        (70.0, 0, 108_000, 9, False),
    ]
    return pd.DataFrame(rows, columns=["Amount", "Class", "Time", "feature_group_id", "is_exact_duplicate"])


def test_segment_definitions(segment_frame):
    seg = eda.segment_table(segment_frame, n_boot=100)
    n = seg["transactions"]
    assert n["Amount = 0"] == 1
    assert n["Amount > 0 and <= 1"] == 2                 # 1.00 and 0.99 included
    assert n["Amount > 500"] == 1                        # 500.00 excluded, 500.01 included
    assert n["Night 00:00-05:59 (assumed clock)"] == 1   # 21,599 s = 05:59:59; 21,600 s = 06:00 is day
    assert n["Night 00:00-05:59 (assumed clock)"] + n["Day 06:00-23:59 (assumed clock)"] == len(segment_frame)
    assert n["Features repeat another transaction"] == 2
    assert n["Exact duplicate record (extra copy)"] == 1
    assert seg.loc["Exact duplicate record (extra copy)", "kind"] == "data quality"
    assert seg.loc["Amount = 0", "share_of_frauds_pct"] == pytest.approx(50.0)
    assert seg.loc["Amount > 500", "share_of_fraud_value_pct"] == pytest.approx(100.0)
    assert (seg.drop(index="All transactions")["verdict"] == "too few frauds").all()     # 2 frauds in total


def test_segment_verdicts_follow_the_robust_interval(processed):
    seg = eda.segment_table(processed, n_boot=300)
    assert seg.loc["All transactions", "lift"] == pytest.approx(1.0)
    for name, row in seg.drop(index="All transactions").iterrows():
        if row["frauds"] < eda.MIN_SEGMENT_FRAUDS:
            assert row["verdict"] == "too few frauds"
        else:
            assert row["verdict"] == eda._verdict(row["lift_robust_low"], row["lift_robust_high"])
        assert row["significantly_higher"] == (row["verdict"] == "higher")
        assert row["significantly_lower"] == (row["verdict"] == "lower")
        if row["ci_low_pct"] is not None and not np.isnan(row["ci_low_pct"]):
            overall = processed["Class"].mean() * 100
            assert row["lift_robust_low"] <= row["ci_low_pct"] / overall + 1e-9    # never narrower than Wilson
            assert row["lift_robust_high"] >= row["ci_high_pct"] / overall - 1e-9


def test_a_clearly_safer_segment_is_labelled_lower():
    rng = np.random.default_rng(3)
    n = 20_000
    risky = rng.random(n) < 0.2
    df = pd.DataFrame({"Amount": np.where(risky, 1.0, 50.0), "Time": np.sort(rng.uniform(0, 172_800, n)),
                       "Class": np.where(risky, rng.random(n) < 0.05, rng.random(n) < 0.002).astype(int)})
    seg = eda.segment_table(df, n_boot=300)
    assert seg.loc["Amount > 0 and <= 1", "verdict"] == "higher"
    big = df["Amount"] > 1
    assert big.sum() > 0
    table = eda.segment_table(df.assign(Amount=np.where(risky, 1.0, 600.0)), n_boot=300)
    assert table.loc["Amount > 500", "verdict"] == "lower" and table.loc["Amount > 500", "significantly_lower"]


def test_duplicate_record_stats_count_each_record_once():
    base = {c: 0.0 for c in config.EXPECTED_COLUMNS}
    rows = [dict(base, Amount=1.0, Class=1)] * 3 + [dict(base, Amount=2.0, Class=0)] * 2 + [dict(base, Amount=3.0, Class=0)]
    stats = eda.duplicate_record_stats(pd.DataFrame(rows))
    assert stats["duplicated_records"] == 2 and stats["fraud_records"] == 1
    assert stats["fraud_rate_pct"] == pytest.approx(50.0)


# ---------------------------------------------------------------- modelling view
@pytest.fixture
def separable():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(500), np.ones(50)].astype(int)
    return pd.DataFrame({"higher": np.r_[rng.normal(0, 1, 500), rng.normal(10, 1, 50)],
                         "lower": np.r_[rng.normal(0, 1, 500), rng.normal(-10, 1, 50)],
                         "noise": rng.normal(0, 1, 550), "Class": y,
                         "Time": np.r_[rng.uniform(0, 172_800, 500), np.arange(50) * 3_000.0]})


def test_feature_separation_direction_folding_and_sign(separable):
    sep = eda.feature_separation(separable, ["noise", "higher", "lower"])
    assert set(sep.index[:2]) == {"higher", "lower"} and sep.index[2] == "noise"
    for col, direction, sign in (("higher", "higher in fraud", 1), ("lower", "lower in fraud", -1)):
        assert sep.loc[col, "ks"] == pytest.approx(1.0) and sep.loc[col, "auc"] == pytest.approx(1.0)
        assert sep.loc[col, "direction"] == direction
        assert np.sign(sep.loc[col, "corr_with_class"]) == sign
    assert sep.loc["noise", "ks"] < 0.3 and 0.5 <= sep.loc["noise", "auc"] < 0.65
    assert list(sep["ks_rank"]) == [1, 2, 3] and sep.loc["noise", "auc_rank"] == 3
    with pytest.raises(ValueError):
        eda.feature_separation(separable[separable["Class"] == 0], ["noise"])


def test_ks_rank_stability(separable):
    st = eda.ks_rank_stability(separable, ["noise", "higher"], n_boot=50)
    assert st.loc["higher", "share_rank_1"] == pytest.approx(1.0)
    assert st.loc["higher", "rank_p05"] == 1 and st.loc["noise", "rank_p95"] == 2
    assert st.equals(eda.ks_rank_stability(separable, ["noise", "higher"], n_boot=50))    # reproducible


def test_amount_feature_correlation_sorted_by_strength():
    rng = np.random.default_rng(4)
    amount = rng.normal(size=2_000)
    df = pd.DataFrame({f"V{i}": rng.normal(size=2_000) for i in range(1, 29)})
    df["V5"] = -0.9 * amount + rng.normal(scale=0.3, size=2_000)
    df["V9"] = 0.4 * amount + rng.normal(size=2_000)
    corr = eda.amount_feature_correlation(df.assign(Amount=amount))
    assert list(corr.index[:2]) == ["V5", "V9"] and corr["V5"] < -0.8 and corr["V9"] > 0.2
    assert corr.abs().is_monotonic_decreasing


def test_within_class_correlation_and_strength_rule():
    sample = pd.DataFrame({"a": [1, 2, 3, 4, 1, 2, 3, 4], "b": [1, 2, 3, 4, 4, 3, 2, 1],
                           "Class": [0, 0, 0, 0, 1, 1, 1, 1]})
    legit, fraud = eda.within_class_correlation(sample, ["a", "b"])
    assert legit.loc["a", "b"] == pytest.approx(1.0) and fraud.loc["a", "b"] == pytest.approx(-1.0)
    assert eda.mean_abs_offdiag(fraud) == pytest.approx(1.0)
    assert eda.strong_fraud_correlation(0.74, 0.07, 205)
    assert not eda.strong_fraud_correlation(0.11, 0.02, 81)     # within noise for 81 frauds
    assert not eda.strong_fraud_correlation(0.74, 0.50, 205)    # not clearly above legitimate


# ---------------------------------------------------------------- leakage guard
def test_modelling_view_uses_only_rows_trained_on_in_both_splits(processed, monkeypatch):
    seen = {}
    for name in ("feature_separation", "within_class_correlation", "ks_rank_stability", "amount_feature_correlation"):
        real = getattr(eda, name)

        def spy(sample, *args, _real=real, _name=name, **kwargs):
            seen[_name] = sample.index
            return _real(sample, *args, **kwargs)
        monkeypatch.setattr(eda, name, spy)
    tables, summary = eda.compute_eda(processed)
    allowed = set(eda.modelling_sample(processed).index)
    assert set(seen) == {"feature_separation", "within_class_correlation", "ks_rank_stability", "amount_feature_correlation"}
    for name, index in seen.items():
        assert set(index) <= allowed, name
    assert set(tables["sample"].index) == allowed                 # data behind the distribution chart
    assert tables["top4"] == list(tables["separation"].index[:4])
    expected_quiet = eda.quiet_hours_comparison(eda.hourly_table(eda.modelling_sample(processed)))
    assert summary["quiet_hours_training_rows"] == expected_quiet           # evidence later phases rely on
    assert set(tables["segments_train"]["transactions"].index) and \
        tables["segments_train"].loc["All transactions", "transactions"] == len(allowed)


def test_compute_eda_refuses_too_few_training_frauds(processed):
    few = processed[~((processed["Class"] == 1) & (processed["split"] == "train") & (processed["time_split"] == "train"))]
    with pytest.raises(ValueError, match="only 0 frauds"):
        eda.compute_eda(few)


# ---------------------------------------------------------------- chart titles are computed
def test_chart_titles_state_the_computed_answers(processed_eda):
    df, tables, summary = processed_eda
    figures = eda.build_figures(df, tables, summary)
    try:
        title = {name: fig._suptitle.get_text() for name, fig in figures.items()}
        share = (df.loc[df["Class"] == 1, "Amount"] <= 1).mean()
        assert title["03_amount_distribution"].startswith(f"{share:.0%} of frauds")
        riskiest = tables["bands"]["fraud_rate_pct"].idxmax()
        assert f"'{riskiest}'" in title["03_amount_bands"]
        seg = tables["segments"]
        robust = seg[(seg["verdict"] == "higher") & (seg["kind"] == "monitoring")]
        expected = f"'{robust['lift'].idxmax()}'" if len(robust) else "No monitoring segment is robustly riskier"
        assert expected in title["03_segment_lift"]
        q = summary["quiet_hours"]
        word = {"higher": "is higher", "lower": "is lower", "unclear": "is not clearly different"}[q["direction"]]
        assert word in title["03_hourly_patterns"]
        assert title["03_feature_separation"].startswith(f"{tables['separation'].index[0]} separates fraud best")
        strong = eda.strong_fraud_correlation(eda.mean_abs_offdiag(tables["corr_fraud"]),
                                              eda.mean_abs_offdiag(tables["corr_legit"]),
                                              summary["scope"]["modelling_frauds"])
        assert ("move together in fraud" in title["03_within_class_correlation"]) == strong
    finally:
        for fig in figures.values():
            plt.close(fig)


def test_failed_chart_closes_the_others(processed_eda, monkeypatch):
    df, tables, summary = processed_eda
    plt.close("all")

    def boom(*args, **kwargs):
        raise RuntimeError("chart failed")
    monkeypatch.setattr(eda, "plot_segment_lift", boom)
    with pytest.raises(RuntimeError):
        eda.build_figures(df, tables, summary)
    assert plt.get_fignums() == []


# ---------------------------------------------------------------- findings text follows the data
def _findings(summary, **changes):
    s = copy.deepcopy(summary)
    for path, value in changes.items():
        target = s
        keys = path.split("__")
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return eda.build_findings(s)


def test_findings_time_sentences_follow_the_measurements(processed_eda):
    _, _, summary = processed_eda
    for direction in ("higher", "lower", "unclear"):
        word = {"higher": "higher", "lower": "lower", "unclear": "not clearly different"}[direction]
        assert f"The rate is **{word}**" in _findings(summary, quiet_hours__direction=direction)
    differ = _findings(summary, quiet_hours__per_day={"day_1": {"fraud_count_ratio": 0.7, "quiet_frauds_per_hour": 1,
                                                                "other_frauds_per_hour": 1},
                                                      "day_2": {"fraud_count_ratio": 1.5, "quiet_frauds_per_hour": 1,
                                                                "other_frauds_per_hour": 1}})
    same = _findings(summary, quiet_hours__per_day={"day_1": {"fraud_count_ratio": 1.2, "quiet_frauds_per_hour": 1,
                                                              "other_frauds_per_hour": 1},
                                                    "day_2": {"fraud_count_ratio": 1.5, "quiet_frauds_per_hour": 1,
                                                              "other_frauds_per_hour": 1}})
    assert "behave differently" in differ and "behave differently" not in same
    blind = _findings(summary, night_rows_in_holdouts={"split_validation": 5, "split_test": 5,
                                                       "time_split_validation": 0, "time_split_test": 0})
    covered = _findings(summary, night_rows_in_holdouts={"split_validation": 5, "split_test": 5,
                                                         "time_split_validation": 3, "time_split_test": 0})
    assert "**cannot** tell" in blind and "**cannot** tell" not in covered


def test_findings_feature_sentences_follow_the_measurements(processed_eda):
    _, _, summary = processed_eda
    strong = _findings(summary, within_class_correlation__mean_abs_corr_fraud=0.9,
                       within_class_correlation__mean_abs_corr_legit=0.05, scope__modelling_frauds=500)
    weak = _findings(summary, within_class_correlation__mean_abs_corr_fraud=0.1,
                     within_class_correlation__mean_abs_corr_legit=0.05, scope__modelling_frauds=50)
    assert "partly carry the *same* signal" in strong and "not clearly beyond noise" in weak
    findings = eda.build_findings(summary)
    assert f"**{summary['feature_separation'][0]['feature']}** separates fraud best" in findings


# ---------------------------------------------------------------- full run on artificial data
def _strict_json(text):
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")
    return json.loads(text, parse_constant=reject)


def test_run_eda_writes_charts_summary_and_findings(tmp_path, processed):
    plt.close("all")
    figures = tmp_path / "figures"
    eda.run_eda(save=True, df=processed, figures_dir=figures, summary_path=tmp_path / "s.json",
                findings_path=tmp_path / "f.md")
    names = sorted(p.stem for p in figures.glob("*.png"))
    assert names == sorted(["03_amount_distribution", "03_amount_bands", "03_hourly_patterns",
                            "03_fraud_value_concentration", "03_segment_lift", "03_feature_separation",
                            "03_amount_feature_correlation", "03_top_feature_distributions",
                            "03_within_class_correlation"])
    assert not list(tmp_path.rglob("*.tmp*"))                      # no staging files left behind
    assert plt.get_fignums() == []                                  # every figure closed
    data = _strict_json((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert data["scope"]["modelling_rows"] == len(eda.modelling_sample(processed))
    findings = (tmp_path / "f.md").read_text(encoding="utf-8")
    assert "## 1. How big is the problem?" in findings
    assert not re.search(r"\bnan\b|\binf\b|\{|\}", findings, flags=re.IGNORECASE)


def test_findings_survive_an_empty_band(tmp_path, processed):
    no_zero = processed[processed["Amount"] > 0]          # the '0 (zero)' band is now empty
    eda.run_eda(save=True, df=no_zero, figures_dir=tmp_path / "f", summary_path=tmp_path / "s.json",
                findings_path=tmp_path / "f.md")
    assert "| 0 (zero) | 0 | 0 | n/a" in (tmp_path / "f.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- facts about the REAL data
real = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="run python -m src.data_cleaning first")


@pytest.fixture(scope="module")
def real_summary():
    from src.data_loader import load_processed_data
    _, summary = eda.compute_eda(load_processed_data())
    return summary


@real
def test_real_kpis(real_summary):
    k = real_summary["kpis"]
    assert k["transactions"] == config.EXPECTED_ROWS and k["fraud_transactions"] == config.EXPECTED_FRAUD_ROWS
    assert k["fraud_amount"] == pytest.approx(60_127.97, abs=0.01)
    assert k["fraud_amount_dedup"] == pytest.approx(58_591.39, abs=0.01)
    assert real_summary["scope"]["modelling_rows"] == 101_852 and real_summary["scope"]["modelling_frauds"] == 205


@real
def test_real_patterns(real_summary):
    assert [b["band"] for b in real_summary["amount_bands"]] == eda.AMOUNT_BAND_LABELS
    sep = real_summary["feature_separation"]
    assert sep[0]["feature"] == "V14"                                       # robust leader
    assert {s["feature"] for s in sep[:6]} == {"V14", "V10", "V12", "V4", "V17", "V11"}
    assert set(real_summary["features_close_behind_leader"]) == {"V10", "V12", "V4", "V17", "V11"}
    assert real_summary["quiet_hours"]["direction"] == "higher"
    assert real_summary["fraud_value_concentration"]["top_10pct"]["share_of_fraud_value_pct"] == pytest.approx(62.0, abs=0.5)
    assert real_summary["exact_one_check"]["exactly_1"]["frauds"] == 113
    assert real_summary["duplicate_records"]["fraud_records"] == 13
    holdouts = real_summary["night_rows_in_holdouts"]
    assert holdouts["time_split_validation"] == 0 and holdouts["time_split_test"] == 0


# ---------------------------------------------------------------- targeted tests (added after mutation testing)
def test_hour_of_day_uses_a_24_hour_clock():
    t = eda.hour_of_day_table(pd.DataFrame({"Time": [0, 13 * 3600, 37 * 3600], "Amount": [1.0] * 3, "Class": [0, 1, 0]}))
    assert t.loc[13, "transactions"] == 2 and t.loc[0, "transactions"] == 1


def test_amount_distribution_title_puts_fraud_share_first():
    df = pd.DataFrame({"Amount": [0.5] * 5 + [50.0] * 5 + [0.5] * 1 + [50.0] * 9,
                       "Class": [1] * 10 + [0] * 10})          # fraud: 50% <= 1, legitimate: 10% <= 1
    apply = eda.apply_style
    apply()
    fig = eda.plot_amount_distribution(df)
    try:
        assert fig._suptitle.get_text().startswith("50% of frauds are for 1.00 or less, against 10% of legitimate")
    finally:
        plt.close(fig)


def test_segment_chart_headlines_the_largest_robust_lift():
    rng = np.random.default_rng(7)
    n = 60_000
    kind = rng.choice(["zero", "small", "normal"], size=n, p=[0.03, 0.2, 0.77])
    rate = np.select([kind == "zero", kind == "small"], [0.08, 0.02], 0.002)
    df = pd.DataFrame({"Amount": np.select([kind == "zero", kind == "small"], [0.0, 0.5], 50.0),
                       "Time": np.sort(rng.uniform(0, 172_800, n)), "Class": (rng.random(n) < rate).astype(int)})
    seg = eda.segment_table(df, n_boot=300)
    robust = seg[(seg["verdict"] == "higher") & (seg["kind"] == "monitoring")]
    assert {"Amount = 0", "Amount > 0 and <= 1"} <= set(robust.index)      # at least two robust segments
    fig = eda.plot_segment_lift(seg)
    try:
        assert fig._suptitle.get_text().startswith("'Amount = 0' transactions")
    finally:
        plt.close(fig)



# ---------------------------------------------------------------- tests added after the second review
def test_fraud_bursts_split_on_gaps():
    ids = eda.fraud_bursts(np.array([0, 100, 5_000, 300, 20_000, 20_500]), gap_seconds=600)
    assert list(ids) == [0, 0, 1, 0, 2, 2]


def test_ks_rank_stability_on_graded_features():
    rng = np.random.default_rng(5)
    n_l, n_f = 3_000, 120
    shifts = {"none": 0.0, "weak_a": 0.55, "weak_b": 0.6, "strong": 3.0}
    data = {name: np.r_[rng.normal(0, 1, n_l), rng.normal(shift, 1, n_f)] for name, shift in shifts.items()}
    sample = pd.DataFrame({**data, "Class": np.r_[np.zeros(n_l), np.ones(n_f)].astype(int),
                           "Time": np.r_[rng.uniform(0, 172_800, n_l), rng.uniform(0, 172_800, n_f)]})
    order = ["weak_a", "strong", "none", "weak_b"]          # deliberately NOT sorted by strength
    st = eda.ks_rank_stability(sample, order, n_boot=300)
    assert st.loc["strong", "share_rank_1"] == pytest.approx(1.0) and st.loc["strong", "rank_p95"] == 1
    assert st.loc["none", "rank_p05"] == 4                                   # always last
    for f in ("weak_a", "weak_b"):                                           # near-equal pair: overlapping ranges
        assert st.loc[f, "rank_p05"] == 2 and st.loc[f, "rank_p95"] == 3
    assert ((st["rank_p05"] >= 1) & (st["rank_p95"] <= len(shifts))).all()
    assert st["share_rank_1"].sum() == pytest.approx(1.0)                    # exactly one rank-1 feature per resample
    sep = eda.feature_separation(sample, order)
    assert set(eda.close_behind_leader(sep, st, top=3)) == {"weak_a", "weak_b"}


def test_rank_stability_resamples_whole_bursts():
    rng = np.random.default_rng(6)
    n_l = 2_000
    burst_times = np.repeat([1_000.0, 90_000.0], 20) + np.tile(np.arange(20), 2)    # 2 bursts of 20 frauds
    sample = pd.DataFrame({"a": np.r_[rng.normal(0, 1, n_l), np.r_[np.full(20, 3.0), np.full(20, 0.0)]],
                           "b": np.r_[rng.normal(0, 1, n_l), np.r_[np.full(20, 0.0), np.full(20, 3.0)]],
                           "Class": np.r_[np.zeros(n_l), np.ones(40)].astype(int),
                           "Time": np.r_[rng.uniform(0, 172_800, n_l), burst_times]})
    st = eda.ks_rank_stability(sample, ["a", "b"], n_boot=400)
    # with only 2 bursts, each feature is sometimes first and sometimes second
    assert 0.2 < st.loc["a", "share_rank_1"] < 0.8 and int(st["fraud_bursts"].iloc[0]) == 2


def test_robust_interval_widens_for_a_bursty_segment():
    rng = np.random.default_rng(8)
    n = 48_000
    time = np.sort(rng.uniform(0, 172_800, n))
    small = rng.random(n) < 0.1
    hour = (time // 3600).astype(int)
    fraud = ((~small) & (rng.random(n) < 0.002)) | (small & (hour == 5) & (rng.random(n) < 0.6))    # one burst hour
    df = pd.DataFrame({"Amount": np.where(small, 0.5, 50.0), "Time": time, "Class": fraud.astype(int)})
    seg = eda.segment_table(df, n_boot=1_000).loc["Amount > 0 and <= 1"]
    overall = df["Class"].mean() * 100
    wilson_low = seg["ci_low_pct"] / overall
    assert wilson_low > 1                                     # Wilson alone would say "riskier"
    assert seg["lift_robust_low"] < wilson_low                # the hour bootstrap widened the interval ...
    assert seg["verdict"] == "unclear"                        # ... enough to withhold the verdict
    b_lo, b_hi = eda.lift_interval_hour_bootstrap(df, (df["Amount"] <= 1).to_numpy(), n_boot=1_000)
    wilson_high = seg["ci_high_pct"] / overall
    assert b_hi > wilson_high                                 # bursts widen BOTH ends ...
    assert seg["lift_robust_high"] == pytest.approx(b_hi)     # ... and the robust interval keeps the wider upper end


def test_quiet_hours_without_enough_frauds_get_no_direction():
    zero_quiet = eda.quiet_hours_comparison(_hourly([10] * 12 + [1000] * 36, [0] * 12 + [8] * 36), n_boot=200)
    assert zero_quiet["direction"] == "too few frauds"
    # 12 frauds in quiet hours, none in 12,000 busier transactions where ~12 were expected: real evidence
    zero_other = eda.quiet_hours_comparison(_hourly([100] * 4 + [1000] * 12, [3, 2, 4, 3] + [0] * 12), n_boot=200)
    assert zero_other["direction"] == "higher"
    assert zero_other["rate_ratio"] is None and zero_other["rate_ratio_ci_low"] is None   # infinity is not stored
    json.dumps(zero_other, allow_nan=False)


def test_exact_one_check_ratio_interval():
    rng = np.random.default_rng(9)
    n = 20_000
    amount = rng.choice([1.0, 0.5], size=n)
    df = pd.DataFrame({"Amount": amount, "Time": np.sort(rng.uniform(0, 172_800, n)),
                       "Class": (rng.random(n) < np.where(amount == 1.0, 0.02, 0.005)).astype(int)})
    out = eda.exact_one_check(df)
    assert out["rate_ratio"] == pytest.approx(out["exactly_1"]["fraud_rate_pct"] / out["between_0_and_1"]["fraud_rate_pct"])
    assert out["rate_ratio_ci_low"] < out["rate_ratio"] < out["rate_ratio_ci_high"] and out["rate_ratio_ci_low"] > 1


def test_amount_correlation_is_unchanged_by_a_log_transform():
    rng = np.random.default_rng(10)
    df = pd.DataFrame({f"V{i}": rng.normal(size=500) for i in range(1, 29)})
    df["Amount"] = np.exp(df["V3"] + rng.normal(scale=0.5, size=500))
    raw = eda.amount_feature_correlation(df)
    logged = eda.amount_feature_correlation(df.assign(Amount=np.log1p(df["Amount"])))
    pd.testing.assert_series_equal(raw, logged)
    assert raw.index[0] == "V3"


def test_more_findings_sentences_follow_the_data(processed_eda):
    _, _, summary = processed_eda
    text = eda.build_findings(summary)
    rates = {b["band"]: b["fraud_rate_pct"] for b in summary["amount_bands"] if b["fraud_rate_pct"] is not None}
    values = {b["band"]: b["share_of_fraud_value_pct"] for b in summary["amount_bands"]
              if b["share_of_fraud_value_pct"] is not None}
    assert f"the riskiest band is **{max(rates, key=rates.get)}**" in text
    assert f"largest share of exposure is in **{max(values, key=values.get)}**" in text
    top = sorted((h for h in summary["hourly"] if h["fraud_rate_pct"] is not None), key=lambda h: -h["fraud_rate_pct"])
    assert f"**{top[0]['elapsed_hour']}** ({top[0]['fraud_rate_pct']:.2f}%" in text
    night = next(s for s in summary["segments"] if s["segment"].startswith("Night"))
    words = {"higher": "riskier than average (robust)", "lower": "safer than average (robust)",
             "unclear": "not clearly different from average", "too few frauds": "too few frauds"}
    night_sentence = text.split("**Assuming the file starts at midnight**")[1].split("\n- ")[0]
    assert words[night["verdict"]] in night_sentence
    assert f"{night['fraud_rate_pct']:.3f}%" in night_sentence and f"lift {night['lift']:.1f}x" in night_sentence
    assert "**Exact duplicate records** are a *data-quality* signal" in text
    consistent_lower = _findings(summary, quiet_hours__per_day={
        "day_1": {"fraud_count_ratio": 0.5, "quiet_frauds_per_hour": 1, "other_frauds_per_hour": 1},
        "day_2": {"fraud_count_ratio": 0.8, "quiet_frauds_per_hour": 1, "other_frauds_per_hour": 1}})
    assert "behave differently" not in consistent_lower
    segs = copy.deepcopy(summary["segments"])
    for s_ in segs:
        if s_["segment"] == "Features repeat another transaction":
            s_["verdict"] = "unclear"
    assert "absence of evidence" in _findings(summary, segments=segs)


def test_title_wordings_follow_the_data(processed_eda):
    df, tables, summary = processed_eda
    figs = eda.build_figures(df, tables, summary)
    try:
        sep_title = figs["03_feature_separation"]._suptitle.get_text()
        close = eda.close_behind_leader(tables["separation"], tables["stability"])
        assert (", ".join(close) in sep_title) if close else ("follow" not in sep_title)
        k_min = tables["separation"]["ks"][tables["top4"]].min()
        word = "differ strongly" if k_min >= 0.5 else "differ" if k_min >= 0.2 else "barely differ"
        assert figs["03_top_feature_distributions"]._suptitle.get_text().endswith(word)
        hourly_panel = figs["03_hourly_patterns"].axes[0].get_title(loc="left")
        assert f"{100 - summary['kpis']['fraud_rate_pct']:.1f}% legitimate" in hourly_panel
    finally:
        for f in figs.values():
            plt.close(f)
    bands = tables["bands"].copy()
    same = bands["fraud_rate_pct"].idxmax()
    bands["share_of_fraud_value_pct"] = 0.0
    bands.loc[same, "share_of_fraud_value_pct"] = 100.0                        # riskiest band == costliest band
    fig = eda.plot_amount_bands(bands, summary["kpis"]["fraud_rate_pct"])
    try:
        assert "also where most fraud value sits" in "".join(t.get_text() for t in fig.texts)
    finally:
        plt.close(fig)


def test_data_quality_segment_is_never_the_headline():
    seg = pd.DataFrame({
        "kind": ["monitoring", "data quality", "monitoring"], "transactions": [100, 100, 100], "frauds": [9, 9, 9],
        "lift": [1.0, 20.0, 3.0], "lift_robust_low": [1.0, 10.0, 2.0], "lift_robust_high": [1.0, 30.0, 4.0],
        "verdict": ["baseline", "higher", "higher"]},
        index=["All transactions", "Exact duplicate record (extra copy)", "Amount = 0"])
    fig = eda.plot_segment_lift(seg)
    try:
        assert fig._suptitle.get_text().startswith("'Amount = 0'")
    finally:
        plt.close(fig)


def test_failed_save_leaves_old_outputs_and_no_staging_files(tmp_path, processed, monkeypatch):
    out = {"figures_dir": tmp_path / "fig", "summary_path": tmp_path / "s.json", "findings_path": tmp_path / "f.md"}
    eda.run_eda(save=True, df=processed, **out)
    before = {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    real_write = Path.write_text

    def failing_write(self, *args, **kwargs):
        if self.name == "f.md":
            raise PermissionError("locked (e.g. by OneDrive)")
        return real_write(self, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", failing_write)
    with pytest.raises(PermissionError):
        eda.run_eda(save=True, df=processed.assign(Amount=processed["Amount"] * 2), **out)
    after = {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before                                         # old outputs untouched, nothing extra left
    assert not (tmp_path / "fig" / ".staging").exists()



def test_hour_bootstrap_matches_a_hand_computed_version():
    """Pins the algorithm: resample whole hours with replacement, 2.5th and 97.5th percentiles of the lift."""
    df = pd.DataFrame({"Time": np.repeat(np.arange(6) * 3600.0, 50),
                       "Amount": np.tile(np.r_[np.full(10, 0.5), np.full(40, 50.0)], 6),
                       "Class": np.r_[np.tile(np.r_[np.ones(3), np.zeros(7), np.ones(1), np.zeros(39)], 3),
                                      np.tile(np.r_[np.ones(1), np.zeros(9), np.ones(1), np.zeros(39)], 3)].astype(int)})
    mask = (df["Amount"] <= 1).to_numpy()
    got = eda.lift_interval_hour_bootstrap(df, mask, n_boot=2_000, random_state=42)
    hours = (df["Time"] // 3600).astype(int).to_numpy()
    counts = np.array([[len(df[hours == h]), df.loc[hours == h, "Class"].sum(),
                        mask[hours == h].sum(), df.loc[(hours == h) & mask, "Class"].sum()] for h in range(6)], float)
    sums = counts[np.random.default_rng(42).integers(0, 6, size=(2_000, 6))].sum(axis=1)
    lifts = (sums[:, 3] / sums[:, 2]) / (sums[:, 1] / sums[:, 0])
    assert got == pytest.approx((np.percentile(lifts, 2.5), np.percentile(lifts, 97.5)))


def test_robust_interval_is_exactly_the_envelope(processed):
    seg = eda.segment_table(processed, n_boot=400)
    overall = processed["Class"].mean() * 100
    for name, mask in eda.segment_masks(processed).items():
        if name == "All transactions" or seg.loc[name, "transactions"] == 0:
            continue
        b_lo, b_hi = eda.lift_interval_hour_bootstrap(processed, mask.to_numpy(), n_boot=400)
        w_lo, w_hi = seg.loc[name, "ci_low_pct"] / overall, seg.loc[name, "ci_high_pct"] / overall
        assert seg.loc[name, "lift_robust_low"] == pytest.approx(min(v for v in (b_lo, w_lo) if v is not None))
        assert seg.loc[name, "lift_robust_high"] == pytest.approx(max(v for v in (b_hi, w_hi) if v is not None))
