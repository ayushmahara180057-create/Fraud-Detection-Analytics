"""
Tests for the SQL layer (src/database.py, sql/*.sql).

The central idea: for EVERY query, the whole result (every row, every column) is compared with
an INDEPENDENT pandas calculation on the same data (see `expected_results`). A logic error in a
query - wrong join, integer division, a window frame or tie-break mistake - makes the two disagree.

Every test that touches a database runs once per available backend:
    * sqlite      - always (a temporary file)
    * postgresql  - when FRAUD_DB_URL is configured (.env or environment). Tests then run in a
                    throw-away schema that is always dropped afterwards; the real tables are untouched.
"""
import importlib.util
import json
import re
import uuid
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import URL, create_engine, exc, text

from src import config
from src import data_cleaning as dc
from src import database
from src import eda
from src.data_loader import PROCESSED_PATH, V_COLUMNS

BACKENDS = ["sqlite"] + (["postgresql"] if database.configured_url() else [])
QUERY_NAMES = [q.name for q in database.load_queries()]


# ---------------------------------------------------------------- synthetic "processed" data
def synthetic_processed(seed: int = 3) -> pd.DataFrame:
    """Artificial data with everything the queries must handle: zero and exactly-1.00 amounts,
    fraud bursts, exact duplicate copies (some fraud), and transactions in all 48 hours."""
    rng = np.random.default_rng(seed)
    n = 6_000
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=V_COLUMNS)
    df.insert(0, "Time", rng.integers(0, 172_800, n).astype(float))
    df["Amount"] = np.round(rng.lognormal(3, 1.3, n), 2)
    df.loc[rng.choice(n, 120, replace=False), "Amount"] = 0.0
    df.loc[rng.choice(n, 200, replace=False), "Amount"] = 1.0
    for edge in (10.0, 50.0, 100.0, 500.0, 1000.0):                    # amounts exactly on band edges
        df.loc[rng.choice(n, 25, replace=False), "Amount"] = edge
    fraud = rng.random(n) < 0.015
    fraud[np.flatnonzero(df["Amount"].to_numpy() == 500.0)[:8]] = True # frauds at exactly 500.00
    df.loc[[11, 12], "Time"] = [150_000.0, 150_600.0]                  # two frauds exactly 600 s apart
    fraud[[11, 12]] = True
    burst = (df["Time"] > 40_000) & (df["Time"] < 41_500)              # a dense burst of fraud
    fraud |= burst.to_numpy() & (rng.random(n) < 0.6)
    df.loc[fraud & burst.to_numpy() & (rng.random(n) < 0.3), "Amount"] = 1.0     # card-test style 1.00 frauds in the burst
    df["Class"] = fraud.astype(int)
    copies = pd.concat([df.sample(30, random_state=1), df[df["Class"] == 1].sample(6, random_state=2)])
    df = pd.concat([df, copies]).sort_values("Time", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", np.arange(1, len(df) + 1))
    df = dc.flag_duplicates(df)
    df, _ = dc.flag_amount_outliers(df)
    df["split"], df["time_split"] = dc.split_data(df), dc.time_split(df)
    return df


class LazyResults(dict):
    """Runs a named query the first time it is asked for, so one failing query fails only its own test."""

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.queries = {q.name: q for q in database.load_queries()}

    def __missing__(self, name):
        self[name] = database.run_query(self.engine, self.queries[name].sql)
        return self[name]


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_processed()


def _new_engine(backend, tmp_path_factory):
    """(engine, cleanup) for an empty database of the given backend."""
    if backend == "sqlite":
        engine = database.get_engine(URL.create("sqlite", database=str(tmp_path_factory.mktemp("db") / "t.db")))
        return engine, engine.dispose
    base = database.configured_url()
    schema = f"test_{uuid.uuid4().hex[:10]}"
    admin = create_engine(base)
    with admin.begin() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
    engine = database.get_engine(base, connect_args={"options": f"-csearch_path={schema}"})

    def cleanup():
        engine.dispose()
        with admin.begin() as conn:
            conn.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")
        admin.dispose()
    try:
        with engine.connect() as conn:          # never touch the real tables
            assert conn.execute(text("SELECT current_schema()")).scalar_one() == schema
    except Exception:
        cleanup()
        raise
    return engine, cleanup


@pytest.fixture(scope="module", params=BACKENDS)
def loaded(request, synthetic, tmp_path_factory):
    """(engine, df, lazy results, reconciliation check) with the synthetic data loaded."""
    engine, cleanup = _new_engine(request.param, tmp_path_factory)
    try:
        check = database.load_dataframe(engine, synthetic)
        yield engine, synthetic, LazyResults(engine), check
    finally:
        cleanup()


# ---------------------------------------------------------------- independent expected results
def expected_results(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every query's answer computed with pandas only (no SQL, no reuse of the query logic)."""
    # Built from the processed columns with its own logic - NOT via database.table_frames / dimension_frames,
    # so a mistake in the loader's hour, day, night or band mapping shows up as a mismatch.
    labels = eda.amount_band(df["Amount"]).astype(str)
    tx = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype(int), "time_seconds": df["Time"].round().astype(int),
        "amount": df["Amount"].round(2), "actual_fraud": df["Class"].astype(int),
        "is_exact_duplicate": df["is_exact_duplicate"].astype(bool), "split_random": df["split"].astype(str),
        "split_time": df["time_split"].astype(str), "band_label": labels,
        "band_id": labels.map({label: i + 1 for i, label in enumerate(eda.AMOUNT_BAND_LABELS)}).astype(int)})
    tx["elapsed_hour"] = tx["time_seconds"] // 3600
    tx["day_number"] = np.where(tx["time_seconds"] >= 86_400, 2, 1)
    tx["hour_of_day_assumed"] = tx["elapsed_hour"] % 24
    tx["is_assumed_night"] = tx["hour_of_day_assumed"] < 6
    tx = tx.sort_values("transaction_id").reset_index(drop=True)
    feats = df[["transaction_id", *V_COLUMNS]].rename(columns=str.lower)
    hours = pd.DataFrame({"elapsed_hour": range(48)})
    hours["day_number"] = 1 + (hours["elapsed_hour"] >= 24)
    hours["hour_of_day_assumed"] = hours["elapsed_hour"] % 24
    fraud = tx["actual_fraud"] == 1
    out: dict[str, pd.DataFrame] = {}
    pct = lambda part, whole: 100.0 * part / whole if whole else np.nan
    cls = lambda v: np.where(v == 1, "fraud", "legitimate")

    out["q01_overview"] = pd.DataFrame([{
        "transactions": len(tx), "frauds": fraud.sum(), "fraud_rate_pct": pct(fraud.sum(), len(tx)),
        "total_amount": tx["amount"].sum(), "fraud_amount": tx.loc[fraud, "amount"].sum(),
        "fraud_share_of_value_pct": pct(tx.loc[fraud, "amount"].sum(), tx["amount"].sum())}])

    g = tx.groupby("actual_fraud")["amount"]
    out["q02_class_distribution"] = pd.DataFrame({
        "actual_class": cls(g.size().index), "transactions": g.size().values, "share_pct": g.size().values / len(tx) * 100,
        "mean_amount": g.mean().values, "min_amount": g.min().values, "max_amount": g.max().values})

    top = tx[fraud].sort_values(["amount", "transaction_id"], ascending=[False, True]).head(10)
    out["q03_largest_frauds"] = top[["transaction_id", "elapsed_hour", "amount", "band_label", "split_random"]]

    b = tx.groupby(["band_id", "band_label"]).agg(transactions=("transaction_id", "size"), frauds=("actual_fraud", "sum"),
                                                  fraud_amount=("amount", lambda a: a[tx.loc[a.index, "actual_fraud"] == 1].sum()))
    b = b.reset_index().sort_values("band_id")
    b["fraud_rate_pct"] = b["frauds"] / b["transactions"] * 100
    b["share_of_fraud_value_pct"] = b["fraud_amount"] / b["fraud_amount"].sum() * 100
    out["q04_fraud_by_amount_band"] = b[["band_id", "band_label", "transactions", "frauds", "fraud_rate_pct",
                                         "fraud_amount", "share_of_fraud_value_pct"]]
    above = b[b["frauds"] / b["transactions"] > fraud.mean()].sort_values("fraud_rate_pct", ascending=False)
    out["q05_bands_above_overall_rate"] = above[["band_label", "transactions", "frauds", "fraud_rate_pct"]]

    per_hour = tx.groupby("elapsed_hour").agg(transactions=("transaction_id", "size"), frauds=("actual_fraud", "sum"))
    per_hour["fraud_amount"] = tx[fraud].groupby("elapsed_hour")["amount"].sum()
    h = hours.set_index("elapsed_hour").join(per_hour).fillna({"transactions": 0, "frauds": 0, "fraud_amount": 0}).reset_index()
    h["fraud_rate_pct"] = np.where(h["transactions"] > 0, h["frauds"] / h["transactions"].clip(lower=1) * 100, np.nan)
    out["q06_hourly_profile"] = h[["elapsed_hour", "day_number", "hour_of_day_assumed", "transactions", "frauds",
                                   "fraud_amount", "fraud_rate_pct"]]

    night = tx.groupby("is_assumed_night").agg(transactions=("transaction_id", "size"), frauds=("actual_fraud", "sum"))
    night = night.sort_index(ascending=False).reset_index()
    night["period"] = np.where(night["is_assumed_night"], "night 00:00-05:59 (assumed clock)", "day 06:00-23:59 (assumed clock)")
    night["fraud_rate_pct"] = night["frauds"] / night["transactions"] * 100
    out["q07_night_vs_day"] = night[["period", "transactions", "frauds", "fraud_rate_pct"]]

    ph = per_hour.fillna(0).reset_index()
    out["q08_hourly_running_totals"] = pd.DataFrame({
        "elapsed_hour": ph["elapsed_hour"], "transactions": ph["transactions"], "frauds": ph["frauds"],
        "fraud_amount": ph["fraud_amount"], "cumulative_fraud_amount": ph["fraud_amount"].cumsum(),
        "change_in_frauds_vs_previous_hour": ph["frauds"].diff(),
        "fraud_rate_rank": (ph["frauds"] / ph["transactions"]).rank(ascending=False, method="min")})

    ph9 = ph.copy()
    ph9["frauds_excluding_copies"] = tx[fraud & ~tx["is_exact_duplicate"]].groupby("elapsed_hour").size() \
        .reindex(ph9["elapsed_hour"], fill_value=0).to_numpy()
    ph9["rate"] = ph9["frauds"] / ph9["transactions"]
    ph9["rate_rank"] = ph9["rate"].rank(ascending=False, method="dense")
    ph9["volume_rank_quietest_first"] = ph9["transactions"].rank(ascending=True, method="dense")
    top9 = ph9[ph9["rate_rank"] <= 3].sort_values(["rate_rank", "elapsed_hour"])
    out["q09_top_hours_by_fraud_rate"] = pd.DataFrame({
        "rate_rank": top9["rate_rank"], "elapsed_hour": top9["elapsed_hour"], "transactions": top9["transactions"],
        "frauds": top9["frauds"], "frauds_excluding_copies": top9["frauds_excluding_copies"],
        "fraud_rate_pct": top9["rate"] * 100, "volume_rank_quietest_first": top9["volume_rank_quietest_first"]})

    med = tx.groupby("actual_fraud")["amount"].median()
    out["q10_median_amount_by_class"] = pd.DataFrame({"actual_class": cls(med.index), "median_amount": med.values})

    avg_legit = tx.loc[~fraud, "amount"].mean()
    big = tx[fraud & (tx["amount"] > avg_legit)]
    out["q11_frauds_above_average_legit_amount"] = pd.DataFrame([{
        "frauds_above_average": len(big), "their_amount": big["amount"].sum(),
        "share_of_fraud_value_pct": pct(big["amount"].sum(), tx.loc[fraud, "amount"].sum()),
        "average_legit_amount": avg_legit}])

    raw = df[["transaction_id", *config.EXPECTED_COLUMNS]].sort_values("transaction_id")      # all 31 original columns
    copy_no = raw.groupby(config.EXPECTED_COLUMNS, sort=False).cumcount() + 1
    size = raw.groupby(config.EXPECTED_COLUMNS, sort=False)["transaction_id"].transform("size")
    flag = df.set_index("transaction_id").loc[raw["transaction_id"], "is_exact_duplicate"].to_numpy()
    rf = raw["Class"].to_numpy() == 1
    out["q12_duplicate_records"] = pd.DataFrame([{
        "duplicated_records": (copy_no == 2).sum(), "rows_involved": (size > 1).sum(), "extra_copies": (copy_no > 1).sum(),
        "duplicated_fraud_records": ((copy_no == 2) & rf).sum(), "extra_fraud_copies": ((copy_no > 1) & rf).sum(),
        "flagged_by_both": ((copy_no > 1) & flag).sum(), "found_only_by_sql": ((copy_no > 1) & ~flag).sum(),
        "flagged_only_by_phase_2": ((copy_no == 1) & flag).sum()}])

    rows = []
    for method, col in (("chronological", "split_time"), ("random", "split_random")):
        for part, grp in sorted(tx.groupby(col)):
            rows.append({"split_method": method, "part": part, "transactions": len(grp), "frauds": grp["actual_fraud"].sum(),
                         "fraud_rate_pct": grp["actual_fraud"].mean() * 100})
    out["q13_split_balance"] = pd.DataFrame(rows)

    sample = tx[(tx["split_random"] == "train") & (tx["split_time"] == "train")].merge(feats, on="transaction_id")
    s14 = sample.groupby("actual_fraud").agg(transactions=("transaction_id", "size"), avg_v14=("v14", "mean"),
                                             avg_v10=("v10", "mean"), avg_v12=("v12", "mean"), avg_v4=("v4", "mean"),
                                             avg_v17=("v17", "mean")).reset_index()
    s14.insert(0, "actual_class", cls(s14.pop("actual_fraud")))
    out["q14_feature_profile_by_class"] = s14

    fr = tx[fraud].sort_values(["time_seconds", "transaction_id"]).reset_index(drop=True)
    fr["burst"] = eda.fraud_bursts(fr["time_seconds"].to_numpy(), gap_seconds=600)
    bursts = fr.groupby("burst").agg(n=("transaction_id", "size"), copies=("is_exact_duplicate", "sum"),
                                     start=("time_seconds", "min"), end=("time_seconds", "max"), amount=("amount", "sum"),
                                     ones=("amount", lambda a: (a == 1).sum()))
    out["q15_fraud_burst_summary"] = pd.DataFrame([{
        "bursts_including_single_frauds": len(bursts), "bursts_of_2_or_more": (bursts["n"] >= 2).sum(),
        "isolated_frauds": (bursts["n"] == 1).sum(), "largest_burst": bursts["n"].max(),
        "frauds_in_bursts_of_5_or_more": bursts.loc[bursts["n"] >= 5, "n"].sum(),
        "pct_frauds_in_bursts_of_5_or_more": pct(bursts.loc[bursts["n"] >= 5, "n"].sum(), bursts["n"].sum()),
        "frauds_that_are_duplicate_copies": bursts["copies"].sum()}])
    top5 = bursts.reset_index().sort_values(["n", "burst"], ascending=[False, True]).head(5)
    out["q16_largest_fraud_bursts"] = pd.DataFrame({
        "size_rank": range(1, len(top5) + 1), "frauds_in_burst": top5["n"].to_numpy(),
        "duplicate_copies_in_burst": top5["copies"].to_numpy(), "starts_in_elapsed_hour": (top5["start"] // 3600).to_numpy(),
        "duration_seconds": (top5["end"] - top5["start"]).to_numpy(), "burst_amount": top5["amount"].to_numpy(),
        "frauds_of_exactly_1": top5["ones"].to_numpy()})

    nodup = fraud & ~tx["is_exact_duplicate"]
    out["b01_kpi_dashboard"] = pd.DataFrame([{
        "transactions": len(tx), "actual_frauds": fraud.sum(), "actual_fraud_rate_pct": pct(fraud.sum(), len(tx)),
        "actual_fraud_value": tx.loc[fraud, "amount"].sum(), "actual_frauds_without_copies": nodup.sum(),
        "actual_fraud_value_without_copies": tx.loc[nodup, "amount"].sum(),
        "average_fraud_amount": tx.loc[fraud, "amount"].mean()}])

    fa = tx[fraud].sort_values(["amount", "transaction_id"], ascending=[False, True]).reset_index(drop=True)
    n = len(fa)
    sizes = [n // 10 + (1 if i < n % 10 else 0) for i in range(10)]                    # NTILE(10) group sizes
    fa["decile"] = np.repeat(np.arange(1, 11), sizes)
    d = fa.groupby("decile")["amount"].agg(frauds="size", smallest_amount="min", largest_amount="max", fraud_value="sum").reset_index()
    d["share_of_fraud_value_pct"] = d["fraud_value"] / d["fraud_value"].sum() * 100
    d["cumulative_share_pct"] = d["fraud_value"].cumsum() / d["fraud_value"].sum() * 100
    out["b02_exposure_by_fraud_decile"] = d

    def segments(data):
        overall = data["actual_fraud"].mean()
        segs = [("Amount = 0", data["amount"] == 0), ("Amount > 0 and <= 1", (data["amount"] > 0) & (data["amount"] <= 1)),
                ("Amount > 500", data["amount"] > 500), ("Night 00:00-05:59 (assumed clock)", data["is_assumed_night"]),
                ("Day 06:00-23:59 (assumed clock)", ~data["is_assumed_night"])]
        rows_ = [{"segment": name, "transactions": int(m.sum()), "frauds": int(data.loc[m, "actual_fraud"].sum()),
                  "fraud_rate_pct": data.loc[m, "actual_fraud"].mean() * 100,
                  "lift": data.loc[m, "actual_fraud"].mean() / overall} for name, m in segs]
        return pd.DataFrame(rows_).sort_values("lift", ascending=False, kind="stable")
    out["b03_monitoring_segments_all_rows"] = segments(tx)
    out["b04_monitoring_segments_training_rows"] = segments(tx[(tx["split_random"] == "train") & (tx["split_time"] == "train")])

    out["b05_count_risk_vs_money_risk"] = pd.DataFrame({
        "band_label": b["band_label"], "fraud_rate_pct": b["fraud_rate_pct"],
        "rank_by_fraud_rate": b["fraud_rate_pct"].rank(ascending=False, method="min"),
        "fraud_value": b["fraud_amount"], "rank_by_fraud_value": b["fraud_amount"].rank(ascending=False, method="min")})

    small = tx[(tx["amount"] > 0) & (tx["amount"] <= 1)]
    b6 = small.groupby(np.where(small["amount"] == 1, "exactly 1.00", "more than 0, less than 1"))["actual_fraud"] \
        .agg(transactions="size", frauds="sum").reset_index(names="amount_group")
    b6["fraud_rate_pct"] = b6["frauds"] / b6["transactions"] * 100
    out["b06_exact_one_amounts"] = b6.sort_values("fraud_rate_pct", ascending=False)

    b7 = tx.groupby("day_number").agg(transactions=("transaction_id", "size"), frauds=("actual_fraud", "sum")).reset_index()
    b7["fraud_rate_pct"] = b7["frauds"] / b7["transactions"] * 100
    b7["fraud_value"] = tx[fraud].groupby("day_number")["amount"].sum().reindex(b7["day_number"], fill_value=0).to_numpy()
    out["b07_day_comparison"] = b7

    rows = []
    for method, col in (("chronological", "split_time"), ("random", "split_random")):
        for part in ("test", "validation"):
            p_ = tx[tx[col] == part]
            rows.append({"split_method": method, "part": part, "transactions": len(p_),
                         "night_rows": int(p_["is_assumed_night"].sum()),
                         "night_frauds": int(p_.loc[p_["is_assumed_night"], "actual_fraud"].sum())})
    out["b08_holdout_night_coverage"] = pd.DataFrame(rows)
    return out


# Decimals each column is rounded to in the SQL (ROUND(..., n)). Other numeric columns are not rounded.
SQL_DECIMALS = {
    "fraud_rate_pct": 4, "share_pct": 4, "fraud_share_of_value_pct": 4, "actual_fraud_rate_pct": 4,
    "mean_amount": 2, "total_amount": 2, "fraud_amount": 2, "share_of_fraud_value_pct": 2, "cumulative_fraud_amount": 2,
    "median_amount": 2, "their_amount": 2, "average_legit_amount": 2, "burst_amount": 2, "actual_fraud_value": 2,
    "actual_fraud_value_without_copies": 2, "average_fraud_amount": 2, "fraud_value": 2, "cumulative_share_pct": 2,
    "lift": 2, "avg_v14": 3, "avg_v10": 3, "avg_v12": 3, "avg_v4": 3, "avg_v17": 3, "pct_frauds_in_bursts_of_5_or_more": 1,
}


def assert_same_result(got: pd.DataFrame, expected: pd.DataFrame, name: str) -> None:
    """Same columns, same row order, same values. A rounded column may differ from the exact pandas value by at
    most half its rounding unit (so rounding to fewer decimals than intended is caught); others must match."""
    assert list(got.columns) == list(expected.columns), f"{name}: columns {list(got.columns)}"
    assert len(got) == len(expected), f"{name}: {len(got)} rows, expected {len(expected)}"
    for col in expected.columns:
        g, e = got[col].reset_index(drop=True), expected[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(e) and not pd.api.types.is_bool_dtype(e):
            atol = 0.5 * 10 ** -SQL_DECIMALS[col] + 1e-9 if col in SQL_DECIMALS else 1e-6
            np.testing.assert_allclose(pd.to_numeric(g, errors="coerce").astype(float).to_numpy(),
                                       e.astype(float).to_numpy(), rtol=0, atol=atol, equal_nan=True,
                                       err_msg=f"{name}.{col}")
        else:
            assert list(g.astype(str)) == list(e.astype(str)), f"{name}.{col}"


@pytest.fixture(scope="module")
def expected(synthetic):
    return expected_results(synthetic)


@pytest.mark.parametrize("name", QUERY_NAMES)
def test_every_query_matches_an_independent_pandas_result(loaded, expected, name):
    _, _, results, _ = loaded
    assert name in expected, f"no independent check written for {name}"
    assert_same_result(results[name], expected[name], name)


def test_every_query_has_an_independent_check(expected):
    assert set(QUERY_NAMES) == set(expected)


def test_synthetic_data_exercises_the_edge_cases(loaded):
    _, _, results, _ = loaded
    assert results["q12_duplicate_records"].iloc[0]["extra_fraud_copies"] > 0
    assert results["q15_fraud_burst_summary"].iloc[0]["largest_burst"] >= 5
    assert results["b06_exact_one_amounts"]["transactions"].sum() > 0
    assert results["q16_largest_fraud_bursts"]["frauds_of_exactly_1"].sum() > 0


def test_left_join_keeps_hours_without_fraud(loaded):
    _, df, results, _ = loaded
    fraud_hours = set((df.loc[df["Class"] == 1, "Time"] // 3600).astype(int))
    hours_without_fraud = [h for h in range(48) if h not in fraud_hours]
    assert hours_without_fraud, "the test data must contain an hour without fraud"
    q = results["q06_hourly_profile"].set_index("elapsed_hour")
    assert len(q) == 48 and (q.loc[hours_without_fraud, "frauds"] == 0).all()


# ---------------------------------------------------------------- loading: round trip, reconciliation, atomicity
def test_load_is_reconciled(loaded):
    _, df, _, check = loaded
    assert check["status"] == "reconciled" and check["checks"] > 70


def test_tables_round_trip_exactly(loaded):
    engine, df, _, _ = loaded
    frames = database.table_frames(df)
    for table, key in (("transactions", "transaction_id"), ("transaction_features", "transaction_id"),
                       ("dim_hour", "elapsed_hour"), ("dim_amount_band", "band_id")):
        got = database.run_query(engine, f"SELECT * FROM {table} ORDER BY {key}")
        exp = frames[table].sort_values(key).reset_index(drop=True)
        assert list(got.columns) == list(exp.columns), table
        for col in exp.columns:
            if exp[col].dtype == bool:
                assert (got[col].astype(bool).to_numpy() == exp[col].to_numpy()).all(), f"{table}.{col}"
            elif pd.api.types.is_numeric_dtype(exp[col]):
                np.testing.assert_allclose(got[col].astype(float), exp[col].astype(float), rtol=0, atol=1e-9,
                                           equal_nan=True, err_msg=f"{table}.{col}")
            else:
                assert list(got[col]) == list(exp[col]), f"{table}.{col}"


def test_table_mapping_matches_the_processed_columns(synthetic):
    """table_frames() is what gets loaded; check it against the processed data itself, column by column."""
    df = synthetic
    tx, feats = database.table_frames(df)["transactions"], database.table_frames(df)["transaction_features"]
    pairs = {"transaction_id": "transaction_id", "time_seconds": "Time", "amount": "Amount", "actual_fraud": "Class",
             "is_exact_duplicate": "is_exact_duplicate", "feature_group_id": "feature_group_id",
             "is_amount_outlier": "is_amount_outlier", "is_zero_amount": "is_zero_amount",
             "split_random": "split", "split_time": "time_split"}
    for table_col, df_col in pairs.items():
        assert list(tx[table_col].astype(str)) == list(df[df_col].astype(tx[table_col].dtype).astype(str)), table_col
    assert (tx["elapsed_hour"] == df["Time"] // 3600).all()
    for col in V_COLUMNS:
        assert (feats[col.lower()].to_numpy() == df[col].to_numpy()).all(), col


def _row_ids(df):
    legit_same_band = df[(df["Amount"] > 10) & (df["Amount"] < 49) & (df["Class"] == 0)]["transaction_id"]
    same_hour = df[(df["Class"] == 0) & (df["Amount"] > 1)].groupby(df["Time"] // 3600)["transaction_id"].first()
    return {"mid": int(legit_same_band.iloc[0]), "mid2": int(legit_same_band.iloc[1]),
            "fraud": int(df.loc[df["Class"] == 1, "transaction_id"].iloc[0]),
            "legit": int(df.loc[df["Class"] == 0, "transaction_id"].iloc[0]),
            "train": int(df.loc[df["split"] == "train", "transaction_id"].iloc[0]),
            "test": int(df.loc[df["split"] == "test", "transaction_id"].iloc[0]),
            "dup": int(df.loc[df["is_exact_duplicate"], "transaction_id"].iloc[0]),
            "early": int(same_hour.iloc[0]), "late": int(same_hour.iloc[-1])}


SWAP = "UPDATE transactions SET {col} = CASE WHEN transaction_id = :{a} THEN (SELECT {col} FROM transactions WHERE transaction_id = :{b}) ELSE (SELECT {col} FROM transactions WHERE transaction_id = :{a}) END WHERE transaction_id IN (:{a}, :{b})"


@pytest.mark.parametrize("corruption, failing_check", [
    ("UPDATE transactions SET amount = amount + 0.5 WHERE transaction_id = :mid", "amount_cents"),
    ("UPDATE transactions SET actual_fraud = 1 - actual_fraud WHERE transaction_id IN (:fraud, :legit)", "fraud_id_sum"),
    ("UPDATE transaction_features SET v14 = -v14 WHERE transaction_id = :mid", "v14_id"),
    ("UPDATE transaction_features SET v3 = 0 WHERE transaction_id = :mid", "v3_sq"),
    ("UPDATE transactions SET is_amount_outlier = NOT is_amount_outlier WHERE transaction_id = :mid", "is_amount_outlier_true"),
    ("UPDATE transactions SET split_random = 'test' WHERE transaction_id = :train", "split_random_train"),
    ("UPDATE transactions SET feature_group_id = feature_group_id + 1 WHERE transaction_id = :mid", "group_id"),
    ("UPDATE transactions SET amount_band_id = 8 WHERE transaction_id = :mid", "rows_outside_their_band"),
    # swaps between two rows keep every TOTAL unchanged - only row-tied checksums can see them
    (SWAP.format(col="amount", a="mid", b="mid2"), "amount_cents_id"),
    (SWAP.format(col="split_random", a="train", b="test"), "split_random_test_id"),
    (SWAP.format(col="is_exact_duplicate", a="dup", b="mid"), "is_exact_duplicate_id"),
    (SWAP.format(col="feature_group_id", a="mid", b="mid2"), "group_id"),
])
def test_reconciliation_catches_realistic_load_errors(loaded, corruption, failing_check):
    engine, df, _, _ = loaded
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            ids = _row_ids(df)
            conn.execute(text(corruption), {k: v for k, v in ids.items() if re.search(rf":{k}\b", corruption)})
            with pytest.raises(database.ReconciliationError, match=failing_check):
                database.reconcile(conn, df)
        finally:
            trans.rollback()                                    # leave the shared database untouched
    database.reconcile(engine, df)                              # and prove it is clean again


@pytest.fixture(params=BACKENDS)
def fresh(request, synthetic, tmp_path_factory):
    engine, cleanup = _new_engine(request.param, tmp_path_factory)
    try:
        database.load_dataframe(engine, synthetic)
        yield engine, synthetic
    finally:
        cleanup()


def test_failed_reload_keeps_the_previous_data(fresh, monkeypatch):
    engine, df = fresh
    real_insert = database.insert_frame

    def failing(conn, table, frame):
        if table == "transaction_features":
            raise RuntimeError("simulated failure half-way through the load")
        real_insert(conn, table, frame)
    monkeypatch.setattr(database, "insert_frame", failing)
    with pytest.raises(RuntimeError, match="simulated"):
        database.load_dataframe(engine, df.head(100))
    database.reconcile(engine, df)                             # still the complete, previous data


def test_failed_reconciliation_rolls_the_load_back(fresh, monkeypatch):
    engine, df = fresh
    real_frames = database.table_frames

    def corrupt_frames(data):
        frames = real_frames(data)
        frames["transactions"]["amount"] = frames["transactions"]["amount"] * 100
        return frames
    monkeypatch.setattr(database, "table_frames", corrupt_frames)
    with pytest.raises((database.ReconciliationError, exc.IntegrityError)):
        database.load_dataframe(engine, df)
    monkeypatch.setattr(database, "table_frames", real_frames)
    database.reconcile(engine, df)                             # corrupted load was never committed


def test_reload_refuses_to_delete_predictions_unless_forced(fresh):
    engine, df = fresh
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO model_predictions VALUES ('model_a', 'split_random', 1, 0.9, 0.5, 1)"))
    with pytest.raises(database.PredictionsWouldBeLost, match="1 rows"):
        database.load_dataframe(engine, df)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM model_predictions")).scalar_one() == 1
    database.load_dataframe(engine, df, force=True)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM model_predictions")).scalar_one() == 0


@pytest.mark.parametrize("statement", [
    "INSERT INTO transactions VALUES (999999, 10, 0, -5.00, 1, 0, FALSE, 1, FALSE, FALSE, 'train', 'train')",   # amount < 0
    "INSERT INTO transactions VALUES (999999, 10, 0, 5.00, 3, 2, FALSE, 1, FALSE, FALSE, 'train', 'train')",    # label 2
    "INSERT INTO transactions VALUES (999999, 10, 0, 5.00, 3, 0, FALSE, 1, FALSE, FALSE, 'train2', 'train')",   # bad split
    "INSERT INTO transactions VALUES (999999, 356400, 99, 5.00, 3, 0, FALSE, 1, FALSE, FALSE, 'train', 'train')",  # FK: no hour 99
    "INSERT INTO transactions VALUES (999999, 10, 0, 5.00, 9, 0, FALSE, 1, FALSE, FALSE, 'train', 'train')",    # FK: no band 9
    "UPDATE dim_hour SET day_number = 1 WHERE elapsed_hour = 30",                                               # day != hour/24+1
    "UPDATE dim_hour SET is_assumed_night = TRUE WHERE elapsed_hour = 12",                                      # night flag wrong
    "INSERT INTO transactions VALUES (1, 10, 0, 5.00, 3, 0, FALSE, 1, FALSE, FALSE, 'train', 'train')",         # duplicate id
    "INSERT INTO transactions VALUES (999999, 3600, 0, 5.00, 3, 0, FALSE, 1, FALSE, FALSE, 'train', 'train')",  # hour != time/3600
    "INSERT INTO transactions VALUES (999999, 10, 0, 5.00, 3, 0, FALSE, 1, FALSE, TRUE, 'train', 'train')",     # zero flag wrong
    "INSERT INTO model_predictions VALUES ('m', 'split_random', 1, 1.5, 0.5, 1)",                               # score > 1
    "INSERT INTO model_predictions VALUES ('m', 'split_random', 999999, 0.5, 0.5, 1)",                          # unknown tx
    "INSERT INTO model_predictions VALUES ('m', 'split_random', 1, 0.2, 0.5, 1)",                               # label vs threshold
])
def test_schema_rejects_invalid_rows(loaded, statement):
    engine = loaded[0]
    with pytest.raises(exc.IntegrityError):
        with engine.begin() as conn:
            conn.exec_driver_sql(statement)


def test_amount_bands_match_the_eda_bands():
    amounts = pd.Series([0.0, 0.5, 1.0, 1.01, 10.0, 50.0, 100.0, 500.0, 1000.0, 1000.01])
    labels = dict((b[0], b[1]) for b in database.AMOUNT_BANDS)
    assert [labels[i] for i in database.band_id_for(amounts)] == list(eda.amount_band(amounts).astype(str))


# ---------------------------------------------------------------- query files and coverage of the brief
def test_query_files_are_well_formed():
    queries = database.load_queries()
    assert len(queries) == len({q.name for q in queries}) >= 20
    for q in queries:
        assert q.question and q.concepts and q.sql and not q.sql.rstrip().endswith(";"), q.name


def _sql_without_comments(sql: str) -> str:
    return "\n".join(line.split("--")[0] for line in sql.splitlines())


def test_queries_cover_every_sql_concept_in_the_brief():
    sql = "\n".join(_sql_without_comments(q.sql).upper() for q in database.load_queries())
    required = {
        "SELECT": r"\bSELECT\b", "WHERE": r"\bWHERE\b", "ORDER BY": r"\bORDER BY\b", "GROUP BY": r"\bGROUP BY\b",
        "HAVING": r"\bHAVING\b", "INNER JOIN": r"\bINNER JOIN\b", "LEFT JOIN": r"\bLEFT JOIN\b",
        "aggregates": r"\b(SUM|COUNT|AVG|MIN|MAX)\(", "CASE": r"\bCASE WHEN\b", "subquery": r"\(\s*SELECT\b",
        "CTE": r"^\s*WITH\b", "window function": r"\bOVER\s*\(",
    }
    missing = [name for name, pattern in required.items() if not re.search(pattern, sql, flags=re.MULTILINE)]
    assert not missing, missing


def test_customer_level_limitation_is_documented():
    text_ = (config.SQL_DIR / "business_queries.sql").read_text(encoding="utf-8").lower()
    assert "customer" in text_ and "not available" in text_
    assert any("customer-level" in note for note in database.REPORT_NOTES)


def test_split_statements_ignores_semicolons_in_comments():
    script = "-- a comment; with a semicolon\nCREATE TABLE a (x INTEGER);\n-- another; one\nCREATE TABLE b (y INTEGER);\n"
    assert database.split_statements(script) == ["CREATE TABLE a (x INTEGER)", "CREATE TABLE b (y INTEGER)"]


def test_query_parser_handles_blank_lines_and_trailing_comments(tmp_path):
    path = tmp_path / "q.sql"
    path.write_text("-- preamble\n\n-- name: one\n-- question: Q?\n-- concepts: SELECT\n\nSELECT 1 AS x;\n-- trailing note\n\n"
                    "-- name: two\n-- question: Q2?\n-- concepts: WHERE\nSELECT 2 AS y\n-- inside comment\nWHERE 1 = 1;\n",
                    encoding="utf-8")
    one, two = database.load_queries([path])
    assert (one.name, one.question, one.sql) == ("one", "Q?", "SELECT 1 AS x")
    assert two.sql == "SELECT 2 AS y\n-- inside comment\nWHERE 1 = 1"


# ---------------------------------------------------------------- results, configuration and secrets
def test_decimal_results_from_the_driver_become_numbers(tmp_path):
    """PostgreSQL returns NUMERIC as Decimal. Simulate that with SQLite's converter hook and go through run_query."""
    import sqlite3
    sqlite3.register_converter("DEC", lambda b: Decimal(b.decode()))
    engine = create_engine(URL.create("sqlite", database=str(tmp_path / "d.db")),
                           connect_args={"detect_types": sqlite3.PARSE_COLNAMES})
    got = database.run_query(engine, "SELECT '407' AS \"whole [DEC]\", '82.7' AS \"pct [DEC]\"")
    engine.dispose()
    assert str(got["whole"].dtype) == "Int64" and got["whole"].iloc[0] == 407
    assert got["pct"].dtype == float and got["pct"].iloc[0] == pytest.approx(82.7)


def test_report_never_rounds_beyond_the_query():
    assert database._format_value(25_162_590.01) == "25,162,590.01"
    assert database._format_value(0.17274) == "0.1727" and database._format_value(1081) == "1,081"


def test_decimal_results_become_numbers():
    whole = database._numeric_from_decimal(pd.Series([Decimal("1081"), Decimal("19")], dtype=object))
    money = database._numeric_from_decimal(pd.Series([Decimal("25162590.01"), Decimal("0.00")], dtype=object))
    assert str(whole.dtype) == "Int64" and list(whole) == [1081, 19]
    assert money.dtype == float and money.iloc[0] == pytest.approx(25_162_590.01)


def test_report_shows_values_exactly_and_all_hours(loaded, tmp_path):
    engine, df, results, _ = loaded
    queries = database.load_queries()
    all_results = {q.name: results[q.name] for q in queries}
    database.write_results(engine, all_results, queries, results_dir=tmp_path / "csv", report_path=tmp_path / "r.md")
    report = (tmp_path / "r.md").read_text(encoding="utf-8")
    total = all_results["q01_overview"].iloc[0]["total_amount"]
    assert f"{total:,.2f}".rstrip("0").rstrip(".") in report                    # no rounding beyond the query's
    section = report.split("## q06_hourly_profile")[1].split("## ")[0]
    assert section.count("\n| ") >= 48 and "more rows" not in section            # every hour is shown
    for q in queries:
        assert f"## {q.name}" in report
        assert len(pd.read_csv(tmp_path / "csv" / f"{q.name}.csv")) == len(all_results[q.name])
    for note in database.REPORT_NOTES:
        assert note in report


def test_run_command_reconciles_before_publishing(monkeypatch, fresh, tmp_path):
    engine, df = fresh
    monkeypatch.setattr(database, "get_engine", lambda *a, **k: engine)
    monkeypatch.setattr(database, "load_processed_data", lambda: df.assign(Amount=df["Amount"] + 1))   # source drifted
    monkeypatch.setattr(database, "RESULTS_REPORT", tmp_path / "r.md")
    monkeypatch.setattr(database, "RESULTS_DIR", tmp_path / "csv")

    def must_not_publish(*args, **kwargs):
        raise AssertionError("results were written from a database that does not match the source")
    monkeypatch.setattr(database, "write_results", must_not_publish)
    with pytest.raises(database.ReconciliationError):
        database.main(["run"])


def test_command_line_all_loads_runs_and_reports(monkeypatch, synthetic, tmp_path, capsys):
    engine = database.get_engine(URL.create("sqlite", database=str(tmp_path / "cli.db")))
    monkeypatch.setattr(database, "get_engine", lambda *a, **k: engine)
    monkeypatch.setattr(database, "load_processed_data", lambda: synthetic)
    monkeypatch.setattr(database, "RESULTS_REPORT", tmp_path / "r.md")
    monkeypatch.setattr(database, "RESULTS_DIR", tmp_path / "csv")
    # never read the real prediction files into a synthetic database
    monkeypatch.setattr(database, "PREDICTIONS_CSV", tmp_path / "missing_predictions.csv")
    monkeypatch.setattr(database, "THRESHOLDS_CSV", tmp_path / "missing_thresholds.csv")
    (tmp_path / "csv").mkdir()
    (tmp_path / "csv" / "r01_risk_band_summary_test.csv").write_text("stale\n", encoding="utf-8")   # from an earlier run
    database.main(["all"])
    out = capsys.readouterr().out
    assert "Loaded and reconciled" in out and f"{len(synthetic):,} transactions" in out
    assert "No predictions loaded" in out and "the prediction / cut-off files are missing" in out
    assert (tmp_path / "r.md").exists() and len(list((tmp_path / "csv").glob("*.csv"))) == len(QUERY_NAMES)
    assert not (tmp_path / "csv" / "r01_risk_band_summary_test.csv").exists()      # stale risk result removed
    engine.dispose()


def test_command_line_all_with_prediction_files_runs_the_risk_queries(monkeypatch, synthetic, tmp_path, capsys):
    from tests.test_risk_sql import synthetic_predictions
    pred, thr = synthetic_predictions(synthetic)
    pred.to_csv(tmp_path / "pred.csv", index=False)
    thr.to_csv(tmp_path / "thr.csv", index=False)
    engine = database.get_engine(URL.create("sqlite", database=str(tmp_path / "cli.db")))
    monkeypatch.setattr(database, "get_engine", lambda *a, **k: engine)
    monkeypatch.setattr(database, "load_processed_data", lambda: synthetic)
    monkeypatch.setattr(database, "RESULTS_REPORT", tmp_path / "r.md")
    monkeypatch.setattr(database, "RESULTS_DIR", tmp_path / "csv")
    monkeypatch.setattr(database, "PREDICTIONS_CSV", tmp_path / "pred.csv")
    monkeypatch.setattr(database, "THRESHOLDS_CSV", tmp_path / "thr.csv")
    database.main(["all"])
    out = capsys.readouterr().out
    assert f"Loaded and reconciled {len(pred):,} model predictions and {len(thr)} risk cut-offs" in out
    risk_names = [q.name for q in database.load_queries(database.RISK_QUERY_FILES)]
    csvs = {p.stem for p in (tmp_path / "csv").glob("*.csv")}
    assert len(csvs) == len(QUERY_NAMES) + len(risk_names) and set(risk_names) <= csvs
    report = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert all(f"## {name}" in report for name in risk_names)
    # "run" on its own reconciles the stored predictions with the files again; a changed file is refused
    database.main(["run"])
    thr.loc[thr.index[0], "cut_off"] = thr.loc[thr.index[0], "cut_off"] * 0.999
    thr.to_csv(tmp_path / "thr.csv", index=False)
    with pytest.raises(database.PredictionsMismatch):
        database.main(["run"])
    engine.dispose()


def test_env_file_and_url_precedence(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nFRAUD_DB_URL=postgresql+psycopg2://u:secret@localhost:5432/db\nOTHER=1\n", encoding="utf-8")
    assert database.read_env_file(env)["FRAUD_DB_URL"].endswith("/db")
    monkeypatch.setattr(database, "ENV_PATH", env)
    monkeypatch.delenv("FRAUD_DB_URL", raising=False)
    assert database.configured_url().startswith("postgresql")
    monkeypatch.setenv("FRAUD_DB_URL", "sqlite:///x.db")
    assert database.configured_url() == "sqlite:///x.db"


def test_password_is_never_shown():
    engine = create_engine("postgresql+psycopg2://fraud_analyst:VerySecret123@localhost:5432/fraud_analytics")
    assert "VerySecret123" not in database.describe(engine)


def _setup_module():
    spec = importlib.util.spec_from_file_location("setup_db", config.PROJECT_ROOT / "scripts" / "setup_database.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_script_keeps_other_env_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text("KEEP=1\nFRAUD_DB_URL=old\n", encoding="utf-8")
    _setup_module().write_env_value("FRAUD_DB_URL", "new", env)
    assert env.read_text(encoding="utf-8").splitlines() == ["KEEP=1", "FRAUD_DB_URL=new"]


def test_setup_script_never_prints_or_sends_the_plain_password():
    source = (config.PROJECT_ROOT / "scripts" / "setup_database.py").read_text(encoding="utf-8")
    secrets_ = {"app_password", "admin_password", "verifier", "url"}
    for line in (l for l in source.splitlines() if "print(" in l):
        used = set(re.findall(r"\{([A-Za-z_][A-Za-z_0-9.]*)", line))       # names inside f-string braces
        assert not (used & secrets_), line
    assert "encrypt_password(" in source and "(app_password,)" not in source


# ---------------------------------------------------------------- the REAL data
real = pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="run python -m src.data_cleaning first")


@real
def test_real_data_queries_match_phase_2_and_3(tmp_path_factory):
    from src.data_loader import load_processed_data
    engine = database.get_engine(URL.create("sqlite", database=str(tmp_path_factory.mktemp("real") / "real.db")))
    database.load_dataframe(engine, load_processed_data())
    r = database.run_all(engine)
    summary = json.loads((config.REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    row = r["q01_overview"].iloc[0]
    assert row["transactions"] == config.EXPECTED_ROWS and row["frauds"] == config.EXPECTED_FRAUD_ROWS
    assert row["fraud_amount"] == pytest.approx(summary["kpis"]["fraud_amount"], abs=0.01)
    assert r["b02_exposure_by_fraud_decile"].iloc[0]["share_of_fraud_value_pct"] == pytest.approx(
        summary["fraud_value_concentration"]["top_10pct"]["share_of_fraud_value_pct"], abs=0.01)
    dup = r["q12_duplicate_records"].iloc[0]
    assert (dup["extra_copies"], dup["duplicated_records"], dup["duplicated_fraud_records"]) == (1_081, 773, 13)
    assert (dup["found_only_by_sql"], dup["flagged_only_by_phase_2"]) == (0, 0)
    q8 = r["b08_holdout_night_coverage"]
    assert q8.loc[q8["split_method"] == "chronological", "night_rows"].sum() == 0
    engine.dispose()
