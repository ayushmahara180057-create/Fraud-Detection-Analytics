"""
Tests for the Phase 6 SQL layer: loading predictions and risk cut-offs (src/database.py), the v_risk_scored view and
sql/risk_queries.sql. Same idea as tests/test_database.py: every risk query's full result is compared with an
independent pandas calculation, on every configured database.

The artificial predictions plant the cases that break band logic: scores exactly ON each cut-off, one step (ulp) below
it, 0.0 and tied scores of 1.0; a second model with DIFFERENT cut-offs; and both parts (validation and test).
"""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from src import database, eda
from src import risk_analysis as ra
from tests.test_database import BACKENDS, _new_engine, synthetic_processed

BUDGETS = {"band": (2.0, 10.0), "scenario": (1.0, 2.0, 5.0, 10.0, 20.0)}
MODELS = (("m_time", "split_time", "time_split", 11), ("m_random", "split_random", "split", 23))
RISK_QUERIES = {q.name: q for q in database.load_queries(database.RISK_QUERY_FILES)}


def _cut(val_scores: np.ndarray, budget: float) -> float:
    """A cut-off that IS one of the validation scores (non-round, and validation rows sit exactly on it)."""
    k = max(1, round(budget * len(val_scores) / 100))      # 10x the real budget: the synthetic data is small
    return float(np.sort(val_scores)[::-1][min(k, len(val_scores)) - 1])


def synthetic_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two models (one per split column) with DIFFERENT, non-round cut-offs taken from their own validation scores,
    true validation_rows / validation_alerts, each model's decision threshold = its High band cut-off, and planted
    test rows: scores exactly ON each band cut-off, one step (ulp) below it, 0.0, and three tied scores of 1.0."""
    frames, cuts = [], []
    for model, split_column, column, seed in MODELS:
        part = df[df[column].isin(["validation", "test"])]
        scores = np.random.default_rng(seed).random(len(part)) ** 4
        frame = pd.DataFrame({"model_name": model, "split_column": split_column, "part": part[column].to_numpy(),
                              "transaction_id": part["transaction_id"].to_numpy(), "risk_score": scores})
        val = frame.loc[frame["part"] == "validation", "risk_score"].to_numpy()
        model_cuts = {b: _cut(val, b) for b in sorted(set(BUDGETS["band"]) | set(BUDGETS["scenario"]))}
        high, medium = model_cuts[2.0], model_cuts[10.0]
        test_rows = frame.index[frame["part"] == "test"]
        planted = [high, np.nextafter(high, 0), medium, np.nextafter(medium, 0), 0.0, 1.0, 1.0, 1.0]
        frame.loc[test_rows[:len(planted)], "risk_score"] = planted
        frame["decision_threshold"] = high
        frame["predicted_fraud"] = (frame["risk_score"] >= high).astype(int)
        frames.append(frame)
        for kind, budgets in BUDGETS.items():
            for budget in budgets:
                cuts.append({"model_name": model, "split_column": split_column, "kind": kind, "budget_per_1000": budget,
                             "cut_off": model_cuts[budget], "chosen_on": "validation", "validation_rows": len(val),
                             "validation_alerts": int((val >= model_cuts[budget]).sum())})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(cuts)


def model_cuts(thr: pd.DataFrame, split_column: str) -> tuple[float, float, dict[float, float]]:
    """(high, medium, {scenario budget: cut-off}) of the model stored for one split column."""
    mine = thr[thr["split_column"] == split_column]
    bands = mine[mine["kind"] == "band"]["cut_off"]
    scen = mine[mine["kind"] == "scenario"]
    return float(bands.max()), float(bands.min()), dict(zip(scen["budget_per_1000"], scen["cut_off"]))


def oracle(df: pd.DataFrame, pred: pd.DataFrame, thr: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every risk query computed in pandas from the source frames (own band, hour and amount-band logic)."""
    HIGH, MEDIUM, SCENARIOS = model_cuts(thr, "split_time")
    tx = df.set_index("transaction_id")
    p = pred[(pred["split_column"] == "split_time") & (pred["part"] == "test")].copy()
    p = p.join(tx[["Time", "Amount", "Class"]], on="transaction_id")
    p["band"] = np.where(p["risk_score"] >= HIGH, "High", np.where(p["risk_score"] >= MEDIUM, "Medium", "Low"))
    p["hour"] = p["Time"].round().astype(int) // 3600
    p["amount"] = p["Amount"].round(2)
    labels = eda.amount_band(p["Amount"]).astype(str)
    p["band_label"] = labels
    p["band_id"] = labels.map({label: i + 1 for i, label in enumerate(eda.AMOUNT_BAND_LABELS)}).astype(int)
    fraud = p["Class"] == 1
    n, n_fraud = len(p), int(fraud.sum())
    out = {}
    g = p.groupby("band")
    r01 = pd.DataFrame({"transactions": g.size(), "labelled_frauds": g["Class"].sum(),
                        "labelled_fraud_value": p[fraud].groupby("band")["amount"].sum()}).fillna(0).reset_index()
    r01["per_1000_transactions"] = 1000 * r01["transactions"] / n
    r01["fraud_rate_pct"] = 100 * r01["labelled_frauds"] / r01["transactions"]
    r01["share_of_test_frauds_pct"] = 100 * r01["labelled_frauds"] / n_fraud
    r01["genuine_payments"] = r01["transactions"] - r01["labelled_frauds"]
    r01["order"] = r01["band"].map({"High": 1, "Medium": 2, "Low": 3})
    out["r01_risk_band_summary_test"] = r01.sort_values("order").rename(columns={"band": "risk_band"})[
        ["risk_band", "transactions", "per_1000_transactions", "labelled_frauds", "fraud_rate_pct", "share_of_test_frauds_pct",
         "labelled_fraud_value", "genuine_payments"]]
    high = p[p["band"] == "High"].sort_values(["risk_score", "transaction_id"], ascending=[False, True]).head(25)
    out["r02_alert_queue_test"] = pd.DataFrame({
        "priority_rank": np.arange(1, len(high) + 1), "transaction_id": high["transaction_id"], "elapsed_hour": high["hour"],
        "hour_of_day_assumed": high["hour"] % 24, "amount": high["amount"], "amount_band": high["band_label"],
        "risk_score": high["risk_score"], "actual_fraud_label_historical": high["Class"]})
    rows = []
    for (bid, label), grp in p.groupby(["band_id", "band_label"]):
        f = grp["Class"] == 1
        rows.append({"amount_band_id": bid, "amount_band": label, "transactions": len(grp),
                     "high_alerts": int((grp["band"] == "High").sum()), "medium_watch": int((grp["band"] == "Medium").sum()),
                     "labelled_frauds": int(f.sum()), "labelled_frauds_alerted": int((f & (grp["band"] == "High")).sum()),
                     "labelled_fraud_value_not_alerted": float(grp.loc[f & (grp["band"] != "High"), "amount"].sum())})
    out["r03_risk_band_by_amount_band_test"] = pd.DataFrame(rows).sort_values("amount_band_id")
    rows = []
    for hour, grp in p.groupby("hour"):
        rows.append({"elapsed_hour": hour, "hour_of_day_assumed": hour % 24, "transactions": len(grp),
                     "high_alerts": int((grp["band"] == "High").sum()), "expected_high_alerts": 2.0 * len(grp) / 1000,
                     "labelled_frauds_alerted": int(((grp["band"] == "High") & (grp["Class"] == 1)).sum())})
    out["r04_alerts_by_hour_test"] = pd.DataFrame(rows).sort_values("elapsed_hour")
    rows = []
    for budget, cut in sorted(SCENARIOS.items()):
        a = p[p["risk_score"] >= cut]
        if len(a):
            f = a["Class"] == 1
            rows.append({"budget_per_1000": budget, "cut_off": cut, "alerts": len(a), "labelled_frauds_alerted": int(f.sum()),
                         "labelled_fraud_value_alerted": float(a.loc[f, "amount"].sum()), "genuine_payments_alerted": int((~f).sum()),
                         "genuine_value_alerted": float(a.loc[~f, "amount"].sum())})
    out["r05_scenario_budgets_test"] = pd.DataFrame(rows)
    return out


DECIMALS = {"per_1000_transactions": 2, "fraud_rate_pct": 3, "share_of_test_frauds_pct": 1, "labelled_fraud_value": 2,
            "expected_high_alerts": 2, "labelled_fraud_value_not_alerted": 2, "labelled_fraud_value_alerted": 2,
            "genuine_value_alerted": 2}


def assert_same(actual: pd.DataFrame, expected: pd.DataFrame, name: str):
    assert len(expected) > 0, f"{name}: the oracle is empty - the test would check nothing"
    assert list(actual.columns) == list(expected.columns), name
    assert len(actual) == len(expected), name
    for col in expected.columns:
        a, e = actual[col].reset_index(drop=True), expected[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(e):
            tol = 0.5 * 10 ** -DECIMALS[col] + 1e-9 if col in DECIMALS else 1e-12
            assert np.allclose(a.astype(float), e.astype(float), atol=tol, rtol=0), (name, col)
        else:
            assert (a.astype(str) == e.astype(str)).all(), (name, col)


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_processed()


@pytest.fixture(scope="module", params=BACKENDS)
def risk_db(request, synthetic, tmp_path_factory):
    engine, cleanup = _new_engine(request.param, tmp_path_factory)
    try:
        database.load_dataframe(engine, synthetic)
        pred, thr = synthetic_predictions(synthetic)
        check = database.load_predictions(engine, pred, thr)
        yield engine, synthetic, pred, thr, check
    finally:
        cleanup()


@pytest.mark.parametrize("name", sorted(RISK_QUERIES))
def test_risk_query_matches_pandas(risk_db, name):
    engine, df, pred, thr, _ = risk_db
    actual = database.run_query(engine, RISK_QUERIES[name].sql)
    assert_same(actual, oracle(df, pred, thr)[name], name)


def test_planted_boundary_scores_get_the_right_band(risk_db):
    engine, _, pred, thr, _ = risk_db
    for model, split_column, _, _ in MODELS:
        planted = pred[(pred["model_name"] == model) & (pred["part"] == "test")].head(8)
        ids = ", ".join(str(int(i)) for i in planted["transaction_id"])
        got = database.run_query(engine, f"SELECT transaction_id, risk_band FROM v_risk_scored WHERE split_column = "
                                         f"'{split_column}' AND transaction_id IN ({ids}) ORDER BY transaction_id")
        expected = dict(zip(planted["transaction_id"], ["High", "Medium", "Medium", "Low", "Low", "High", "High", "High"]))
        assert dict(zip(got["transaction_id"], got["risk_band"])) == expected, model
        # and the Python band rule agrees with the SQL view on every row of this model, with ITS OWN cut-offs
        high, medium, _ = model_cuts(thr, split_column)
        view = database.run_query(engine, f"SELECT risk_score, risk_band FROM v_risk_scored WHERE split_column = '{split_column}'")
        assert len(view) == int((pred["split_column"] == split_column).sum())
        assert (view["risk_band"].to_numpy() == ra.assign_bands(view["risk_score"], high, medium)).all(), model
    # the two models really have different cut-offs, so a view that mixed them up would fail above
    assert model_cuts(thr, "split_time")[:2] != model_cuts(thr, "split_random")[:2]


def test_tied_scores_are_ranked_by_transaction_id(risk_db):
    engine, _, pred, thr, _ = risk_db
    r02 = database.run_query(engine, RISK_QUERIES["r02_alert_queue_test"].sql)
    tied = r02[r02["risk_score"] == 1.0]
    assert len(tied) >= 3 and tied["priority_rank"].tolist() == list(range(1, len(tied) + 1))
    assert tied["transaction_id"].is_monotonic_increasing


def test_load_reconciles_and_is_idempotent(risk_db):
    engine, _, pred, thr, check = risk_db
    assert check["prediction_rows"] == len(pred) and check["cut_offs"] == len(thr)
    again = database.load_predictions(engine, pred, thr)
    assert again == check
    with engine.connect() as conn:
        assert database.stored_predictions(conn) == len(pred)
    view = database.run_query(engine, "SELECT split_column, part, COUNT(*) AS n FROM v_risk_scored GROUP BY split_column, part")
    assert int(view["n"].sum()) == len(pred)                       # no row lost its band or its part


def test_every_risk_query_reports_test_rows_of_the_saved_model_only():
    for name, q in RISK_QUERIES.items():
        sql = " ".join(q.sql.split())
        assert "split_column = 'split_time'" in sql and "part = 'test'" in sql, name


@pytest.fixture(params=BACKENDS)
def fresh(request, synthetic, tmp_path_factory):
    engine, cleanup = _new_engine(request.param, tmp_path_factory)
    try:
        database.load_dataframe(engine, synthetic)
        yield engine, synthetic
    finally:
        cleanup()


def _broken(kind: str, pred: pd.DataFrame, thr: pd.DataFrame):
    pred, thr = pred.copy(), thr.copy()
    m_time = pred["model_name"] == "m_time"
    if kind == "mislabelled_part":
        # swap the part of one validation and one test row, both far below every cut-off: the files' counts still
        # agree, so only the reconciliation through the view (part taken from the transactions table) can catch it
        low = pred["risk_score"] < thr["cut_off"].min()
        v = pred.index[m_time & low & (pred["part"] == "validation")][0]
        t = pred.index[m_time & low & (pred["part"] == "test")][-1]
        pred.loc[[v, t], "part"] = ["test", "validation"]
    elif kind == "two_models_one_split":
        pred.loc[pred.index[:3], "model_name"] = "m_other"
    elif kind == "missing_band_cut":
        thr = thr.drop(thr.index[(thr["kind"] == "band")][0])
    elif kind == "training_rows":
        pred.loc[pred.index[:3], "part"] = "train"
    elif kind == "stale_high_cut_off":           # High band cut-off from another run: no longer the decision threshold
        row = thr.index[(thr["model_name"] == "m_time") & (thr["kind"] == "band") & (thr["budget_per_1000"] == 2.0)][0]
        thr.loc[row, "cut_off"] = np.nextafter(thr.loc[row, "cut_off"], 1)
    elif kind == "stale_alert_count":            # a scenario cut-off whose validation count does not match the scores
        row = thr.index[(thr["model_name"] == "m_random") & (thr["kind"] == "scenario")][-1]
        thr.loc[row, "validation_alerts"] += 1
    elif kind == "predicted_fraud_off":
        row = pred.index[m_time & (pred["risk_score"] < pred["decision_threshold"])][0]
        pred.loc[row, "predicted_fraud"] = 1
    return pred, thr


BROKEN = ["mislabelled_part", "two_models_one_split", "missing_band_cut", "training_rows", "stale_high_cut_off",
          "stale_alert_count", "predicted_fraud_off"]


@pytest.mark.parametrize("kind", BROKEN)
def test_bad_prediction_files_are_refused_and_rolled_back(fresh, kind):
    engine, df = fresh
    good_pred, good_thr = synthetic_predictions(df)
    database.load_predictions(engine, good_pred, good_thr)
    bad_pred, bad_thr = _broken(kind, good_pred, good_thr)
    assert not (bad_pred.equals(good_pred) and bad_thr.equals(good_thr)), kind      # the case really changed something
    with pytest.raises(database.PredictionsMismatch):
        database.load_predictions(engine, bad_pred, bad_thr)
    assert database.reconcile_predictions(engine, good_pred, good_thr)["prediction_rows"] == len(good_pred)   # unchanged


def test_good_files_pass_the_file_checks(synthetic):
    pred, thr = synthetic_predictions(synthetic)
    database._prediction_frames(pred, thr)           # does not raise


def test_reload_keeps_predictions_when_the_files_are_given(fresh):
    engine, df = fresh
    pred, thr = synthetic_predictions(df)
    database.load_predictions(engine, pred, thr)
    with pytest.raises(database.PredictionsWouldBeLost):
        database.load_dataframe(engine, df)
    check = database.load_dataframe(engine, df, predictions=(pred, thr))
    assert check["predictions"]["prediction_rows"] == len(pred)
    database.load_dataframe(engine, df, force=True)
    with engine.connect() as conn:
        assert database.stored_predictions(conn) == 0
        assert conn.execute(text("SELECT COUNT(*) FROM risk_thresholds")).scalar_one() == 0


# ---------------------------------------------------------------- the real database (skipped until loaded)
def _real_engine():
    return database.get_engine(database.URL.create("sqlite", database=database.SQLITE_PATH.as_posix()))


def _real_database_ready() -> bool:
    if not database.SQLITE_PATH.exists() or database.read_prediction_files() is None:
        return False
    engine = _real_engine()
    try:                                    # always close the connection (an open one is a ResourceWarning)
        with engine.connect() as conn:
            return database.inspect(conn).has_table("risk_thresholds") and database.stored_predictions(conn) > 0
    finally:
        engine.dispose()


@pytest.mark.skipif(not _real_database_ready(), reason="run python -m src.risk_analysis and python -m src.database all first")
def test_real_database_bands_match_python_row_by_row():
    engine = _real_engine()
    try:
        pred, thr = database.read_prediction_files()
        database.reconcile_predictions(engine, pred, thr)
        view = database.run_query(engine, "SELECT transaction_id, risk_score, risk_band FROM v_risk_scored "
                                          "WHERE split_column = 'split_time' ORDER BY transaction_id")
    finally:
        engine.dispose()
    bands = thr[(thr["split_column"] == "split_time") & (thr["kind"] == "band")]
    high, medium = bands["cut_off"].max(), bands["cut_off"].min()
    assert len(view) == int((pred["split_column"] == "split_time").sum())
    assert (view["risk_band"].to_numpy() == ra.assign_bands(view["risk_score"], high, medium)).all()
