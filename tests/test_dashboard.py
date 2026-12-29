"""
Tests for the Phase 7 Power BI build kit (src/dashboard_export.py, dashboard_spec.py, dashboard_docs.py, dashboard_preview.py).

pytest cannot run DAX (the measures were run in Power BI Desktop's engine separately - README, Phase 7), so these tests
check everything around it:
* small hand-made examples for the export logic and the oracle's filter rules (including the blank-prediction trap);
* the real exported CSVs: keys, sort columns, text, and every number against its source;
* every CHECK value against numbers computed INDEPENDENTLY in Phases 3-6 and by the SQL queries;
* lint rules on the DAX text: references exist, nothing sums the risk score, look-up filters equal their twin's, every
  fixed scope removes its whole dimension, and no number is printed or divided while it can be BLANK;
* the Power Query code, the theme, the docs' honesty and the mock-ups.
"""
import json
import re

import numpy as np
import pandas as pd
import pytest

from src import config
from src import dashboard_docs as dd
from src import dashboard_export as de
from src import dashboard_spec as ds
from src import risk_analysis as ra


# ---------------------------------------------------------------- small hand-made examples
def _tiny():
    """8 transactions: 2 train, 2 excluded duplicates, 2 validation, 2 test; frauds in every part."""
    df = pd.DataFrame({
        "transaction_id": range(1, 9),
        "Time": [0.0, 100.0, 50.0, 60.0, 4000.0, 4100.0, 8000.0, 8100.0],
        "Amount": [10.0, 0.0, 5.0, 5.0, 2000.0, 3.0, 50.0, 0.5],
        "Class": [1, 0, 1, 0, 1, 0, 1, 0],
        "is_exact_duplicate": [False, False, True, True, False, False, False, False],
        "time_split": ["train", "train", "excluded_duplicate", "excluded_duplicate", "validation", "validation", "test", "test"],
    })
    pred = pd.DataFrame({"model_name": "m", "split_column": "split_time", "part": ["validation", "validation", "test", "test"],
                         "transaction_id": [5, 6, 7, 8], "risk_score": [0.9, 0.1, 0.05, 0.5], "decision_threshold": 0.5,
                         "predicted_fraud": [1, 0, 0, 1]})
    return df, pred


def test_fact_keeps_labels_and_predictions_apart_and_marks_unscored_rows():
    df, pred = _tiny()
    fact = de.fact_transactions(df, pred, "m", high_cut=0.5, medium_cut=0.08)
    assert fact["risk_band"].tolist() == ["Not scored"] * 4 + ["High", "Medium", "Low", "High"]
    assert fact["risk_score"].isna().sum() == 4 and fact["actual_fraud"].tolist() == df["Class"].tolist()
    assert fact["actual_class"].iloc[0] == "Fraud (actual label)" and fact["actual_class"].iloc[1] == "Legitimate (actual label)"
    assert fact["copy_status"].tolist()[2:4] == ["Extra duplicate copy"] * 2
    assert fact["fraud_burst_id"].isna().tolist() == [False, True, True, True, False, True, False, True]   # copies: no burst
    assert fact.loc[fact["time_split_part"] == "test", "risk_rank_in_part"].tolist() == [2, 1]   # 0.5 ranks above 0.05
    assert not any(c.startswith("V") for c in fact.columns)


@pytest.mark.parametrize("break_it", ["part_mismatch", "train_row_scored", "alert_set_differs", "unknown_split"])
def test_fact_refuses_inconsistent_inputs(break_it):
    df, pred = _tiny()
    if break_it == "part_mismatch":
        pred.loc[0, "part"] = "test"
    elif break_it == "train_row_scored":
        pred = pd.concat([pred, pd.DataFrame({"model_name": ["m"], "split_column": ["split_time"], "part": ["train"],
                                              "transaction_id": [1], "risk_score": [0.2], "decision_threshold": [0.5],
                                              "predicted_fraud": [0]})], ignore_index=True)
    elif break_it == "alert_set_differs":
        pred.loc[1, "predicted_fraud"] = 1
    else:
        df.loc[0, "time_split"] = "holdout"
    with pytest.raises(de.ExportMismatch):
        de.fact_transactions(df, pred, "m", high_cut=0.5, medium_cut=0.08)


def _consistent_sources():
    """The smallest input set check_sources accepts."""
    return {"model_results": {"deployed": {"model_name": "m", "threshold": 0.5}, "data_md5": "abc",
                              "time_split": {"chosen": {"name": "cand"}}},
            "risk_results": {"model_name": "m", "data_md5": "abc",
                             "config": {"is_default": True, "high_cut_off": 0.5, "medium_cut_off": 0.1}},
            "thresholds": pd.DataFrame({"model_name": ["m", "m"], "split_column": ["split_time"] * 2, "kind": ["band"] * 2,
                                        "cut_off": [0.5, 0.1]}),
            "predictions": pd.DataFrame({"model_name": ["m"], "split_column": ["split_time"]}),
            "scores": {"time_split__test__cand": np.zeros(1)}, "data_md5": "abc"}


@pytest.mark.parametrize("break_it", ["other_model", "other_data", "what_if_config", "stale_cut_off", "high_not_threshold",
                                      "no_predictions", "no_test_scores"])
def test_check_sources_refuses_inputs_from_different_runs(break_it):
    de.check_sources(_consistent_sources())                    # the consistent set passes
    s = _consistent_sources()
    if break_it == "other_model":
        s["risk_results"]["model_name"] = "other"
    elif break_it == "other_data":
        s["risk_results"]["data_md5"] = "xyz"
    elif break_it == "what_if_config":
        s["risk_results"]["config"]["is_default"] = False
    elif break_it == "stale_cut_off":
        s["thresholds"].loc[1, "cut_off"] = 0.2
    elif break_it == "high_not_threshold":
        s["model_results"]["deployed"]["threshold"] = 0.4
    elif break_it == "no_predictions":
        s["predictions"]["model_name"] = "other"
    else:
        s["scores"] = {}
    with pytest.raises(de.ExportMismatch):
        de.check_sources(s)


def test_curve_has_one_point_per_x_and_interpolated_precision():
    x = np.array([0.0, 0.5, 0.5, 1.0, 1.0])
    y = np.array([1.0, 0.4, 0.8, 0.3, 0.6])
    cx, cy = de._curve(x, y, envelope=True)
    assert cx.tolist() == [0.0, 0.5, 1.0] and cy.tolist() == [1.0, 0.8, 0.6]
    cx, cy = de._curve(np.array([0.2, 0.1, 0.2]), np.array([0.5, 0.9, 0.3]), envelope=True)
    assert cx.tolist() == [0.1, 0.2] and cy.tolist() == [0.9, 0.5]       # never below a point further right


def test_model_labels_are_readable():
    assert de.model_label("xgb_weighted_depth5") == "XGBoost, weighted, depth 5"
    assert de.model_label("logreg_smote01_alpha10") == "Logistic regression, SMOTE 0.1, alpha 10"
    assert de.model_label("always_legitimate") == "Baseline: always legitimate"
    assert de.model_label("something_new") == "something_new"


def _tiny_tables():
    df, pred = _tiny()
    fact = de.fact_transactions(df, pred, "m", high_cut=0.5, medium_cut=0.08)
    cm = pd.DataFrame({"op_code": ["budget_2"] * 2 + ["budget_5"] * 2, "cell": ["TP", "FN"] * 2, "count": [1, 2, 3, 4]})
    return ds.prepare({"fact_transactions": fact, "dim_hour": de.dim_hour(), "confusion_matrix_test": cm})


def test_oracle_never_counts_unscored_rows_as_not_alerted():
    """The blank-prediction trap: with no part filter, missed frauds are only scored frauds (validation + test)."""
    t = _tiny_tables()
    measures = {m.name: m for m in ds.build_measures("m")}
    ctx = ds.Ctx(t)
    assert measures["Labelled Frauds Not Alerted (FN)"].oracle(ctx) == 1          # the test fraud scored 0.05 (Low)
    assert measures["Alerted Labelled Frauds (TP)"].oracle(ctx) == 1               # the validation fraud scored 0.9
    naive = int(t["_fact_with_dims"]["actual_fraud"].sum()) - 1                    # 'not alerted' incl. unscored frauds
    assert naive == 3 != measures["Labelled Frauds Not Alerted (FN)"].oracle(ctx)
    assert measures["Scored Transactions"].oracle(ctx) == 4
    assert measures["Test Alerts"].oracle(ds.Ctx(t, part=["validation"])) == 1     # fixed scope overrides the part filter


def test_oracle_filter_rules_match_dax_semantics():
    t = _tiny_tables()
    measures = {m.name: m for m in ds.build_measures("m")}
    band8 = ds.Ctx(t, amount_band=[8])                                             # >1,000: one fraud of 2,000
    assert measures["Share of Labelled Frauds"].oracle(band8) == pytest.approx(1 / 4)   # REMOVEFILTERS(dim_amount_band)
    assert measures["Share of Labelled Fraud Value"].oracle(band8) == pytest.approx(2000 / 2065)
    assert measures["Share of Labelled Frauds"].oracle(ds.Ctx(t, amount_band=[8], dup=[0])) == pytest.approx(1 / 3)
    fn_cell = {("confusion_matrix_test", "cell"): ["FN"]}
    assert measures["CM Count"].oracle(ds.Ctx(t, fn_cell, op=["budget_2"])) == 2
    assert measures["CM Count"].oracle(ds.Ctx(t, fn_cell, op=["budget_2", "budget_5"])) is None   # HASONEVALUE guard
    assert measures["Precision (High Band)"].oracle(ds.Ctx(t, part=["test"])) == 0.0   # test alert (0.5) was genuine


def test_format_value_matches_power_bi_format_strings():
    assert ds.format_value(284807, "#,0") == "284,807"
    assert ds.format_value(0.001727, "0.000%") == "0.173%"
    assert ds.format_value(60127.97, "#,0.00") == "60,127.97"
    assert ds.format_value(None, "0.0%") == "(blank)"


# ---------------------------------------------------------------- the real exports (skipped until written)
EXPORTS = config.DASHBOARD_EXPORT_DIR
real = pytest.mark.skipif(not (EXPORTS / "fact_transactions.csv").exists() or not dd.CHECK_PATH.exists(),
                          reason="run python -m src.dashboard_export first")


@pytest.fixture(scope="module")
def exported():
    names = [p.stem for p in EXPORTS.glob("*.csv")]
    return {n: pd.read_csv(EXPORTS / f"{n}.csv", keep_default_na=True) for n in names}


@pytest.fixture(scope="module")
def sources():
    return {"mr": json.loads((config.REPORTS_DIR / "model_results.json").read_text(encoding="utf-8")),
            "rr": json.loads(ra.RISK_RESULTS_PATH.read_text(encoding="utf-8")),
            "eda": json.loads((config.REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))}


@real
def test_every_table_is_exported_with_plain_ascii_text_and_0_1_flags(exported):
    expected = {"fact_transactions", "dim_hour", "dim_amount_band", "dim_risk_band", "dim_part", "dim_operating_point",
                "band_mix_metric", "model_metrics", "model_comparison_validation", "confusion_matrix_test", "curve_points",
                "risk_exposure", "risk_queue_replay", "alert_rate_control", "alert_queue_test", "eda_segments_training"}
    assert expected <= set(exported)
    for name in expected:
        raw = (EXPORTS / f"{name}.csv").read_bytes()
        assert raw.isascii(), name
        frame = exported[name]
        for col in frame.columns:
            if col.startswith("is_") or col in ("actual_fraud", "outside_range"):
                assert set(frame[col].dropna().unique()) <= {0, 1}, (name, col)
    assert not any(re.fullmatch(r"[Vv]\d+", c) for f in exported.values() for c in f.columns)     # no anonymised features


@real
def test_fact_reconciles_with_the_processed_data_and_phase3(exported, sources):
    f, k = exported["fact_transactions"], sources["eda"]["kpis"]
    assert len(f) == k["transactions"] == config.EXPECTED_ROWS
    assert int(f["actual_fraud"].sum()) == k["fraud_transactions"] == config.EXPECTED_FRAUD_ROWS
    assert round(float(f.loc[f["actual_fraud"] == 1, "amount"].sum()), 2) == k["fraud_amount"]
    assert int(f.loc[f["is_exact_duplicate"] == 0, "actual_fraud"].sum()) == k["fraud_transactions_dedup"]
    assert f["transaction_id"].is_unique
    assert f["fraud_burst_id"].nunique() == sources["mr"]["protocol"]["all_bursts"]
    scored = f["risk_band"] != "Not scored"
    assert (scored == f["time_split_part"].isin(["validation", "test"])).all()
    assert f["risk_score"].notna().eq(scored).all() and f["risk_rank_in_part"].notna().eq(scored).all()


@real
def test_bands_reproduce_phase6_on_both_parts(exported, sources):
    f = exported["fact_transactions"]
    for part in ("validation", "test"):
        for b in sources["rr"][part]["bands"]:
            rows = f[(f["time_split_part"] == part) & (f["risk_band"] == b["band"])]
            assert len(rows) == b["rows"], (part, b["band"])
            assert int(rows["actual_fraud"].sum()) == b["actual_frauds"], (part, b["band"])
            assert round(float(rows.loc[rows["actual_fraud"] == 1, "amount"].sum()), 2) == pytest.approx(b["value_fraud_value"])


@real
def test_relationship_keys_exist_and_one_sides_are_unique(exported):
    for r in ds.RELATIONSHIPS:
        one = exported[r.one_table][r.one_column]
        assert one.is_unique, (r.one_table, r.one_column)
        many = exported[r.many_table][r.many_column].dropna()
        assert set(many) <= set(one), (r.many_table, r.many_column)


@real
def test_sort_by_columns_are_valid(exported):
    for table, pairs in ds.SORT_BY.items():
        for label, sort in pairs.items():
            frame = exported[table]
            assert frame.groupby(label)[sort].nunique().max() == 1, (table, label)    # Power BI refuses otherwise
            assert frame.groupby(sort)[label].nunique().max() == 1, (table, label)


@real
def test_spec_settings_point_at_real_columns(exported):
    for table, cols in ds.HIDDEN.items():
        assert cols <= set(exported[table].columns), table
    for (table, col) in list(ds.FORMATS) + list(ds.VISUAL_TITLES):
        assert col in exported[table].columns, (table, col)
    for (table, col), fmt in ds.FORMATS.items():
        assert not re.search(r"[$\u20b9\u20ac\u00a3]", fmt)                         # never a currency symbol


@real
def test_curves_are_plottable(exported):
    c = exported["curve_points"]
    assert not c.duplicated(["eval_code", "curve_code", "x"]).any()
    assert c["y"].between(0, 1).all() and c["x"].between(0, 1).all()
    for (_, code), g in c.groupby(["eval_code", "curve_code"]):
        g = g.sort_values("x")
        if code == "pr":
            assert (np.diff(g["y"].to_numpy()) <= 1e-12).all()                      # interpolated precision never rises
        else:
            assert (np.diff(g["y"].to_numpy()) >= -1e-12).all()                     # ROC never falls


@real
def test_model_tables_copy_phase5_exactly(exported, sources):
    mr = sources["mr"]
    t = mr["time_split"]
    mm = exported["model_metrics"]
    chosen = mr["deployed"]["model_name"]
    test = mm[(mm["model_code"] == chosen) & (mm["eval_code"] == "test_time")]
    op = t["test"]["operating_points"]["budget_2"]
    get = lambda code, opc: test[(test["metric_code"] == code) & (test["op_code"] == opc)]["value"].item()
    assert get("precision", "budget_2") == pytest.approx(op["precision"])
    assert get("recall", "budget_2") == pytest.approx(op["recall"])
    assert get("value_in_alerts_share", "budget_2") == pytest.approx(op["fraud_value_caught_pct"] / 100)
    assert get("pr_auc", "ranking") == pytest.approx(t["test"]["ranking"]["pr_auc"])
    # only the chosen model, the random-split twin and the baselines scored on test appear outside validation
    outside = set(mm.loc[mm["eval_code"] != "validation", "model_code"])
    assert outside == {chosen, mr["deployed"]["random_split_model_name"]} | \
        {k for k in t["baselines_test"] if not k.startswith("chosen_model")}
    assert set(mm.loc[mm["eval_code"] == "validation", "model_code"]) == {r["name"] for r in t["validation_table"]}
    cm = exported["confusion_matrix_test"]
    for code in ("budget_2", "budget_5", "budget_10", "max_f1"):
        got = dict(zip(cm.loc[cm["op_code"] == code, "cell"], cm.loc[cm["op_code"] == code, "count"]))
        o = t["test"]["operating_points"][code]
        assert got == {"TP": o["tp"], "FP": o["fp"], "FN": o["fn"], "TN": o["tn"]}


@real
def test_risk_tables_copy_phase6_exactly(exported, sources):
    rr = sources["rr"]
    ex = exported["risk_exposure"]
    for part in ("validation", "test"):
        for s in rr[part]["scenarios"]:
            rows = ex[(ex["part"] == part) & (ex["budget_per_1000"] == s["budget_per_1000"])]
            assert rows.loc[rows["action_code"] == "A", "share"].item() == pytest.approx(s["hold"]["share"])
            for latency, r in s["review_after_latency"].items():
                b = rows[(rows["action_code"] == "B") & (rows["review_minutes"] == int(latency))]
                assert b["share"].item() == pytest.approx(r["share"] if r["share"] is not None else np.nan, nan_ok=True)
    q = exported["risk_queue_replay"]
    assert set(q.loc[q["is_chosen_policy"] == 1, "policy_code"]) == {rr["queue"]["chosen_policy"]}
    ctl = exported["alert_rate_control"]
    for part in ("validation", "test"):
        for band, c in rr[part]["alert_rate_control"].items():
            assert ctl[(ctl["part"] == part) & (ctl["risk_band"] == band)]["alerts"].sum() == sum(h["alerts"] for h in c["hours"])


@real
def test_alert_rate_control_agrees_with_the_sql_query(exported):
    path = config.REPORTS_DIR / "sql_results" / "r04_alerts_by_hour_test.csv"
    if not path.exists():
        pytest.skip("run python -m src.database all first")
    sql = pd.read_csv(path).set_index("elapsed_hour")["high_alerts"]
    ctl = exported["alert_rate_control"]
    mine = ctl[(ctl["part"] == "test") & (ctl["risk_band"] == "High")].set_index("elapsed_hour")["alerts"]
    assert mine.sort_index().to_dict() == sql.sort_index().to_dict()


# ---------------------------------------------------------------- CHECK values vs independent sources
def _independent(sources: dict) -> dict:
    """The value each number CHECK row must have, taken from earlier phases' outputs (NOT from the export or the oracle).
    Keys are (where, measure) as written in check_values.csv."""
    mr, rr, eda = sources["mr"], sources["rr"], sources["eda"]
    k = eda["kpis"]
    t = mr["time_split"]
    op = t["test"]["operating_points"]["budget_2"]
    sv = t["validation_operating_points"]["budget_2"]
    band = {(p, b["band"]): b for p in ("validation", "test") for b in rr[p]["bands"]}
    scen = next(s for s in rr["test"]["scenarios"] if s["budget_per_1000"] == rr["config"]["high_per_1000"])
    ab = {r["band"]: r for r in eda["amount_bands"]}
    hod = {r["hour_of_day"]: r for r in eda["hour_of_day_assumed"]}
    vt = {r["name"]: r for r in t["validation_table"]}
    chosen = t["chosen"]["name"]
    runner = max((r for r in t["validation_table"] if r["name"] != chosen and r["role"] != "baseline"), key=lambda r: r["pr_auc"])
    ctl = {(b, h["elapsed_hour"]): h for b, c in rr["test"]["alert_rate_control"].items() for h in c["hours"]}
    queue = {r["policy"]: r for r in rr["queue"]["table"]["test"] if r["capacity_per_hour"] == 15}
    hb = "High band"
    P = "(all slicers on All)"
    out = {
        ("Card: Transactions", "Transactions"): k["transactions"],
        ("Card: Actual frauds", "Actual Fraud Transactions"): k["fraud_transactions"],
        ("Card: Fraud rate", "Fraud Rate"): k["fraud_rate_pct"] / 100,
        ("Card: Labelled fraud value", "Labelled Fraud Value"): k["fraud_amount"],
        (f"Card: Alerts - {hb} (test window)", "Test Alerts"): band[("test", "High")]["rows"],
        ("Card: Alerts labelled fraud", "Test Alerts Labelled Fraud"): op["tp"],
        ("Card: Genuine payments alerted", "Test Genuine Payments Alerted"): op["fp"],
        ("Amount table: Fraud row, Median", "Median Amount"): k["fraud_amount_median"],
        ("Amount table: Legitimate row, Median", "Median Amount"): k["legit_amount_median"],
        ("Amount table: Fraud row, Average", "Average Amount"): k["fraud_amount_mean"],
        ("Amount table: Legitimate row, Average", "Average Amount"): k["legit_amount_mean"],
        (f"Bar chart 1, bar >1,000, 'Share of Labelled Frauds' {P}", "Share of Labelled Frauds"): ab[">1,000"]["share_of_frauds_pct"] / 100,
        (f"Bar chart 1, bar >1,000, 'Share of Labelled Fraud Value' {P}", "Share of Labelled Fraud Value"):
            ab[">1,000"]["share_of_fraud_value_pct"] / 100,
        (f"Column chart 2, first column 0 (zero) {P}", "Fraud Rate"): ab["0 (zero)"]["fraud_rate_pct"] / 100,
        (f"Column chart 2, tooltip of >0 to 1 {P}", "Fraud Lift vs All Amount Bands"): ab[">0 to 1"]["lift"],
        (f"Column chart 3, column 11:00 {P}", "Actual Fraud Transactions (0 if none)"): hod[11]["frauds"],
        ("Band matrix, High row, Transactions", "Transactions"): band[("test", "High")]["rows"],
        ("Band matrix, High row, Band per 1000 Scored", "Band per 1000 Scored"): band[("test", "High")]["per_1000"],
        ("Band matrix, High row, Actual Fraud Transactions", "Actual Fraud Transactions"): band[("test", "High")]["actual_frauds"],
        ("Band matrix, High row, Fraud Bursts", "Fraud Bursts"): band[("test", "High")]["fraud_bursts"],
        ("Band matrix, High row, Labelled Fraud Value", "Labelled Fraud Value"): band[("test", "High")]["value_fraud_value"],
        ("Band matrix, Medium row, Transactions", "Transactions"): band[("test", "Medium")]["rows"],
        ("Band matrix, Medium row, Actual Fraud Transactions", "Actual Fraud Transactions"): band[("test", "Medium")]["actual_frauds"],
        ("Band matrix, Low row, Actual Fraud Transactions", "Actual Fraud Transactions"): band[("test", "Low")]["actual_frauds"],
        ("100% bar, 'Labelled frauds' bar, High segment (tooltip)", "Band Mix Value"): band[("test", "High")]["actual_frauds"],
        ("Card: Share of labelled fraud value alerted", "Share of Labelled Fraud Value Alerted"): scen["hold"]["share"],
        ("Card: Genuine payments per alerted fraud", "Genuine Payments per Alerted Fraud"): op["false_alarms_per_caught_fraud"],
        ("Card: Alerts per 1000 scored", "Alerts per 1000 Scored"): op["alerts_per_1000"],
        ("Exposure line chart, A line at any point (hover)", "Hold Share (A)"): scen["hold"]["share"],
        ("Card: PR-AUC", "Test PR-AUC"): t["test"]["ranking"]["pr_auc"],
        ("Card: No-skill PR-AUC", "Test No-Skill PR-AUC"): t["test"]["ranking"]["pr_auc_baseline"],
        ("Card: ROC-AUC", "Test ROC-AUC"): t["test"]["ranking"]["roc_auc"],
        ("Card: Precision", "Test Precision"): op["precision"],
        ("Card: Recall", "Test Recall"): op["recall"],
        ("Card: F1", "Test F1"): op["f1"],
        ("Confusion matrix, Fraud row x Alert column, CM Count", "CM Count"): op["tp"],
        ("Confusion matrix, Legitimate row x Alert column, CM Count", "CM Count"): op["fp"],
        ("Confusion matrix, Fraud row x No alert column, CM Count", "CM Count"): op["fn"],
        ("Confusion matrix, Legitimate row x No alert column, CM Count", "CM Count"): op["tn"],
        ("Confusion matrix, Fraud row x Alert column, CM Row Share", "CM Row Share"): op["recall"],
        ("Confusion matrix, Legitimate row x Alert column, CM Row Share", "CM Row Share"): op["false_positive_rate"],
        (f"Validation bars, bar '{de.model_label(chosen)}' (accent colour)", "Validation PR-AUC"): vt[chosen]["pr_auc"],
        (f"Validation bars, bar '{de.model_label(runner['name'])}' (grey)", "Validation PR-AUC"): runner["pr_auc"],
        ("Card above the alert list: Test Alerts (= rows in the list)", "Test Alerts"): op["alerts"],
        ("High control chart, hour 41, Control Rows in Band", "Control Rows in Band"): ctl[("High", 41)]["alerts"],
        ("High control chart, hour 41, Control Expected", "Control Expected"): ctl[("High", 41)]["expected"],
        ("High control chart, hour 41, Control High 99", "Control High 99"): ctl[("High", 41)]["high"],
        ("Medium control chart, hour 43, Control Rows in Band", "Control Rows in Band"): ctl[("Medium", 43)]["alerts"],
        ("Medium control chart, hour 43, Control Low 99", "Control Low 99"): ctl[("Medium", 43)]["low"],
        ("Checks page (no filters): card Fraud Bursts", "Fraud Bursts"): mr["protocol"]["all_bursts"],
        ("Checks page (no filters): card with visual filter copy_status = Original record", "Actual Fraud Transactions"):
            k["fraud_transactions_dedup"],
        ("Checks page (no filters): card Labelled Frauds Not Alerted (FN) - TRAP", "Labelled Frauds Not Alerted (FN)"):
            op["fn"] + sv["fn"],
        ("Checks page - validation (page filter part = validation): card Alerts (High Band)", "Alerts (High Band)"):
            band[("validation", "High")]["rows"],
        ("Checks page - validation: card Alerted Labelled Frauds (TP)", "Alerted Labelled Frauds (TP)"): sv["tp"],
        ("Checks page - test (page filter part = test): card Hold Share (A)", "Hold Share (A)"): scen["hold"]["share"],
    }
    for minutes, r in scen["review_after_latency"].items():
        out[(f"Exposure line chart, B point at {minutes} min (hover)", "Exposure Share")] = r["share"]
    names = rr["queue"]["policy_names"]
    for code, r in queue.items():
        out[(f"Queue chart, 15 reviews per hour, line '{names[code]}'", "Queue Frauds Reviewed in 30 min")] = \
            r["frauds_reviewed_within_30"]
    return out


@real
def test_every_number_check_value_equals_an_independent_source(sources, exported):
    checks = pd.read_csv(dd.CHECK_PATH)
    numbers = checks[~checks["is_text"]]
    ind = _independent(sources)
    covered = set()
    for r in numbers.itertuples():
        key = (r.where, r.measure)
        if key in ind:
            covered.add(key)
            assert float(r.expected) == pytest.approx(float(ind[key]), rel=1e-9, abs=1e-9), key
    # rows without an earlier-phase equivalent are checked here against the raw exports
    f = exported["fact_transactions"]
    mm = exported["model_metrics"]
    rest = {(r.where, r.measure): float(r.expected) for r in numbers.itertuples() if (r.where, r.measure) not in covered}
    for (where, measure), value in rest.items():
        if measure == "Fraud Bursts (0 if none)" and "11:00" in where:
            assert value == f.loc[(f["elapsed_hour"] % 24) == 11, "fraud_burst_id"].dropna().nunique()
        elif measure == "Actual Fraud Transactions (0 if none)" and "Bottom line chart, hour" in where:
            hour = int(where.split("hour ")[1].split(" ")[0])
            assert len(f[f["elapsed_hour"] == hour]) > 0 and value == f.loc[f["elapsed_hour"] == hour, "actual_fraud"].sum() == 0
        elif measure == "Model Metric":
            label = where.split("row '")[1].split("'")[0]
            row = mm[(mm["model_label"] == label) & (mm["metric_code"] == "pr_auc") & (mm["op_code"] == "ranking")
                     & (mm["eval_code"] != "validation")]
            assert value == pytest.approx(row["value"].item())
        elif measure == "Curve Y":
            x = float(where.split("x = ")[1].split(" ")[0])
            c = exported["curve_points"]
            row = c[(c["eval_code"] == "test_time") & (c["curve_code"] == "pr") & ((c["x"] - x).abs() < 1e-6)]
            assert value == pytest.approx(row["y"].item())
        else:
            raise AssertionError(f"CHECK row without an independent value: {where} / {measure}")


@real
def test_text_checks_carry_the_right_numbers(sources):
    checks = pd.read_csv(dd.CHECK_PATH).set_index("measure")["expected_display"]
    op = sources["mr"]["time_split"]["test"]["operating_points"]["budget_2"]
    assert f"{op['tp']} of {op['actual_frauds']} labelled frauds" in checks["Test Frauds Alerted Text"]
    assert f"{op['rows']:,} transactions, {op['actual_frauds']} labelled frauds" in checks["Test Window Text"]
    pr = op["intervals"]["pr_auc"]
    assert f"{pr['low']:.3f} to {pr['high']:.3f}" in checks["Test PR-AUC Interval Text"]
    assert f"Out of {op['tp']} alerted labelled frauds ({op['actual_frauds']} in the test window; the {op['fn']} not" \
        in checks["Queue Denominator Text"]


@real
def test_check_values_agree_with_the_sql_kpis():
    path = config.REPORTS_DIR / "sql_results" / "b01_kpi_dashboard.csv"
    if not path.exists():
        pytest.skip("run python -m src.database all first")
    sql = pd.read_csv(path).iloc[0]
    checks = pd.read_csv(dd.CHECK_PATH).set_index(["where", "measure"])["expected"]
    assert float(checks[("Card: Transactions", "Transactions")]) == sql["transactions"]
    assert float(checks[("Card: Actual frauds", "Actual Fraud Transactions")]) == sql["actual_frauds"]
    assert float(checks[("Card: Labelled fraud value", "Labelled Fraud Value")]) == pytest.approx(sql["actual_fraud_value"])
    r01 = pd.read_csv(config.REPORTS_DIR / "sql_results" / "r01_risk_band_summary_test.csv").set_index("risk_band")
    assert float(checks[("Band matrix, High row, Transactions", "Transactions")]) == r01.loc["High", "transactions"]
    assert float(checks[("Band matrix, High row, Actual Fraud Transactions", "Actual Fraud Transactions")]) == \
        r01.loc["High", "labelled_frauds"]


# ---------------------------------------------------------------- DAX lint, M code, theme, docs
@pytest.fixture(scope="module")
def measures(sources):
    return ds.build_measures(sources["mr"]["deployed"]["model_name"])


@real
def test_dax_references_exist_and_measures_are_defined_in_order(exported, measures):
    columns = {(t, c) for t, f in exported.items() for c in f.columns}
    names = [m.name for m in measures]
    assert len(names) == len(set(names))
    defined = set()
    for m in measures:
        dax = re.sub(r'"[^"]*"', '""', m.dax)                          # ignore text inside string literals
        for table, col in re.findall(r"\b([a-z_]+)\[([^\]]+)\]", dax):
            assert (table, col) in columns, (m.name, table, col)
        for ref in re.findall(r"(?<![\w\]])\[([^\]]+)\]", dax):
            assert ref in defined, (m.name, ref)                         # earlier measure (paste order works)
        defined.add(m.name)
        assert not re.search(r"(SUM|AVERAGE|SUMX|AVERAGEX|MAX|MIN|MEDIAN)\s*\(\s*fact_transactions\[risk_score\]", m.dax), m.name
        assert "ALL ( fact_transactions )" not in m.dax and "ALL(fact_transactions)" not in m.dax
        assert m.dax.count("(") == m.dax.count(")"), m.name
        assert not re.search(r"saved|prevented|avoided|loss", m.name, re.I), m.name
        assert not re.search(r"[$\u20b9\u20ac\u00a3]", m.fmt), m.name


@real
def test_every_measure_has_an_oracle_and_every_check_a_defined_measure(measures, exported):
    by_name = {m.name: m for m in measures}
    assert all(m.oracle is not None for m in measures), [m.name for m in measures if m.oracle is None]
    for ch in ds.checks(exported):
        assert ch.measure in by_name, ch.measure


@real
def test_look_up_filters_in_dax_equal_the_oracle_filters(measures):
    """The bug class the review found: an oracle applying a filter its DAX does not (or the other way round)."""
    for m in [m for m in measures if m.calc]:
        expected = {k: v for k, v in m.calc.items() if k != "_remove"}
        dax_filters = {}
        for col, val in re.findall(r"\b[a-z_]+\[([a-z_0-9]+)\]\s*=\s*(\"[^\"]*\"|\d+)", m.dax):
            dax_filters[col] = val.strip('"') if val.startswith('"') else int(val)
        dax_filters.pop("is_chosen", None)
        assert dax_filters == expected, (m.name, dax_filters, expected)
        removed = set()
        for args in re.findall(r"REMOVEFILTERS \(([^)]*)\)", m.dax):
            removed |= set(re.findall(r"\[([a-z_0-9]+)\]", args))
        assert removed == set(m.calc.get("_remove", [])), (m.name, removed)


@real
def test_the_exposure_reference_line_survives_the_charts_own_filters(exported, measures):
    """Hold Share (A) must give the hold share both in a plain card and inside the B line chart (action = B filter)."""
    t = ds.prepare(exported)
    hold = {m.name: m for m in measures}["Hold Share (A)"]
    ex = exported["risk_exposure"]
    b_label = ex.loc[ex["action_code"] == "B", "action"].iloc[0]
    budget = float(ex.loc[ex["is_high_band_budget"] == 1, "budget_per_1000"].iloc[0])
    card = hold.oracle(ds.Ctx(t, part=["test"]))
    for minutes in sorted(ex["review_minutes"].dropna().unique()):
        chart = hold.oracle(ds.Ctx(t, {("risk_exposure", "action"): [b_label], ("risk_exposure", "budget_per_1000"): [budget],
                                       ("risk_exposure", "review_minutes"): [minutes]}, part=["test"]))
        assert chart == card is not None


# ---------------------------------------------------------------- DAX lint rules (each guards a bug class Power BI showed)
def _dax(text: str) -> str:
    """DAX code only: string literals blanked ("..." -> "") and whitespace collapsed to single spaces."""
    return re.sub(r"\s+", " ", re.sub(r'"(?:[^"]|"")*"', '""', text)).strip()


def _calls(dax: str, fn: str) -> list[str]:
    """The argument text of every call of `fn` in _dax() text, nested calls included."""
    out = []
    for mt in re.finditer(rf"\b{fn} ?\(", dax):
        depth, i = 1, mt.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(dax[i], 0)
            i += 1
        out.append(dax[mt.end():i - 1])
    return out


def _strip_calls(dax: str, fn: str) -> str:
    """The text with every call of `fn` (and its arguments) removed."""
    while (mt := re.search(rf"\b{fn} ?\(", dax)):
        depth, i = 1, mt.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(dax[i], 0)
            i += 1
        dax = dax[:mt.start()] + dax[i:]
    return dax


def _args(call: str) -> list[str]:
    """Top-level comma-separated arguments of a call's argument text."""
    out, depth, cur = [], 0, ""
    for ch in call:
        depth += {"(": 1, "{": 1, ")": -1, "}": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + [cur.strip()]


def test_the_dax_scanner_ignores_strings_and_spacing():
    d = _dax('CALCULATE ( [x],\n  dim_part[time_split_part]="test (" , REMOVEFILTERS(dim_part) )')
    assert _args(_calls(d, "CALCULATE")[0]) == ["[x]", 'dim_part[time_split_part]=""', "REMOVEFILTERS(dim_part)"]
    assert _strip_calls("A + COALESCE ( B ( c ), 0 ) + D", "COALESCE") == "A +  + D"


FACT_KEYS = {"risk_band", "time_split_part", "elapsed_hour", "amount_band_id"}   # keys of the dimensions in the fact


@real
def test_fixed_scope_filters_remove_their_whole_dimension_first(measures):
    """Found by running the measures in Power BI's engine: CALCULATE ( x, dim_risk_band[risk_band] = "High" ) replaces only
    the filter on risk_band. Clicking a band row also filters the label's sort column (sort_order), which survived, so
    'Alerts per 1000 Scored' became 1000 and fixed-scope measures went BLANK. Rule: every CALCULATE / CALCULATETABLE
    filter argument that touches a dimension column (=, <>, IN, TREATAS, FILTER/RELATED, any form) comes with
    REMOVEFILTERS ( that dimension ) or ALL ( that dimension ); and nothing filters the fact's copy of a dimension key."""
    checked = 0
    for m in measures:
        d = _dax(m.dax)
        for fn in ("CALCULATE", "CALCULATETABLE"):
            for call in _calls(d, fn):
                args = _args(call)[1:]
                modifiers = [a for a in args if re.match(r"(REMOVEFILTERS|ALL|ALLEXCEPT|USERELATIONSHIP|CROSSFILTER) ?\(", a)]
                for a in args:
                    if a in modifiers or a.startswith("KEEPFILTERS"):    # KEEPFILTERS intersects on purpose: not a fixed scope
                        continue
                    for table, col in re.findall(r"'?(\w+)'?\[(\w+)\]", a):
                        assert not (table == "fact_transactions" and col in FACT_KEYS), (m.name, "filter the dimension", a)
                        if table.startswith("dim_"):
                            checked += 1
                            assert any(re.fullmatch(rf"(REMOVEFILTERS|ALL) ?\( ?'?{table}'? ?\)", x) for x in modifiers), \
                                (m.name, table, a)
    assert checked >= 20


@real
def test_test_window_measures_ignore_both_part_and_band(measures):
    """The test-window cards are a fixed scope against part AND band (a band click on page 5 once produced 'the -53 not
    alerted'). The twins cannot see this (they share the `test` context), so it is checked on the DAX of each one."""
    f2 = [m for m in measures if m.folder == ds.F2 and not m.text]
    assert len(f2) >= 6
    for m in f2:
        d = _dax(m.dax)
        assert "REMOVEFILTERS ( dim_part )" in d and "REMOVEFILTERS ( dim_risk_band )" in d, m.name


@real
def test_cards_ignore_a_clicked_band_or_part_row(exported, measures):
    """ORACLE INTENT (not a DAX guard - the twins model a whole-dimension replace, see the spec docstring): band-fixed
    measures follow the part filter but not a band selection; test-window measures follow neither."""
    t = ds.prepare(exported)
    band_fixed = [m for m in measures if m.folder == ds.F3 and m.name not in ("Band per 1000 Scored", "Band Mix Value")]
    for part in ("validation", "test"):
        card = ds.Ctx(t, part=[part])
        for band in ("High", "Medium", "Low", "Not scored"):
            clicked = ds.Ctx(t, part=[part], band=[band])
            for m in band_fixed:
                assert m.oracle(clicked) == m.oracle(card), (m.name, part, band)
            for m in [m for m in measures if m.folder == ds.F2]:
                assert m.oracle(clicked) == m.oracle(ds.Ctx(t)), (m.name, part, band)


MEASURE_REF = r"(?<![\w'\]])\[([^\]]+)\]"     # [Measure], not table[column]


def _constant_look_up(m) -> bool:
    """A look-up that removes every filter on its own table: one value in every filter state, never BLANK."""
    return m.calc is not None and f"REMOVEFILTERS ( {m.table} )" in _dax(m.dax)


@real
def test_sentences_never_show_a_blank_number(exported, measures):
    """FORMAT of a BLANK is an empty string in DAX, which printed 'Includes  exact duplicate copies ( labelled frauds)'.
    DAX rule for every FORMAT ( expr ) in a text measure: after removing COALESCE ( ..., 0 ) parts, every measure left is
    tested with ISBLANK in the same sentence or is a constant look-up, and every CALCULATE left is a constant look-up
    (it removes the filters of the table it reads). A number joined to text without FORMAT is not allowed either.
    Twin rule: no sentence shows '(blank)', a double space or '()' in any filter state, including empty ones."""
    by = {m.name: m for m in measures}
    numbers = {m.name for m in measures if not m.text}
    inspected = 0
    for m in [m for m in measures if m.text]:
        d = _dax(m.dax)
        guarded = set(re.findall(r"ISBLANK \( \[([^\]]+)\] \)", d))
        for call in _calls(d, "FORMAT"):
            expr = _args(call)[0]
            inspected += 1
            assert all(_args(co)[-1] == "0" for co in _calls(expr, "COALESCE")), (m.name, expr)
            rest = _strip_calls(expr, "COALESCE")
            for ref in re.findall(MEASURE_REF, rest):
                assert ref in guarded or _constant_look_up(by[ref]), (m.name, ref, expr)
            bare = _strip_calls(rest, "CALCULATE")
            assert not re.search(r"\b(SUM|MIN|MAX|SELECTEDVALUE|COUNTROWS|AVERAGE|MEDIAN|DISTINCTCOUNT\w*) ?\(", bare), (m.name, expr)
            for calc in _calls(rest, "CALCULATE"):
                read = set(re.findall(r"\b(?:SUM|MIN|MAX|SELECTEDVALUE|COUNTROWS) ?\( ?'?(\w+)'?\[", calc))
                assert read and all(f"REMOVEFILTERS ( {tb} )" in calc for tb in read), (m.name, calc)
        outside = _strip_calls(_strip_calls(d, "FORMAT"), "ISBLANK")
        assert not [r for r in re.findall(MEASURE_REF, outside) if r in numbers], (m.name, "number without FORMAT")
    assert inspected >= 25
    t = ds.prepare(exported)
    states = [{}, {"part": ["test"]}, {"part": ["validation"]}, {"part": ["train"]}, {"part": ["excluded_duplicate"]},
              {"band": ["Not scored"]}, {"part": ["test"], "band": ["Medium"]}, {"hour_of_day": [11]}, {"amount_band": [1]},
              {"dup": [1]}, {"actual": [1]}, {"part": ["test"], "hour": [41]}, {"op": ["budget_2"]}, {"hour": [29]}]
    contexts = [ds.Ctx(t, **s) for s in states] + [ds.Ctx(t, ch.cols, **ch.filters) for ch in ds.checks(exported)]
    for m in [m for m in measures if m.text]:
        for c in contexts:
            v = m.oracle(c)
            assert v is None or not re.search(r"\(blank\)|  |\(\)| ,", v), (m.name, c.filters, v)


@real
def test_ratios_show_zero_not_blank_when_rows_exist(exported, measures):
    """An empty count is BLANK in DAX, so DIVIDE ( [frauds], [rows] ) showed BLANK instead of 0 for a context with rows
    but no frauds (e.g. precision of alerts that were all genuine). Rule for every DIVIDE: after removing COALESCE parts,
    the numerator holds no fact count or sum; '/' is never used. The one row measure keeps a bare [Transactions] so an
    empty band row stays BLANK - and its twin agrees."""
    counts = {m.name for m in measures if m.table == "fact_transactions" and not m.text and m.fmt in ("#,0", "#,0.00")}
    row_measures = {"Band per 1000 Scored"}
    inspected = 0
    for m in measures:
        d = _dax(m.dax)
        assert not re.search(r"[\])] ?/ ?[\[(A-Z]", d), (m.name, "use DIVIDE, not /")
        for call in _calls(d, "DIVIDE"):
            numerator, denominator = _args(call)[:2]
            inspected += 1
            # a denominator that ignores the axis category is never BLANK on that axis, so a COALESCE'd numerator would
            # draw an empty category at 0 (the review's '>1,000 at 0.0%' bar) - such a ratio must hide empty categories
            if numerator.startswith("COALESCE") and re.search(r"REMOVEFILTERS \( (dim_amount_band|dim_hour) \)", denominator):
                assert "IF ( ISBLANK ( [Transactions] ), BLANK ()," in d, (m.name, "empty category shown as 0")
            if m.name in row_measures:
                assert numerator == "[Transactions]", m.name
            else:
                left = re.findall(MEASURE_REF, _strip_calls(numerator, "COALESCE"))
                assert not [r for r in left if r in counts], (m.name, numerator)
    assert inspected >= 15
    t = ds.prepare(exported)
    by = {m.name: m for m in measures}
    assert by["Band per 1000 Scored"].oracle(ds.Ctx(t, part=["test"], band=["Not scored"])) is None
    empty_band = ds.Ctx(t, day=[1], dup=[1], amount_band=[8])                  # day 1, copies only: no row above 1,000
    assert by["Transactions"].oracle(empty_band) is None
    for name in ("Share of Labelled Frauds", "Share of Labelled Fraud Value"):
        assert by[name].oracle(empty_band) is None, name


@real
def test_chart_counts_show_zero_for_hours_with_rows(exported, measures):
    """A chart skips a BLANK point, so the hourly fraud line jumped across hours with transactions but no fraud. The
    '(0 if none)' measures return 0 there and stay BLANK only where there are no rows; the guide's hour charts use them."""
    zero = [m for m in measures if m.name.endswith(" (0 if none)")]
    assert len(zero) == 2
    for m in zero:
        base = m.name.removesuffix(" (0 if none)")
        assert _dax(m.dax) == f"IF ( ISBLANK ( [Transactions] ), BLANK (), COALESCE ( [{base}], 0 ) )", m.name
    t = ds.prepare(exported)
    f = exported["fact_transactions"]
    quiet = f.groupby("elapsed_hour")["actual_fraud"].agg(["size", "sum"]).query("size > 0 and sum == 0").index
    assert len(quiet) >= 1
    for m in zero:
        assert m.oracle(ds.Ctx(t, hour=[int(quiet[0])])) == 0
        assert m.oracle(ds.Ctx(t, part=["test"], hour=[0])) is None             # no rows at all: still BLANK
    guide = dd.GUIDE_PATH.read_text(encoding="utf-8")
    page1 = guide.split("### Page 1", 1)[1].split("### Page 2", 1)[0]
    page2 = guide.split("### Page 2", 1)[1].split("### Page 3", 1)[0]
    assert "Y = `Actual Fraud Transactions (0 if none)`" in page1 and "`Actual Fraud Transactions (0 if none)`" in page2


@real
def test_guide_keeps_fixed_cards_out_of_cross_filtering():
    """A click on an hour or an alert re-filtered cards titled 'whole file' / 'test window only' and the queue chart's
    denominator sentence (the review found it). Pages 1 and 5 must tell the builder to set those interactions to None."""
    guide = dd.GUIDE_PATH.read_text(encoding="utf-8")
    page1 = guide.split("### Page 1", 1)[1].split("### Page 2", 1)[0]
    page5 = guide.split("### Page 5", 1)[1].split("### Checks pages", 1)[0]
    assert "Edit interactions" in page1 and "**None**" in page1 and "Group B" in page1.split("Edit interactions", 1)[1]
    assert "Edit interactions" in page5 and "queue chart" in page5.split("Edit interactions", 1)[1]


@real
def test_the_recorded_check_observations_cover_the_current_check_table():
    """dashboard/check_observed.csv records guide step 10: every CHECK row read from the BUILT report (an engine query built
    from the saved visual - its fields, visual filters, page filters and data point - and, where noted, on screen). If the
    CHECK table changes (a regenerated export), that record is stale: this test fails instead of letting it pass."""
    path = dd.DASHBOARD_DIR / "check_observed.csv"
    if not path.exists():
        pytest.skip("guide step 10 not recorded yet")
    observed = pd.read_csv(path, keep_default_na=False)
    checks = pd.read_csv(dd.CHECK_PATH, keep_default_na=False)
    key = ["page", "where", "measure"]
    assert observed[key].values.tolist() == checks[key].values.tolist(), "CHECK table changed - redo step 10"
    assert observed["expected"].tolist() == checks["expected_display"].tolist(), "expected values changed - redo step 10"
    assert (observed["match"] == "yes").all(), observed.loc[observed["match"] != "yes", key].values.tolist()
    assert observed["observed_in_power_bi"].tolist() == checks["expected_display"].tolist()
    assert observed["how_observed"].str.startswith("engine query built from the saved visual").all()


@real
def test_power_query_types_every_column_once(exported):
    text = dd.M_PATH.read_text(encoding="utf-8")
    for name, frame in exported.items():
        block = text.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0]
        typed = re.findall(r'\{"([^"]+)", (Int64\.Type|type number|type text)\}', block)
        assert [c for c, _ in typed] == list(frame.columns), name
        for col, m_type in typed:                         # the declared type must fit every value in the CSV
            values = frame[col].dropna()
            if m_type == "Int64.Type":
                assert pd.api.types.is_numeric_dtype(values) and (values == values.round()).all(), (name, col)
            elif m_type == "type number":
                assert pd.api.types.is_numeric_dtype(values), (name, col)
        assert f'ExportFolder & "{name}.csv"' in block and '"en-US"' in block
        assert f"Expected rows after loading: **{len(frame):,}**" in block


@real
def test_theme_is_complete_and_uses_the_validated_colours():
    theme = json.loads(dd.THEME_PATH.read_text(encoding="utf-8"))
    assert theme["dataColors"] == dd.SERIES
    colours = re.findall(r'"(#[0-9a-fA-F]+)"', json.dumps(theme))
    assert colours and all(len(c) == 7 for c in colours)
    assert {"callout", "title", "header", "label"} <= set(theme["textClasses"])
    for key in ("page", "*", "slicer", "tableEx", "pivotTable", "filterCard"):
        assert key in theme["visualStyles"], key
    assert theme["visualStyles"]["page"]["*"]["background"][0]["color"]["solid"]["color"] == dd.PAGE
    assert theme["visualStyles"]["card"]["*"]["labels"][0]["labelDisplayUnits"] == 1        # 284,807 not 285K
    assert dd.contrast(dd.INK, dd.CARD) >= 7 and dd.contrast(dd.INK_2, dd.CARD) >= 4.5
    assert dd.contrast(dd.FRAUD, dd.CARD) >= 3 and dd.contrast(dd.CONTEXT, dd.CARD) >= 3
    assert dd.contrast("#000000", "#ffffff") == pytest.approx(21.0)


@real
def test_guide_is_honest_and_complete():
    guide = dd.GUIDE_PATH.read_text(encoding="utf-8")
    assert "built by hand in Power BI Desktop" in guide and "not Power BI screenshots" in guide
    readme = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    phase7 = readme.split("### Power BI dashboard (Phase 7)", 1)[1].split("\n### ", 1)[0]
    row7 = next(line for line in readme.splitlines() if line.startswith("| 7 |"))
    stale = ("never run", "not installed", "was not available", "no DAX has been executed", "no `.pbix`", "had no Power BI",
             "Not executed here", "no DAX can be executed")
    for name, text in (("guide", guide), ("DAX doc", dd.DAX_PATH.read_text(encoding="utf-8")), ("README Phase 7", phase7),
                       ("README row 7", row7), ("spec docstring", ds.__doc__)):
        for phrase in stale:
            assert phrase.lower() not in text.lower(), (name, phrase)
    measures = ds.build_measures(json.loads((config.REPORTS_DIR / "model_results.json").read_text(encoding="utf-8"))
                                 ["deployed"]["model_name"])
    cov = dd.coverage(measures, pd.read_csv(dd.CHECK_PATH))
    assert f"{cov['number_with_oracle']} of the {cov['number_measures']} number-returning measures" in guide
    assert f"appear in the {cov['check_rows']}-row CHECK table" in guide
    assert "every measure has a pandas" not in guide.lower()                        # no overclaim
    assert f"{dd.contrast(dd.INK, dd.CARD):.1f}:1" in guide
    assert not re.search(r"\bnan\b|(?<!\*\*)\bNone\b(?!\*\*)|\{[a-z_]+\}", guide)   # no unfilled placeholders
                                                                                 # (**None** is a Power BI option)
    for r in ds.RELATIONSHIPS:
        assert f"| {r.many_table} | {r.many_column} | {r.one_table} | {r.one_column} |" in guide
    checks = pd.read_csv(dd.CHECK_PATH)
    for r in checks.itertuples():
        assert r.expected_display in guide, (r.visual, r.measure)
    for line in guide.splitlines():                                                 # money words only in negations
        if re.search(r"\bsaved\b|loss avoided|prevented", line, re.I):
            assert re.search(r"never|\bno\b|not|cannot", line, re.I), line


@real
def test_mockups_say_they_are_not_power_bi_screenshots():
    from PIL import Image
    from src import dashboard_preview as dp
    files = sorted(dp.MOCKUP_DIR.glob("mockup_p*.png"))
    assert len(files) == 5
    for path in files:
        with Image.open(path) as img:
            assert img.size == (1600, 900)
            assert "NOT a Power BI screenshot" in img.info.get("Description", ""), path.name
