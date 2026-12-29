"""
Tests for the web app (app/streamlit_app.py, its pages in app/views/, and the data layer src/web_data.py).

* The data layer gives the same numbers as the reports it reads - the app is not a second source of truth.
* The alert-budget explorer works on VALIDATION rows only and reproduces the saved thresholds.
* Scoring an upload never uses the label (it is shown separately) and bad input is refused.
* Every page runs without an exception (Streamlit's own AppTest, no browser), the sample can be scored, and a missing
  output gives instructions instead of a crash.
The data tests are skipped until the pipeline has run; the page tests also need the optional Streamlit package.
"""
import importlib.util

import pandas as pd
import pytest

from src import config, data_loader, predict
from src import fraud_detection as fd
from src import web_data as wd

APP = config.PROJECT_ROOT / "app"
VIEWS = ["overview", "fraud_patterns", "model", "risk", "score", "about"]

ready = pytest.mark.skipif(bool(wd.missing_outputs()) or not fd.MODEL_PATH.exists()
                           or not data_loader.PROCESSED_PATH.exists(),
                           reason="run the pipeline first (see the README's How to run)")
needs_streamlit = pytest.mark.skipif(importlib.util.find_spec("streamlit") is None,
                                     reason="optional: python -m pip install -r requirements-optional.txt")


@pytest.fixture(scope="module")
def fact():
    return wd.load_fact()


@pytest.fixture(scope="module")
def mr():
    return wd.read_json(wd.MODEL_RESULTS_PATH)


@pytest.fixture(scope="module")
def rr():
    return wd.read_json(wd.RISK_RESULTS_PATH)


# ------------------------------------------------------------------------------------------- the same numbers
@ready
def test_whole_file_kpis_match_the_eda_summary(fact):
    k, e = wd.whole_file_kpis(fact), wd.read_json(wd.EDA_SUMMARY_PATH)["kpis"]
    assert (k["transactions"], k["frauds"]) == (e["transactions"], e["fraud_transactions"])
    assert k["fraud_value"] == pytest.approx(e["fraud_amount"], abs=0.005)
    assert k["total_value"] == pytest.approx(e["total_amount"], abs=0.01)


@ready
def test_test_window_kpis_match_phase_5_phase_6_and_the_dashboard(mr, rr):
    t = wd.test_window_kpis(mr, wd.load_table("model_metrics"))
    op = mr["time_split"]["test"]["operating_points"]["budget_2"]
    assert (t["alerts"], t["caught"], t["genuine_alerted"], t["frauds"]) == (op["alerts"], op["tp"], op["fp"], op["actual_frauds"])
    assert t["caught"] + t["missed"] == t["frauds"]
    assert t["recall_ci"][0] <= t["recall"] <= t["recall_ci"][1]
    assert t["precision_ci"][0] <= t["precision"] <= t["precision_ci"][1]
    high = next(b for b in rr["test"]["bands"] if b["band"] == "High")
    assert (high["rows"], high["actual_frauds"]) == (t["alerts"], t["caught"])        # High band = the alerts


@ready
def test_amount_bands_add_up_to_the_whole_file_and_concentration_comes_from_the_eda(fact):
    t = wd.amount_band_table(fact, wd.load_table("dim_amount_band"))
    assert t["transactions"].sum() == len(fact) and t["labelled_frauds"].sum() == fact["actual_fraud"].sum()
    assert t["share_of_fraud_value_pct"].sum() == pytest.approx(100)
    eda = wd.read_json(wd.EDA_SUMMARY_PATH)
    a = wd.amount_facts(fact, eda)
    assert a["top10pct_frauds"] == eda["fraud_value_concentration"]["top_10pct"]["frauds"]
    assert 0 < a["small_share_of_value"] < a["small_share_of_frauds"] < 1                   # many, but small


@ready
def test_test_metrics_and_baselines_show_the_saved_values(mr):
    m = wd.test_metrics_table(mr, wd.load_table("model_metrics"))
    pr = m.loc[m["Measure"] == "PR-AUC"].iloc[0]
    assert pr["Value"] == f"{mr['time_split']['test']['ranking']['pr_auc']:.3f}" and " - " in pr["95% interval"]
    b = wd.baseline_table(mr)
    assert list(b["Approach"].str.split().str[0]) == ["Never", "Amount", "The"]
    assert b.loc[0, "Labelled frauds alerted"].startswith("0 of")
    assert "0 < amount <= 1" in b.loc[1, "Approach"]                      # the rule exactly as Phase 5 applied it


# ------------------------------------------------------------------------------------- the budget explorer
@ready
def test_budget_explorer_reproduces_phase_5_on_validation(fact, mr):
    """Same alerts and frauds as Phase 5's validation operating points. The exported scores are rounded to 12
    decimals, so the threshold itself can differ in the 12th decimal - without moving a single alert."""
    saved = mr["time_split"]["validation_operating_points"]
    for budget, key in ((2.0, "budget_2"), (5.0, "budget_5"), (10.0, "budget_10")):
        r, s = wd.budget_explorer(fact, budget), saved[key]
        assert r["part"] == "validation" and (r["rows"], r["frauds"]) == (s["rows"], s["actual_frauds"])
        assert (r["alerts"], r["caught"], r["genuine_alerted"]) == (s["alerts"], s["tp"], s["fp"])
        assert r["threshold"] == pytest.approx(s["threshold"], abs=1e-9)
        assert r["alerts_per_1000"] <= budget + 1e-9
    assert wd.budget_explorer(fact, 2.0)["threshold"] == pytest.approx(mr["deployed"]["threshold"], abs=1e-9)


@ready
def test_budget_explorer_never_reads_test_rows(fact):
    changed = fact.copy()
    test = changed["time_split_part"] == "test"
    changed.loc[test, "actual_fraud"] = 1 - changed.loc[test, "actual_fraud"]
    changed.loc[test, "risk_score"] = 0.999
    assert wd.budget_explorer(changed, 2.0) == wd.budget_explorer(fact, 2.0)


# ---------------------------------------------------------------------------------------- risk & operations
@ready
def test_band_exposure_and_queue_tables_follow_the_risk_results(rr):
    bands = wd.band_table(rr, wd.load_table("dim_risk_band"))
    assert list(bands["Band"]) == [b["band"] for b in rr["test"]["bands"]]
    assert list(bands["Transactions"]) == [b["rows"] for b in rr["test"]["bands"]]
    assert bands["Validation cut-off"].str.len().gt(0).all() and not bands["Validation cut-off"].isna().any()
    low = next(b for b in rr["test"]["bands"] if b["band"] == "Low")["lift"]
    assert bands.set_index("Band").loc["Low", "Lift vs average"] == f"{low:.1f}x" != "0.0x"   # not shown as '0x'
    exposure = wd.exposure_table(rr)
    hold = next(s for s in rr["test"]["scenarios"] if s["budget_per_1000"] == 2.0)["hold"]["share"]
    assert exposure.loc[0, "Share of labelled fraud value"] == f"{100 * hold:.0f}%"
    assert exposure["Review time (minutes)"].map(type).eq(str).all()                    # one type per column
    queue = wd.queue_table(wd.load_table("risk_queue_replay"))
    assert set(queue["Part"]) == {"validation", "test"}
    chosen = queue.loc[queue["Chosen (on validation)"] == "yes", "Policy"].unique()
    assert list(chosen) == [rr["queue"]["policy_names"][rr["queue"]["chosen_policy"]]]


# --------------------------------------------------------------------------------------------------- scoring
@ready
def test_scoring_an_upload_never_uses_the_label_and_refuses_bad_input():
    bundle, processed = fd.load_model(), data_loader.load_processed_data()
    rows = predict.demo_rows(processed)
    a, notes = wd.score_upload(rows, bundle)
    b, _ = wd.score_upload(rows.assign(Class=1 - rows["Class"]), bundle)
    label = "actual_label_evaluation_only"
    pd.testing.assert_frame_equal(a.drop(columns=label), b.drop(columns=label))   # every output column, alerts too
    assert (a[label] == rows["Class"].map({1: "fraud", 0: "legitimate"})).all()     # shown, correctly, never used
    assert any("NOT used for scoring" in n for n in notes)
    sample = wd.sample_input(processed)
    assert "Class" not in sample.columns and len(sample) == 8
    scored, notes = wd.score_upload(sample, bundle)
    assert "actual_label_evaluation_only" not in scored.columns and not notes
    assert scored["risk_score"].equals(a["risk_score"].reset_index(drop=True))
    with pytest.raises(KeyError):
        wd.score_upload(sample.drop(columns="V7"), bundle)


def test_missing_outputs_are_listed_with_the_command_that_creates_them(monkeypatch):
    monkeypatch.setattr(wd, "REQUIRED", {config.PROJECT_ROOT / "no_such_output.csv": "python -m src.something"})
    assert wd.missing_outputs() == [("no_such_output.csv", "python -m src.something")]


# ------------------------------------------------------------------------------------------- the pages
def _page(name):
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(APP / "views" / f"{name}.py"), default_timeout=300)


@ready
@needs_streamlit
@pytest.mark.parametrize("view", VIEWS)
def test_every_page_runs_without_an_error(view):
    at = _page(view).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@ready
@needs_streamlit
def test_overview_shows_the_saved_numbers(mr):
    at = _page("overview").run()
    metrics = {m.label: m.value for m in at.metric}
    op = mr["time_split"]["test"]["operating_points"]["budget_2"]
    assert metrics["Labelled frauds alerted"] == f"{op['tp']} of {op['actual_frauds']}"
    assert metrics["Alerts sent to review"] == f"{op['alerts']:,}"


@ready
@needs_streamlit
def test_the_sample_can_be_scored_on_the_page():
    at = _page("score").run()
    at.button[0].click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows scored"] == "8"
    expected = predict.score(predict.demo_rows(data_loader.load_processed_data()), fd.load_model())
    assert metrics["Alerts (sent to review)"] == str(int(expected["predicted_fraud"].sum()))   # alerts, not labels
    assert any("NOT used for scoring" in w.value for w in at.warning)


@ready
@needs_streamlit
def test_the_alert_list_hides_the_historical_label_until_asked():
    at = _page("risk").run()
    alert_list = at.dataframe[-1].value
    assert "Historical label" not in alert_list.columns and len(alert_list) > 0
    at.toggle[0].set_value(True).run()
    assert "Historical label" in at.dataframe[-1].value.columns


@ready
@needs_streamlit
def test_the_budget_slider_recomputes_on_validation():
    at = _page("model").run()
    at.slider[0].set_value(5.0).run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    r = wd.budget_explorer(wd.load_fact(), 5.0)                                  # validation rows
    t = wd.budget_explorer(wd.load_fact(), 5.0, part="test")                     # what a leak would show
    assert int(shown["Alerts"].replace(",", "")) == r["alerts"]
    assert shown["Labelled frauds alerted"] == f"{r['caught']} of {r['frauds']}" != f"{t['caught']} of {t['frauds']}"
    assert shown["Score threshold"] == f"{r['threshold']:.4f}"


@needs_streamlit
def test_a_page_explains_missing_outputs_instead_of_crashing(monkeypatch):
    monkeypatch.setattr(wd, "REQUIRED", {config.PROJECT_ROOT / "no_such_output.csv": "python -m src.something"})
    at = _page("overview").run()
    assert not at.exception
    assert at.error and "no_such_output.csv" in at.error[0].value
    assert any("python -m src.something" in c.value for c in at.code)
    assert not at.metric and not at.title                                          # the page stopped there


@ready
@needs_streamlit
def test_the_main_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]


@needs_streamlit
def test_cached_results_refresh_when_the_pipeline_rewrites_a_file(tmp_path, monkeypatch):
    """The app's caches live as long as the server; keyed on modification time, they never show stale numbers."""
    import os

    from app import ui
    path = tmp_path / "model_results.json"
    path.write_text('{"run": 1}', encoding="utf-8")
    monkeypatch.setattr(wd, "MODEL_RESULTS_PATH", path)
    assert ui.model_results() == {"run": 1}
    path.write_text('{"run": 2}', encoding="utf-8")
    stamp = path.stat().st_mtime_ns + 10**9                 # a later modification time, as a re-run would leave
    os.utime(path, ns=(stamp, stamp))
    assert ui.model_results() == {"run": 2}
