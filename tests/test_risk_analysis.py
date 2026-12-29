"""
Tests for src/risk_analysis.py and src/risk_report.py.

Small hand-made examples check each calculation; a run on ARTIFICIAL data (built by the Phase 5 pipeline on the
database tests' synthetic transactions) checks the whole analysis, including that changing the TEST rows changes
nothing that was chosen. Tests at the bottom check the real outputs (skipped until they exist).
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src import fraud_detection as fd
from src import risk_analysis as ra
from src import risk_report
from tests.test_fraud_detection import fast_candidates, model_data

V = [f"V{i}" for i in range(1, 29)]


# ---------------------------------------------------------------- small calculations
def test_bands_follow_the_cut_offs_exactly():
    high, medium = 0.4, 0.05
    scores = np.array([1.0, high, np.nextafter(high, 0), medium, np.nextafter(medium, 0), 0.0])
    assert ra.assign_bands(scores, high, medium).tolist() == ["High", "High", "Medium", "Medium", "Low", "Low"]
    with pytest.raises(ValueError):
        ra.assign_bands(scores, 0.1, 0.2)
    with pytest.raises(ValueError):
        ra.RiskConfig(10, 2)


def test_cut_offs_fill_their_budget_on_validation_scores():
    rng = np.random.default_rng(1)
    s = rng.random(20_000) ** 8
    cuts = ra.thresholds_from_validation(s, (2, 10))
    assert (s >= cuts[2]).sum() <= 40 and (s >= cuts[10]).sum() <= 200
    assert cuts[2] > cuts[10]


def test_garwood_interval_known_values():
    assert ra.garwood_interval(0) == pytest.approx((0.0, 3.6889), abs=1e-3)
    assert ra.garwood_interval(4) == pytest.approx((1.0899, 10.2416), abs=1e-3)


def test_value_share_detail_hand_example():
    amounts = np.array([100.0, 50.0, 10.0, 5.0, 999.0])
    fraud = np.array([True, True, True, False, False])
    group = np.array([True, False, True, True, True])
    bursts = np.array([0, 0, 1, -1, -1])
    d = ra.value_share_detail(amounts, group, fraud, bursts)
    assert d["fraud_value"] == 110 and d["frauds"] == 2 and d["share"] == pytest.approx(110 / 160)
    assert d["largest_fraud"] == 100 and d["share_without_largest"] == pytest.approx(10 / 60)
    # leaving burst 0 out -> 10/10 = 1.0; leaving burst 1 out -> 100/150
    assert d["leave_one_burst_out"] == pytest.approx([100 / 150, 1.0])


def test_queue_replay_hand_example():
    arrival = np.array([0.0, 0.0, 0.0, 1000.0])
    scores = np.array([0.1, 0.9, 0.5, 0.99])
    amounts = np.array([5.0, 1.0, 50.0, 2.0])
    ids = np.array([1, 2, 3, 4])
    # 60 reviews per hour -> one review per 60 s
    start, backlog = ra.replay_queue(arrival, scores, amounts, ids, 60, "fifo")
    assert start.tolist() == [0, 60, 120, 1000] and backlog == 3
    start, _ = ra.replay_queue(arrival, scores, amounts, ids, 60, "score_first")
    assert start.tolist() == [120, 0, 60, 1000]
    start, _ = ra.replay_queue(arrival, scores, amounts, ids, 60, "amount_first")
    assert start.tolist() == [60, 120, 0, 1000]
    with pytest.raises(ValueError):
        ra.replay_queue(arrival, scores, amounts, ids, 60, "random")


def test_review_after_latency_counts_only_later_attempts_of_the_attack():
    rows = pd.DataFrame({"Time": [0.0, 100.0, 2000.0, 50.0], "Class": [1, 1, 1, 0], "Amount": [10.0, 20.0, 30.0, 99.0],
                         "transaction_id": [1, 2, 3, 4]})
    bursts = np.array([0, 0, 0, -1])
    assert ra.contained_after(rows, {0: 0.0}, bursts).tolist() == [False, True, True, False]
    assert ra.contained_after(rows, {0: 300.0}, bursts).tolist() == [False, False, True, False]
    scen = ra.scenarios(rows, np.array([0.9, 0.0, 0.0, 0.0]), {2.0: 0.5}, bursts)[0]
    r = scen["review_after_latency"]
    assert (r["0"]["frauds"], r["5"]["frauds"], r["60"]["frauds"]) == (2, 1, 0)       # 5 min = 300 s
    assert scen["hold"]["fraud_value"] == 10 and scen["genuine_held"] == 0
    assert scen["burst_timing"]["median_minutes_to_first_alert"] == 0


def test_review_after_latency_starts_at_the_first_ALERTED_fraud():
    """Only the second fraud (t=100 s) is alerted: the first one (t=0) happened before any alert and can never be stopped."""
    rows = pd.DataFrame({"Time": [0.0, 100.0, 2000.0, 50.0], "Class": [1, 1, 1, 0], "Amount": [10.0, 20.0, 30.0, 99.0],
                         "transaction_id": [1, 2, 3, 4]})
    bursts = np.array([0, 0, 0, -1])
    scen = ra.scenarios(rows, np.array([0.0, 0.9, 0.0, 0.0]), {2.0: 0.5}, bursts)[0]
    r = scen["review_after_latency"]
    assert (r["0"]["frauds"], r["5"]["frauds"], r["60"]["frauds"]) == (1, 1, 0)       # only t=2000 s; 100 + 3600 > 2000
    assert r["0"]["fraud_value"] == 30 and r["0"]["share"] == pytest.approx(30 / 60)
    assert (r["0"]["alerted_frauds"], r["0"]["not_alerted_frauds"]) == (0, 1)          # the later attempt was not alerted
    assert scen["hold"]["fraud_value"] == 20 and scen["frauds_alerted"] == 1
    assert scen["burst_timing"]["median_minutes_to_first_alert"] == pytest.approx(100 / 60)


def _queue_rows():
    # alerts at 0, 0, 0 (two frauds of burst 0, one genuine) and 1000 s (burst 1); an UN-alerted fraud of burst 0 at 700 s
    rows = pd.DataFrame({"Time": [0.0, 0.0, 0.0, 1000.0, 700.0], "Class": [1, 0, 1, 1, 1], "Amount": [5.0, 1.0, 50.0, 2.0, 7.0],
                         "transaction_id": [1, 2, 3, 4, 5]})
    alert = np.array([True, True, True, True, False])
    scores = np.array([0.1, 0.9, 0.5, 0.99, 0.0])
    bursts = np.array([0, -1, 0, 1, 0])
    return rows, alert, scores, bursts


def test_queue_metrics_measure_to_the_END_of_the_review():
    rows, alert, scores, bursts = _queue_rows()
    # 6 reviews per hour = 600 s each. FIFO starts 0, 600, 1200, 1800 -> ends 600, 1200, 1800, 2400
    m = ra.queue_metrics(rows, alert, scores, bursts, 6, "fifo")
    assert m["alerts"] == 4
    assert m["median_wait_minutes"] == pytest.approx((20 + 1400 / 60) / 2)      # waits 10, 20, 30, 23.3 min (to END)
    assert m["max_wait_minutes"] == pytest.approx(30)
    assert m["frauds_reviewed_within_30"] == 3 and m["fraud_value_reviewed_within_30"] == 57   # 30 min counts (inclusive)
    assert m["bursts_reviewed_within_30"] == 2
    assert m["max_backlog"] == 2                     # at t=0: two alerts waiting
    # the first review of burst 0 ends at 600 s; the un-alerted fraud at 700 s comes later -> contained
    assert m["frauds_after_first_review"] == 1 and m["fraud_value_after_first_review"] == 7


def test_queue_metrics_carry_over_earlier_alerts_into_the_reported_window():
    rows, alert, scores, bursts = _queue_rows()
    report = np.array([False, False, False, True, True])         # report only on the later window (from 700 s)
    m = ra.queue_metrics(rows, alert, scores, bursts, 6, "fifo", report_rows=report)
    assert m["alerts"] == 1 and m["median_wait_minutes"] == pytest.approx(1400 / 60)
    assert m["carried_over_backlog"] == 1            # alert 3 (start 1200 s) is still waiting at 700 s; alert 2 started at 600 s
    assert m["not_reviewed_by_end_of_data"] == 1     # alert 4 starts at 1800 s, after the window's last row (1000 s)
    assert m["max_backlog"] == 2                     # at 1000 s: alerts 3 and 4 waiting
    assert m["frauds_reviewed_within_30"] == 1 and m["fraud_value_after_first_review"] == 7


def test_queue_study_replays_test_straight_after_validation():
    """Ten validation alerts at t=0 are still waiting when one test alert (a fraud) arrives at t=60 s: at 10 reviews per hour
    it waits behind all ten (ends at 3960 s = 65 min), instead of the 6 minutes a fresh, empty queue would give."""
    val = pd.DataFrame({"Time": [0.0] * 10, "Class": [0] * 10, "Amount": [1.0] * 10, "transaction_id": range(1, 11)})
    test = pd.DataFrame({"Time": [60.0], "Class": [1], "Amount": [5.0], "transaction_id": [11]})
    out = ra.queue_study({"validation": val, "test": test}, {"validation": np.ones(10, bool), "test": np.ones(1, bool)},
                         {"validation": np.full(10, 0.5), "test": np.array([0.1])},
                         {"validation": np.full(10, -1), "test": np.array([0])})
    row = next(r for r in out["table"]["test"] if r["capacity_per_hour"] == 10 and r["policy"] == "fifo")
    assert row["alerts"] == 1 and row["carried_over_backlog"] == 9
    assert row["median_wait_minutes"] == pytest.approx(65) and row["frauds_reviewed_within_30"] == 0
    assert all(r["alerts"] == 10 for r in out["table"]["validation"])          # validation is replayed on its own


def test_the_policy_is_chosen_on_validation_even_when_test_favours_another():
    """Validation: one alert, every order ties -> first-come-first-served. Test: ten low-score genuine alerts arrive with
    five high-score frauds at the same moment, so 'highest score first' would win there by 5 frauds. It must not matter."""
    val = pd.DataFrame({"Time": [0.0], "Class": [0], "Amount": [1.0], "transaction_id": [1]})
    test = pd.DataFrame({"Time": [10_000.0] * 15, "Class": [0] * 10 + [1] * 5, "Amount": [1.0] * 15,
                         "transaction_id": range(2, 17)})
    out = ra.queue_study({"validation": val, "test": test}, {"validation": np.ones(1, bool), "test": np.ones(15, bool)},
                         {"validation": np.array([0.5]), "test": np.r_[np.full(10, 0.2), np.full(5, 0.9)]},
                         {"validation": np.array([-1]), "test": np.r_[np.full(10, -1), np.arange(5)]})
    at = {r["policy"]: r for r in out["table"]["test"] if r["capacity_per_hour"] == ra.PRIMARY_CAPACITY}
    assert at["score_first"]["frauds_reviewed_within_30"] - at["fifo"]["frauds_reviewed_within_30"] >= ra.POLICY_MIN_EXTRA_FRAUDS
    assert out["chosen_policy"] == ra.DEFAULT_POLICY


def test_choose_policy_follows_the_pre_declared_rule():
    def table(fifo, score, amount):
        return {"fifo": dict(zip(("frauds_reviewed_within_30", "bursts_reviewed_within_30"), fifo)),
                "score_first": dict(zip(("frauds_reviewed_within_30", "bursts_reviewed_within_30"), score)),
                "amount_first": dict(zip(("frauds_reviewed_within_30", "bursts_reviewed_within_30"), amount))}
    assert ra.choose_policy(table((10, 5), (12, 5), (12, 9)))[0] == "fifo"             # +2 is below the margin of 3
    assert ra.choose_policy(table((10, 5), (13, 5), (14, 4)))[0] == "score_first"      # amount_first reaches fewer bursts
    assert ra.choose_policy(table((10, 5), (13, 5), (15, 6)))[0] == "amount_first"     # the larger gain wins
    assert ra.choose_policy(table((10, 5), (13, 4), (9, 9)))[0] == "fifo"


def test_capacity_needed_is_the_smallest_capacity_meeting_the_target():
    rows = [{"policy": "fifo", "capacity_per_hour": c, "p95_wait_minutes": w} for c, w in ((10, 90.0), (15, 31.0), (20, 30.0), (30, 5.0))]
    assert ra.capacity_needed(rows, "fifo", 30) == 20
    assert ra.capacity_needed(rows, "fifo", 4) is None
    assert ra.capacity_needed(rows, "score_first", 30) is None


def test_psi_and_frozen_bins():
    rng = np.random.default_rng(2)
    a = rng.random(5000) ** 6
    edges = ra.score_bin_edges(a, {1: 0.9, 2: 0.8, 20: 0.3})
    assert {0.3, 0.8, 0.9} <= set(np.round(edges, 12)) and np.all(np.diff(edges) > 0)
    assert ra.psi(a, a, edges) == pytest.approx(0.0, abs=1e-12)
    assert ra.psi(a, np.sqrt(a), edges) > 0.1


def test_alert_rate_control_flags_a_flood():
    rows = pd.DataFrame({"Time": np.repeat([3600.0 * 40, 3600.0 * 41], 10_000)})
    bands = np.array(["Low"] * 20_000, dtype=object)
    bands[:20] = "High"                    # hour 40: 20 alerts, about the 2/1,000 budget
    bands[10_000:10_200] = "High"          # hour 41: 200 alerts - far outside
    out = ra.alert_rate_control(rows, bands, ra.RiskConfig())["High"]
    assert [h["outside"] for h in out["hours"]] == [False, True]


# ---------------------------------------------------------------- the whole analysis on artificial data
@pytest.fixture(scope="module")
def phase5():
    data = model_data()
    results, artifacts = fd.run_modelling(df=data, candidates=fast_candidates(), n_boot=40, permutation_repeats=2,
                                          save=False, log=lambda m: None)
    return data, results, artifacts


def make_inputs(data, results, artifacts):
    return {"df": data, "bundle": artifacts["bundle"], "predictions": artifacts["predictions"], "model_results": results}


@pytest.fixture(scope="module")
def risk(phase5, tmp_path_factory):
    data, results, artifacts = phase5
    out = tmp_path_factory.mktemp("risk")
    res, art = ra.run_risk_analysis(inputs=make_inputs(data, results, artifacts), n_boot=60, save=True, output_dir=out,
                                    log=lambda m: None)
    return res, art, out


def test_custom_inputs_cannot_write_to_the_project(phase5):
    data, results, artifacts = phase5
    with pytest.raises(ValueError, match="output_dir"):
        ra.run_risk_analysis(inputs=make_inputs(data, results, artifacts), save=True, log=lambda m: None)


def test_bands_reproduce_phase5_operating_points_and_partition_rows(risk, phase5):
    res, art, _ = risk
    _, results, _ = phase5
    assert res["config"]["high_cut_off"] == results["time_split"]["thresholds"]["budget_2"]
    assert res["config"]["medium_cut_off"] == results["time_split"]["thresholds"]["budget_10"]
    for part in ("validation", "test"):
        bands = res[part]["bands"]
        assert sum(b["rows"] for b in bands) == res["scope"][part]["rows"]
        assert sum(b["actual_frauds"] for b in bands) == res["scope"][part]["frauds"]
    high = art["parts"]["test"]["band"] == "High"
    assert (high == (art["parts"]["test"]["risk_score"] >= res["config"]["high_cut_off"])).all()


def test_explanations_add_up_to_the_score(risk):
    res, art, _ = risk
    ex = art["explanation"]
    if ex is None:
        pytest.skip("the chosen synthetic model has no exact explanation")
    assert ex["max_additivity_error"] < 1e-6
    for row in ex["per_row"]:
        assert row["block"] + row["amount"] + row["other"] == pytest.approx(row["net"], abs=1e-6)
        assert all(t["feature"] in V + ["Amount"] for t in row["top"])


def test_explanations_are_exact_on_rows_that_always_exist(risk, phase5):
    """The run above may have no test alerts on small data, so explain 50 validation rows directly."""
    _, art, _ = risk
    _, results, artifacts = phase5
    val = art["parts"]["validation"]
    ex = ra.explain(artifacts["bundle"]["model"], val, val.head(50).reset_index(drop=True), list(results["importance"]["block"]))
    if ex is None:
        pytest.skip("the chosen synthetic model has no exact explanation")
    assert len(ex["per_row"]) == 50 and ex["max_additivity_error"] < 1e-6
    for row in ex["per_row"]:
        assert row["block"] + row["amount"] + row["other"] == pytest.approx(row["net"], abs=1e-6)


def test_outputs_and_reports(risk):
    res, art, out = risk
    for name in ("risk_results.json", "risk_alert_queue_test.csv", "risk_analysis.md", "business_insights.md"):
        assert (out / name).exists(), name
    json.loads((out / "risk_results.json").read_text(encoding="utf-8"))
    queue = pd.read_csv(out / "risk_alert_queue_test.csv")
    assert (queue["band"] == "High").all() and "actual_fraud_label_historical" in queue.columns
    assert queue["arrival_order"].tolist() == list(range(1, len(queue) + 1))
    text = (out / "risk_analysis.md").read_text(encoding="utf-8")
    insights = (out / "business_insights.md").read_text(encoding="utf-8")
    assert "gross" in text and "Test rows only:" in text
    for phrase in ("expected loss", "probability of fraud", "money saved", "loss avoided"):
        for doc in (text, insights):
            for line in doc.splitlines():
                if phrase in line.lower():
                    assert any(neg in line.lower() for neg in ("never", "no money", "not ")), (phrase, line)
    assert "99.9%" not in insights and "7.7-hour" not in insights             # no typed numbers
    assert res["queue"]["chosen_policy"] in ra.POLICIES


def _choices(res: dict, art: dict) -> dict:
    """Everything that is CHOSEN or computed from validation rows only - none of it may depend on the test rows."""
    ex = res["explanations"] or {}
    mon = res["monitoring"]["score"]
    keep = {k: res["config"][k] for k in ("high_cut_off", "medium_cut_off", "scenario_cut_offs")}
    return {"config": keep, "validation": res["validation"], "queue_choice": (res["queue"]["chosen_policy"], res["queue"]["reason"]),
            "queue_validation": res["queue"]["table"]["validation"],
            "capacity_needed": res["queue"].get("capacity_needed_validation"), "fp": res["false_positives_validation"],
            "explanation_reference": {k: ex.get(k) for k in ("reference_margin", "reference_score", "median_validation_score",
                                                             "mean_validation_score", "max_margin_error_vs_model", "block")},
            "explanation_globals": (ex.get("global_all_validation"), ex.get("global_validation_alerts")),
            "monitoring_reference": (mon["edges"], mon["null_95th_percentile"], mon["within_daytime_reference"]),
            "feature_reference": {f: v["day1_same_clock_vs_validation"] for f, v in res["monitoring"]["features"].items()},
            "thresholds": art["thresholds"].to_dict("records")}


def _changed_test_rows(data, artifacts):
    """Change the chronological TEST rows as much as possible: labels shuffled plus 3 extra frauds, amounts tripled,
    every V feature shifted, and the test scores of the saved model pushed up (a different distribution, not a shuffle)."""
    changed = data.copy()
    test = (changed["time_split"] == "test").to_numpy()
    rng = np.random.default_rng(3)
    changed.loc[test, "Class"] = rng.permutation(changed.loc[test, "Class"].to_numpy())
    genuine = changed.index[test & (changed["Class"] == 0).to_numpy()]
    changed.loc[genuine[:: max(1, len(genuine) // 3)][:3], "Class"] = 1
    changed.loc[test, "Amount"] = changed.loc[test, "Amount"] * 3
    changed.loc[test, V] = changed.loc[test, V] + rng.normal(0, 1.0, (int(test.sum()), len(V)))
    preds = artifacts["predictions"].copy()
    mask = (preds["split_column"] == "split_time") & (preds["part"] == "test")
    preds.loc[mask, "risk_score"] = preds.loc[mask, "risk_score"] ** 0.25
    preds.loc[mask, "predicted_fraud"] = (preds.loc[mask, "risk_score"] >= preds.loc[mask, "decision_threshold"]).astype(int)
    return changed, preds


@pytest.mark.parametrize("cfg", [ra.RiskConfig(), ra.RiskConfig(20, 50)], ids=["default", "wide_bands"])
def test_test_rows_change_nothing_that_is_chosen(phase5, cfg, monkeypatch):
    data, results, artifacts = phase5
    seen = []
    real_cut = ra.me.threshold_for_budget
    monkeypatch.setattr(ra.me, "threshold_for_budget", lambda s, b: (seen.append(np.sort(np.asarray(s))), real_cut(s, b))[1])
    base, base_art = ra.run_risk_analysis(cfg, inputs=make_inputs(data, results, artifacts), n_boot=40, save=False,
                                          log=lambda m: None)
    changed, preds = _changed_test_rows(data, artifacts)
    other, other_art = ra.run_risk_analysis(cfg, inputs={**make_inputs(data, results, artifacts), "df": changed, "predictions": preds},
                                            n_boot=40, save=False, log=lambda m: None)
    a, b = _choices(base, base_art), _choices(other, other_art)
    for key in a:
        assert a[key] == b[key], key
    # the change did reach the test results
    assert base["test"]["bands"] != other["test"]["bands"]
    assert base["monitoring"]["score"]["validation_to_test"] != other["monitoring"]["score"]["validation_to_test"]
    # every cut-off was computed from one model's VALIDATION scores, never from test scores
    val_scores = [np.sort(artifacts["predictions"].query("split_column == @s and part == 'validation'")["risk_score"].to_numpy())
                  for s in ("split_time", "split_random")]
    assert seen and all(any(len(x) == len(v) and np.array_equal(x, v) for v in val_scores) for x in seen)
    if cfg.high_per_1000 == 20:                 # the wide bands give the queue and the explanations something to work on
        assert base["queue"]["table"]["validation"][0]["alerts"] > 0 and base["explanations"] is not None


def test_custom_configuration_never_feeds_the_database(phase5, tmp_path, monkeypatch):
    data, results, artifacts = phase5
    monkeypatch.setattr(ra, "THRESHOLDS_PATH", tmp_path / "risk_thresholds.csv")
    res, _ = ra.run_risk_analysis(ra.RiskConfig(3, 12), inputs=make_inputs(data, results, artifacts), n_boot=20,
                                  save=True, output_dir=tmp_path / "custom", log=lambda m: None)
    assert not res["config"]["is_default"]
    assert not (tmp_path / "risk_thresholds.csv").exists()
    assert (tmp_path / "custom" / "business_insights_custom.md").exists()


def test_threshold_table_is_validation_only_and_in_range(risk):
    _, art, _ = risk
    t = art["thresholds"]
    assert set(t["chosen_on"]) == {"validation"} and t["cut_off"].between(0, 1).all()
    assert (t.groupby(["model_name", "split_column", "kind"]).size().loc[(slice(None), slice(None), "band")] == 2).all()


# ---------------------------------------------------------------- the real outputs (skipped until they exist)
real = pytest.mark.skipif(not (ra.RISK_RESULTS_PATH.exists() and ra.THRESHOLDS_PATH.exists() and fd.PREDICTIONS_PATH.exists()),
                          reason="run python -m src.risk_analysis first")


@real
def test_real_risk_results_match_the_saved_model_and_rules():
    res = json.loads(ra.RISK_RESULTS_PATH.read_text(encoding="utf-8"))
    mr = json.loads(fd.RESULTS_PATH.read_text(encoding="utf-8"))
    assert res["config"]["fingerprint"] == ra.RiskConfig().fingerprint and res["config"]["is_default"]
    assert res["config"]["high_cut_off"] == mr["time_split"]["thresholds"]["budget_2"]
    assert res["config"]["medium_cut_off"] == mr["time_split"]["thresholds"]["budget_10"]
    assert res["model_name"] == mr["deployed"]["model_name"]
    assert sum(b["actual_frauds"] for b in res["test"]["bands"]) == 74
    thresholds = pd.read_csv(ra.THRESHOLDS_PATH)
    assert set(thresholds["chosen_on"]) == {"validation"}
    queue = pd.read_csv(ra.QUEUE_PATH)
    assert len(queue) == next(b for b in res["test"]["bands"] if b["band"] == "High")["rows"]
