"""
Tests for src/fraud_detection.py (training, choosing, saving, predicting) and the generated report.

Most tests use small ARTIFICIAL data with a planted signal (frauds have lower V14 / V12 and higher V4),
so they run in seconds. The key leakage test scrambles the chronological TEST labels and checks that the
chosen model, its thresholds and every validation number stay exactly the same.
Tests at the bottom check the real saved model and its outputs (skipped until it has been trained).
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score

from src import fraud_detection as fd
from src import model_report
from src.data_loader import V_COLUMNS
from src.feature_engineering import feature_frame
from tests.test_database import synthetic_processed

FAST = ["always_legitimate", "rule_amount_le1_or_gt500", "logreg_v14_only", "logreg_weights_alpha100",
        "logreg_weights_alpha10", "logreg_none_alpha10", "logreg_smote01_alpha10", "xgb_weighted_depth3",
        "xgb_unweighted_depth3", "isolation_forest"]


def model_data(seed: int = 3) -> pd.DataFrame:
    """The database tests' artificial data plus a planted fraud signal."""
    df = synthetic_processed(seed)
    fraud = df["Class"].to_numpy() == 1
    rng = np.random.default_rng(seed)
    shift = {"V14": -2.5, "V12": -1.5, "V4": 1.5}
    for col, delta in shift.items():
        values = df[col].to_numpy(copy=True)
        values[fraud] += delta * (0.5 + rng.random(fraud.sum()))
        df[col] = values
    return df


def fast_candidates():
    by_name = {c.name: c for c in fd.candidate_list()}
    return [by_name[n] for n in FAST]


def run(df, tmp=None):
    kwargs = dict(df=df, candidates=fast_candidates(), n_boot=40, permutation_repeats=2, log=lambda m: None)
    if tmp is None:
        return fd.run_modelling(save=False, **kwargs)
    return fd.run_modelling(save=True, model_path=tmp / "model.pkl", metadata_path=tmp / "model.json",
                            predictions_path=tmp / "predictions.csv", results_path=tmp / "results.json",
                            scores_path=tmp / "scores.npz", report_path=tmp / "report.md", figures_dir=tmp / "figures",
                            **kwargs)


def perturbed_test_rows(data: pd.DataFrame) -> pd.DataFrame:
    """The same data with the chronological TEST rows changed in every way: labels shuffled, 3 extra frauds (so the
    fraud COUNT changes too) and different feature values. Nothing chosen may depend on any of this."""
    out = data.copy()
    test = (out["time_split"] == "test").to_numpy()
    labels = np.random.default_rng(9).permutation(out.loc[test, "Class"].to_numpy(copy=True))
    labels[np.flatnonzero(labels == 0)[:3]] = 1
    out.loc[test, "Class"] = labels
    for col in V_COLUMNS:
        out.loc[test, col] = -1.5 * out.loc[test, col] + 0.3
    out.loc[test, "Amount"] = out.loc[test, "Amount"] * 3
    return out


@pytest.fixture(scope="module")
def data():
    return model_data()


@pytest.fixture(scope="module")
def outputs(data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("phase5")
    results, artifacts = run(data, tmp)
    return results, artifacts, tmp


# ---------------------------------------------------------------- candidates and estimators
def test_candidate_list_is_small_unique_and_well_formed():
    cands = fd.candidate_list()
    names = [c.name for c in cands]
    assert len(names) == len(set(names))
    selectable = [c for c in cands if c.role == "selectable"]
    assert {c.family for c in selectable} == set(fd.FAMILY_ORDER)
    assert len(selectable) <= 12                                    # small grid on purpose
    assert all(c.role != "selectable" for c in cands if c.family in ("Baseline", "Isolation Forest"))
    assert fd.protocol_fingerprint(cands) == fd.protocol_fingerprint(fd.candidate_list())
    assert fd.protocol_fingerprint(cands[:-1]) != fd.protocol_fingerprint(cands)


def test_logistic_regression_uses_alpha_without_deprecation_warnings(data):
    train = data[data["time_split"] == "train"]
    for name in ("logreg_weights_alpha10", "logreg_smote01_alpha10", "logreg_v14_only"):
        c = next(c for c in fd.candidate_list() if c.name == name)
        _, _, messages = fd.fit_candidate(c, train)
        assert not [m for m in messages if "FutureWarning" in m or "deprecated" in m], messages


def test_smote_runs_only_while_fitting(data, monkeypatch):
    train = data[data["time_split"] == "train"]
    val = data[data["time_split"] == "validation"]
    calls = []
    original = SMOTE.fit_resample

    def spy(self, X, y):
        calls.append(len(X))
        return original(self, X, y)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    c = next(c for c in fd.candidate_list() if c.name == "logreg_smote01_alpha10")
    model, _, _ = fd.fit_candidate(c, train)
    assert calls == [len(train)]                                     # resampled the training rows, once
    scores = fd.risk_scores(model, feature_frame(val))
    assert calls == [len(train)] and len(scores) == len(val)         # scoring never resamples
    scaler = model.named_steps["prepare"].named_transformers_["pca_features"]
    assert np.allclose(scaler.mean_, train[V_COLUMNS].mean().to_numpy())   # scaling learned before SMOTE, on train


def test_isolation_forest_never_sees_labels(data, monkeypatch):
    seen = []
    original = fd.AnomalyPercentile.fit

    def spy(self, X, y=None):
        seen.append(y)
        return original(self, X, y)

    monkeypatch.setattr(fd.AnomalyPercentile, "fit", spy)
    train = data[data["time_split"] == "train"]
    c = next(c for c in fd.candidate_list() if c.name == "isolation_forest")
    model, _, _ = fd.fit_candidate(c, train)
    assert seen == [None]
    s = fd.risk_scores(model, feature_frame(train))
    assert s.min() >= 0 and s.max() <= 1 and abs(s.mean() - 0.5) < 0.05      # percentiles of the training rows


def test_amount_rule_boundaries():
    X = pd.DataFrame({"Amount": [0.0, 0.01, 1.0, 1.01, 500.0, 500.01]})
    assert fd.AmountRule().risk_score(X).tolist() == [0, 1, 1, 0, 0, 1]


def test_xgboost_weighting_is_computed_from_the_training_rows_given(data):
    train = data[data["time_split"] == "train"]
    subset = pd.concat([train[train["Class"] == 1], train[train["Class"] == 0].head(500)])   # a very different ratio
    ratio = 500 / (subset["Class"] == 1).sum()
    assert ratio != pytest.approx((train["Class"] == 0).sum() / (train["Class"] == 1).sum())
    by_name = {c.name: c for c in fd.candidate_list()}
    weighted, _, _ = fd.fit_candidate(by_name["xgb_weighted_depth3"], subset)      # the real code path
    plain, _, _ = fd.fit_candidate(by_name["xgb_unweighted_depth3"], subset)
    assert weighted.named_steps["model"].get_params()["scale_pos_weight"] == pytest.approx(ratio)
    assert plain.named_steps["model"].get_params()["scale_pos_weight"] == 1.0
    assert weighted.named_steps["model"].get_params().get("early_stopping_rounds") is None


def test_v14_baseline_ranks_exactly_like_minus_v14(data):
    train, val = data[data["time_split"] == "train"], data[data["time_split"] == "validation"]
    c = next(c for c in fd.candidate_list() if c.name == "logreg_v14_only")
    model, _, _ = fd.fit_candidate(c, train)
    assert model.named_steps["model"].coef_[0][0] < 0                 # frauds have lower V14
    y = val["Class"].to_numpy()
    assert average_precision_score(y, fd.risk_scores(model, feature_frame(val))) == pytest.approx(
        average_precision_score(y, -val["V14"].to_numpy()))


# ---------------------------------------------------------------- the selection rule
def _table(names, aps):
    return pd.DataFrame({"name": names, "pr_auc": aps})


def test_simpler_family_wins_when_shown_to_be_within_the_margin():
    cands = [fd.Candidate("lr", "Logistic Regression", "selectable", "class weights"),
             fd.Candidate("rf", "Random Forest", "selectable", "class weights"),
             fd.Candidate("xgb", "XGBoost", "selectable", "none")]
    names = ["lr", "rf", "xgb"]
    rng = np.random.default_rng(0)
    base = rng.normal(0.80, 0.02, 500)
    draws = np.c_[base - 0.01, base - 0.2, base]                       # LR always 0.01 behind, RF far behind
    sel = fd.choose_family(_table(names, [0.79, 0.60, 0.80]), draws, names, cands)
    assert sel["reference_family"] == "XGBoost" and sel["chosen_family"] == "Logistic Regression"
    assert sel["comparisons"]["Random Forest"]["non_inferior"] is False
    assert sel["upper_bound_percentile"] == pytest.approx(97.5)        # Bonferroni for 2 comparisons
    assert "simplicity rule" in sel["decided_by"]

    noisy = np.c_[base - rng.normal(0.03, 0.05, 500), base - 0.2, base]   # LR maybe much worse: not shown within 0.05
    sel = fd.choose_family(_table(names, [0.77, 0.60, 0.80]), noisy, names, cands)
    assert sel["chosen_family"] == "XGBoost" and "no simpler family" in sel["decided_by"]

    best_lr = np.c_[base + 0.05, base - 0.2, base]
    sel = fd.choose_family(_table(names, [0.85, 0.60, 0.80]), best_lr, names, cands)
    assert sel["chosen_family"] == "Logistic Regression" and "simplest" in sel["decided_by"]
    assert sum(sel["resample_win_share"].values()) == pytest.approx(1.0)


def test_models_are_compared_on_the_same_resamples():
    """Two families with IDENTICAL validation scores must tie in every resample - only a paired plan can do that."""
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(3000), np.ones(30)].astype(int)
    bursts = np.r_[np.full(3000, -1), np.repeat(np.arange(10), 3)]
    s = rng.random(len(y)) + 0.5 * y
    cands = [fd.Candidate("lr", "Logistic Regression", "selectable", "class weights"),
             fd.Candidate("xgb", "XGBoost", "selectable", "none")]
    plan = fd.me.BurstBootstrap(y, bursts, n_boot=50, seed=1)
    _, extra = fd.compare_on_validation(y, np.ones(len(y)), {"lr": s, "xgb": s.copy()}, cands, plan)
    assert np.array_equal(extra["ap_draws"][:, 0], extra["ap_draws"][:, 1])
    sel = extra["selection"]
    assert sel["comparisons"]["XGBoost"]["difference_upper_bound"] == 0
    assert sel["chosen_family"] == "Logistic Regression"


def test_imbalance_comparison_verdicts():
    names = ["logreg_none_alpha10", "logreg_weights_alpha10"]
    rng = np.random.default_rng(1)
    base = rng.normal(0.7, 0.02, 400)
    table = pd.DataFrame({"name": names, "pr_auc": [0.70, 0.75], "recall": [0.6, 0.5], "budget_threshold": [0.03, 0.9]})
    recall = np.c_[np.full(400, 0.6), np.full(400, 0.6) - rng.uniform(0.05, 0.15, 400)]   # weights catch FEWER at the budget
    rows = fd.imbalance_comparison(table, np.c_[base, base + 0.05], names, recall)
    assert [r["verdict"] for r in rows] == ["reference (no rebalancing)", "higher"]          # better ranking ...
    assert rows[1]["recall_verdict"] == "lower"                                             # ... but fewer frauds at the budget
    assert rows[1]["recall_difference_vs_none"] == pytest.approx(-0.1)
    rows = fd.imbalance_comparison(table, np.c_[base, base + rng.normal(0, 0.05, 400)], names)
    assert rows[1]["verdict"] == "no clear difference" and "recall_verdict" not in rows[1]


# ---------------------------------------------------------------- the whole run
def test_custom_data_cannot_overwrite_the_real_outputs(data):
    with pytest.raises(ValueError, match="pass every output path"):
        fd.run_modelling(df=data, candidates=fast_candidates()[:3], save=True, log=lambda m: None)


def test_every_model_is_fitted_on_its_training_rows_only(data, monkeypatch):
    calls = []
    original = fd.fit_candidate

    def spy(c, train):
        calls.append((c.name, frozenset(train.index)))
        return original(c, train)

    monkeypatch.setattr(fd, "fit_candidate", spy)
    results, artifacts = run(data)
    time_train = frozenset(data.index[data["time_split"] == "train"])
    random_train = frozenset(data.index[data["split"] == "train"])
    day1 = frozenset(data.index[(data["time_split"] == "train") & (data["Time"] < 86_400)])
    n_all, n_selectable = len(FAST), sum(c.role == "selectable" for c in fast_candidates())
    assert [rows for _, rows in calls[:n_all]] == [time_train] * n_all                    # chronological split
    assert [rows for _, rows in calls[n_all:n_all + n_selectable]] == [random_train] * n_selectable
    experiments = [rows for _, rows in calls[n_all + n_selectable:]]
    assert experiments and set(experiments) <= {day1, random_train}                       # time-of-day experiment
    # and the fitted scalers really learned from those rows
    for (column, name), model in artifacts["models"].items():
        prepare = getattr(model, "named_steps", {}).get("prepare")
        if prepare is not None and "pca_features" in getattr(prepare, "named_transformers_", {}):
            train = data[data[column] == "train"]
            assert np.allclose(prepare.named_transformers_["pca_features"].mean_, train[V_COLUMNS].mean().to_numpy()), name


def _choices(results: dict, artifacts: dict) -> dict:
    """Everything that is CHOSEN or learned before the test rows are scored."""
    t = results["time_split"]
    deployed = {k: v for k, v in results["deployed"].items() if k != "phase6_contract"}
    return {**{k: t[k] for k in ("selection", "thresholds", "threshold_stability", "imbalance_comparison",
                                 "family_budget_comparison", "break_even_validation", "validation_operating_points")},
            "validation_table": [{k: v for k, v in r.items() if k != "fit_seconds"} for r in t["validation_table"]],
            "importance": results["importance"], "time_of_day_main": results["time_of_day_experiment"]["main"],
            "deployed": deployed, "bundle_threshold": artifacts["bundle"]["threshold"]}


def test_test_rows_influence_nothing(data):
    """Scramble the chronological TEST labels: choice, thresholds and validation numbers must not move."""
    results, artifacts = run(data)
    scrambled = data.copy()
    test = scrambled["time_split"] == "test"
    labels = scrambled.loc[test, "Class"].to_numpy(copy=True)
    scrambled.loc[test, "Class"] = np.random.default_rng(9).permutation(labels)[::-1]
    results2, artifacts2 = run(scrambled)
    first, second = _choices(results, artifacts), _choices(results2, artifacts2)
    for key in first:
        assert first[key] == second[key], key
    t1, t2 = results["time_split"], results2["time_split"]
    chosen = t1["selection"]["chosen_config"]
    assert np.array_equal(artifacts["scores"]["time_split"]["test"][chosen], artifacts2["scores"]["time_split"]["test"][chosen])
    assert t1["test"]["ranking"]["pr_auc"] != t2["test"]["ranking"]["pr_auc"]     # the scramble did change test results


def test_test_features_and_fraud_count_influence_nothing(data):
    """Label-free leaks (thresholds from test scores, scalers fitted on test features) and count-based leaks
    (weights or prevalence from all labels) are invisible to a pure label shuffle - this catches them."""
    results, artifacts = run(data)
    results2, artifacts2 = run(perturbed_test_rows(data))
    first, second = _choices(results, artifacts), _choices(results2, artifacts2)
    for key in first:
        assert first[key] == second[key], key
    t = results2["time_split"]
    for k, threshold in t["thresholds"].items():                                   # test uses the frozen thresholds
        assert t["test"]["operating_points"][k]["threshold"] == threshold
    assert results2["time_split"]["test"]["scope"]["frauds"] == results["time_split"]["test"]["scope"]["frauds"] + 3


def test_run_writes_consistent_outputs(outputs, data):
    results, artifacts, tmp = outputs
    for name in ("model.pkl", "model.json", "predictions.csv", "results.json", "report.md"):
        assert (tmp / name).exists(), name
    assert len(list((tmp / "figures").glob("05_*.png"))) == 7
    pred = pd.read_csv(tmp / "predictions.csv")
    assert set(pred["part"]) == {"validation", "test"}                       # never a training row
    assert set(pred["split_column"]) == {"split_time", "split_random"}       # the schema's CHECK values
    assert pred["risk_score"].between(0, 1).all()
    assert (pred["predicted_fraud"] == (pred["risk_score"] >= pred["decision_threshold"]).astype(int)).all()
    assert not pred.duplicated(["model_name", "split_column", "transaction_id"]).any()
    for column, db_name in (("time_split", "split_time"), ("split", "split_random")):
        ids = set(data.loc[data[column].isin(["validation", "test"]), "transaction_id"])
        mine = pred[pred["split_column"] == db_name]
        assert set(mine["transaction_id"]) == ids
        truth = data.set_index("transaction_id").loc[mine["transaction_id"], column].to_numpy()
        assert (mine["part"].to_numpy() == truth).all()                           # every row's part is right
    assert (pred.loc[pred["model_name"] == results["deployed"]["model_name"], "decision_threshold"]
            == results["deployed"]["threshold"]).all()
    for section in (results["time_split"], results["split"]["like_for_like"]):     # test used the frozen thresholds
        for k, threshold in section["thresholds"].items():
            assert section["test"]["operating_points"][k]["threshold"] == threshold
    # bursts are the GLOBAL attacks: an attack split across parts stays one attack
    bursts = fd.me.global_burst_ids(data)
    for column in ("split", "time_split"):
        for part in ("train", "validation", "test"):
            frauds = (data[column] == part) & (data["Class"] == 1)
            assert results["scope"][column][part]["bursts"] == bursts[frauds].nunique()
    assert results["split"]["test_frauds_sharing_a_burst_with_training_frauds"] > 0
    json.loads((tmp / "results.json").read_text(encoding="utf-8"))           # strictly valid JSON
    meta = json.loads((tmp / "model.json").read_text(encoding="utf-8"))
    assert "model" not in meta and meta["training_period"]["refit_on_validation"] is False
    assert meta["phase6_contract"]["choose_bands_and_thresholds_on"].startswith("part = 'validation'")


def test_saved_model_round_trip_and_prediction_function(outputs, data):
    results, artifacts, tmp = outputs
    bundle = fd.load_model(tmp / "model.pkl")
    val = data[data["time_split"] == "validation"]
    out = fd.predict_transactions(val, bundle)
    chosen = results["time_split"]["selection"]["chosen_config"]
    assert np.allclose(out["risk_score"], artifacts["scores"]["time_split"]["validation"][chosen])
    assert out.index.equals(val.index) and "Class" not in out.columns
    assert (out["predicted_fraud"] == (out["risk_score"] >= bundle["threshold"]).astype(int)).all()
    train = data[data["time_split"] == "train"]
    same_second = (val["Time"] == train["Time"].max()).sum()                  # rows sharing the last training second
    assert out["in_training_period"].sum() == same_second                      # otherwise validation is after training
    assert fd.predict_transactions(train, bundle)["in_training_period"].all()


def test_prediction_function_ignores_the_label_and_validates_input(outputs, data):
    _, _, tmp = outputs
    bundle = fd.load_model(tmp / "model.pkl")
    rows = data.head(40)
    a = fd.predict_transactions(rows, bundle)
    b = fd.predict_transactions(rows.assign(Class=1 - rows["Class"]), bundle)
    c = fd.predict_transactions(rows.drop(columns=["Class", "Time", "transaction_id"]), bundle)
    assert a["risk_score"].equals(b["risk_score"]) and np.allclose(a["risk_score"], c["risk_score"])
    assert "in_training_period" not in c.columns and "transaction_id" not in c.columns
    assert fd.predict_transactions(rows, bundle, threshold=0.0)["predicted_fraud"].all()
    with pytest.raises(KeyError, match="V7"):
        fd.predict_transactions(rows.drop(columns="V7"), bundle)
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="missing or infinite"):
            fd.predict_transactions(rows.assign(V3=bad), bundle)
    with pytest.raises(ValueError, match="negative"):
        fd.predict_transactions(rows.assign(Amount=-1.0), bundle)
    with pytest.raises(TypeError):
        fd.predict_transactions(rows.assign(V5="x"), bundle)
    with pytest.raises(ValueError, match="threshold"):
        fd.predict_transactions(rows, bundle, threshold=2)
    assert len(fd.predict_transactions(rows.iloc[:0], bundle)) == 0


def test_a_score_equal_to_the_threshold_raises_an_alert(outputs, data):
    _, _, tmp = outputs
    bundle = fd.load_model(tmp / "model.pkl")
    rows = data.head(40)
    scores = fd.predict_transactions(rows, bundle)["risk_score"]
    t = float(scores.iloc[0])
    assert fd.predict_transactions(rows, bundle, threshold=t)["predicted_fraud"].iloc[0] == 1
    pred = fd.prediction_rows("m", "time_split", {"validation": rows, "test": rows.iloc[:0]},
                              {"validation": scores.to_numpy(), "test": np.empty(0)}, t)
    assert pred.loc[0, "predicted_fraud"] == 1
    with pytest.raises(ValueError, match="outside"):
        fd._deployable_threshold(float(np.nextafter(1.0, 2.0)), "test")


def test_prediction_edge_cases(outputs, data):
    _, _, tmp = outputs
    bundle = fd.load_model(tmp / "model.pkl")
    empty = pd.DataFrame(columns=list(bundle["features"]) + ["Time", "transaction_id"])   # e.g. a query with no rows
    assert len(fd.predict_transactions(empty, bundle)) == 0
    out = fd.predict_transactions(data.head(5).assign(Time=np.nan), bundle)
    assert out["in_training_period"].isna().all()                              # unknown time is not claimed out-of-sample
    ints = data.head(5).astype({c: "int64" for c in V_COLUMNS})                 # integer inputs are fine
    assert len(fd.predict_transactions(ints, bundle)) == 5


def test_report_can_be_rebuilt_from_saved_scores(outputs, data, tmp_path):
    results, _, tmp = outputs
    artifacts = model_report.load_artifacts(tmp / "scores.npz", df=data)
    path = model_report.write_report(results, artifacts, report_path=tmp_path / "r.md", figures_dir=tmp_path / "fig")
    assert path.read_text(encoding="utf-8") == (tmp / "report.md").read_text(encoding="utf-8")
    assert len(list((tmp_path / "fig").glob("05_*.png"))) == 7
    other = data.copy()
    other.loc[other["time_split"] == "validation", "transaction_id"] += 10_000_000
    with pytest.raises(ValueError, match="do not match"):
        model_report.load_artifacts(tmp / "scores.npz", df=other)


def test_load_model_checks_the_file(outputs, tmp_path):
    _, _, tmp = outputs
    with pytest.raises(FileNotFoundError):
        fd.load_model(tmp_path / "missing.pkl")
    joblib.dump({"model": None}, tmp_path / "bad.pkl")
    with pytest.raises(ValueError, match="not a fraud-model bundle"):
        fd.load_model(tmp_path / "bad.pkl")
    bundle = joblib.load(tmp / "model.pkl")
    for lib in ("scikit-learn", "xgboost", "imbalanced-learn"):
        old = {**bundle, "versions": {**bundle["versions"], lib: "0.0"}}
        joblib.dump(old, tmp_path / "old.pkl")
        with pytest.warns(UserWarning, match=f"{lib} 0.0"):
            fd.load_model(tmp_path / "old.pkl")


def test_experiments_use_only_the_rows_they_promise(outputs, data):
    results, _, _ = outputs
    main = results["time_of_day_experiment"]["main"]
    if main.get("skipped"):
        pytest.skip("synthetic data too small for the experiment")
    train_end = data.loc[data["time_split"] == "train", "Time"].max() / 3600
    assert main["fit"]["last_hour"] < 24 and main["evaluate"]["first_hour"] >= 24
    assert main["evaluate"]["last_hour"] <= train_end                          # never beyond the training period
    assert main["verdict"] in ("helps", "hurts", "no clear difference")


def test_report_is_generated_from_the_results(outputs):
    results, _, tmp = outputs
    text = (tmp / "report.md").read_text(encoding="utf-8")
    op = results["time_split"]["test"]["operating_points"]["budget_2"]
    assert f"**{op['tp']} of {op['actual_frauds']} actual frauds**" in text
    assert results["deployed"]["model_name"] in text and results["protocol"]["fingerprint"] in text
    assert "treated as a ranking, not as a probability" in text
    assert "If the scores were probabilities, adding them up would predict the number of frauds" in text
    assert "Band by band:" in text and "0.000" not in text.split("## 14.")[1].split("## 15.")[0]
    assert text.count("'probability of fraud'") == 1                          # only in the "may not claim" list
    assert "expected loss" in text.lower() and "multiplying risk_score by anything or adding it up" in text
    assert "~56,700" not in text and "barely moves" not in text                # no typed verdicts
    assert model_report.build_report(results) == text                         # deterministic for the same day


# ---------------------------------------------------------------- the real trained model (skipped until trained)
real = pytest.mark.skipif(not (fd.MODEL_PATH.exists() and fd.RESULTS_PATH.exists() and fd.PREDICTIONS_PATH.exists()),
                          reason="run python -m src.fraud_detection first")


@real
def test_real_results_match_the_current_rules_and_files():
    results = json.loads(fd.RESULTS_PATH.read_text(encoding="utf-8"))
    assert results["protocol"]["fingerprint"] == fd.protocol_fingerprint(fd.candidate_list())
    bundle = fd.load_model()
    assert bundle["model_name"] == results["deployed"]["model_name"]
    assert bundle["threshold"] == pytest.approx(results["deployed"]["threshold"])
    assert bundle["data_md5"] == fd.file_md5(fd.PROCESSED_PATH)
    scope = results["scope"]["time_split"]
    assert (scope["validation"]["frauds"], scope["test"]["frauds"]) == (57, 74)
    assert (scope["validation"]["bursts"], scope["test"]["bursts"]) == (13, 14)
    random_scope = results["scope"]["split"]                                   # the facts behind the "upper bound" caveat
    assert tuple(random_scope[p]["bursts"] for p in ("train", "validation", "test")) == (67, 41, 44)
    assert (results["split"]["test_frauds_sharing_a_burst_with_training_frauds"], results["split"]["test_frauds"]) == (90, 95)


@real
def test_real_predictions_are_reproducible_and_out_of_sample():
    from src.data_loader import load_processed_data
    df = load_processed_data()
    bundle = fd.load_model()
    pred = pd.read_csv(fd.PREDICTIONS_PATH)
    mine = pred[pred["model_name"] == bundle["model_name"]]
    assert mine["split_column"].eq("split_time").all()
    parts = df.set_index("transaction_id").loc[mine["transaction_id"], "time_split"]
    assert (mine["part"].to_numpy() == parts.to_numpy()).all()                 # every row's part matches its split
    sample = df[df["transaction_id"].isin(mine.groupby("part").head(1000)["transaction_id"])]   # both parts
    assert set(sample["time_split"]) == {"validation", "test"}
    fresh = fd.predict_transactions(sample, bundle).set_index("transaction_id")["risk_score"]
    stored = mine.set_index("transaction_id").loc[fresh.index, "risk_score"]
    assert np.allclose(fresh.to_numpy(), stored.to_numpy(), atol=1e-12)
    assert (pred["predicted_fraud"] == (pred["risk_score"] >= pred["decision_threshold"]).astype(int)).all()
