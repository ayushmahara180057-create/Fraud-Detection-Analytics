"""
Phase 7: the tables the Power BI dashboard reads (``python -m src.dashboard_export``).

Beginner note
-------------
Power BI is a drawing and calculating tool: it does not know anything about this project. So we hand it a set of
plain CSV files (written to ``dashboard/exports/``):

* one FACT table - one row per transaction (``fact_transactions.csv``) with the ACTUAL label and, for the rows the
  model scored out-of-sample, the model's risk band (a PREDICTION);
* small DIMENSION tables (hour, amount band, risk band, data part, operating point) that the fact and summary tables
  point to, so slicers and axes have proper labels and sort orders;
* SUMMARY tables with results that Power BI cannot recompute honestly (bootstrap intervals, AUCs, the queue replay,
  control limits, exposure by review delay). They are copied from the Phase 3, 5 and 6 result files, never retyped.

Every label column has a short stable CODE column (DAX filters use codes, so rewording a label never breaks a
measure) and a SORT column (so '10 per 1,000' does not sort before '2 per 1,000'). All text is plain ASCII, all flags
are 0/1 integers. The script checks that its inputs come from the same data and model before writing anything, and it
never writes the anonymised V1-V28 features.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src import database
from src import model_evaluation as me
from src import risk_analysis as ra
from src.data_loader import PROCESSED_PATH, load_processed_data
from src.fraud_detection import PREDICTIONS_PATH, RESULTS_PATH as MODEL_RESULTS_PATH, SCORES_PATH, file_md5

EXPORT_DIR = config.DASHBOARD_EXPORT_DIR
EDA_SUMMARY_PATH = config.REPORTS_DIR / "eda_summary.json"
TARGET = config.TARGET_COLUMN

ACTUAL_LABELS = {1: "Fraud (actual label)", 0: "Legitimate (actual label)"}
NOT_SCORED = "Not scored"
SCORED_PARTS = ("validation", "test")
PARTS = {  # code: (sort, role)
    "train": (1, "Model training rows - the model never scored them out-of-sample"),
    "validation": (2, "Used to CHOOSE the model, thresholds and risk bands"),
    "test": (3, "Reported ONCE after every choice - the realistic result"),
    "excluded_duplicate": (4, "Extra copies of identical records - in business totals, left out of modelling"),
}
OPERATING_POINTS = {  # code: (label, sort, alert budget per 1,000)
    "ranking": ("Ranking (all thresholds)", 1, None),
    "budget_2": ("2 alerts per 1,000 (High band)", 2, 2.0),
    "budget_5": ("5 alerts per 1,000", 3, 5.0),
    "budget_10": ("10 alerts per 1,000", 4, 10.0),
    "max_f1": ("Best F1 on validation", 5, None),
    "baseline_rule": ("Baseline's own rule", 6, None),
}
EVALUATION_SETS = {  # code: (label, sort)
    "validation": ("Validation - used to choose", 1),
    "test_time": ("Test, chronological - reported once", 2),
    "test_random": ("Test, random split - optimistic, different rows", 3),
}
METRICS = {  # result key: (code, label, sort)
    "pr_auc": ("pr_auc", "PR-AUC", 1), "roc_auc": ("roc_auc", "ROC-AUC", 2), "precision": ("precision", "Precision", 3),
    "recall": ("recall", "Recall", 4), "f1": ("f1", "F1", 5), "alerts_per_1000": ("alerts_per_1000", "Alerts per 1,000", 6),
    "fraud_value_caught_pct": ("value_in_alerts_share",
                               "Labelled fraud value in alerted transactions (share; gross, reachable only if held)", 7),
}
PERCENT_KEYS = {"fraud_value_caught_pct"}          # stored in percent by Phase 5; exported as a 0-1 share like every other rate
BAND_COLOURS = {"High": "#cce3fd", "Medium": "#6aabf1", "Low": "#2370cd", NOT_SCORED: "#5b6b85"}   # validated ordinal ramp
POLICY_SORT = {"fifo": 1, "score_first": 2, "amount_first": 3}

_WORDS = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "weights": "class weights",
          "weighted": "weighted", "unweighted": "unweighted", "none": "no rebalancing", "smote01": "SMOTE 0.1",
          "smote1": "SMOTE 1.0", "leaf5": "min leaf 5", "depth12": "max depth 12", "depth3": "depth 3", "depth5": "depth 5",
          "alpha100": "alpha 100", "alpha10": "alpha 10", "alpha1": "alpha 1"}
_SPECIAL = {"always_legitimate": "Baseline: always legitimate", "rule_amount_le1_or_gt500": "Baseline: amount rule (<=1 or >500)",
            "logreg_v14_only": "Baseline: logistic regression on V14 only", "isolation_forest": "Isolation forest (unsupervised)"}


class ExportMismatch(RuntimeError):
    """The input files do not belong together (different data, model or cut-offs)."""


def model_label(name: str) -> str:
    """'xgb_weighted_depth5' -> 'XGBoost, weighted, depth 5' (readable names for visuals; the code stays in model_code)."""
    if name in _SPECIAL:
        return _SPECIAL[name]
    parts = name.split("_")
    if all(p in _WORDS for p in parts):
        return ", ".join(_WORDS[p] for p in parts)
    return name


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing - run the earlier phases first (see README).")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_sources() -> dict:
    """Everything the export needs, from the files the earlier phases wrote."""
    for path in (PREDICTIONS_PATH, ra.THRESHOLDS_PATH, ra.QUEUE_PATH, SCORES_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing - run python -m src.fraud_detection and python -m src.risk_analysis first.")
    return {"df": load_processed_data(),
            "predictions": pd.read_csv(PREDICTIONS_PATH),
            "thresholds": pd.read_csv(ra.THRESHOLDS_PATH),
            "model_results": _read_json(MODEL_RESULTS_PATH),
            "risk_results": _read_json(ra.RISK_RESULTS_PATH),
            "eda": _read_json(EDA_SUMMARY_PATH),
            "queue": pd.read_csv(ra.QUEUE_PATH),
            "scores": dict(np.load(SCORES_PATH, allow_pickle=False)),
            "data_md5": file_md5(PROCESSED_PATH)}


def check_sources(src: dict) -> None:
    """Refuse to export if the inputs disagree - a dashboard mixing two runs would show numbers that never existed together."""
    mr, rr = src["model_results"], src["risk_results"]
    problems = []
    model = mr["deployed"]["model_name"]
    if rr["model_name"] != model:
        problems.append(f"risk results are for {rr['model_name']}, model results for {model}")
    for name, md5 in (("model results", mr.get("data_md5")), ("risk results", rr.get("data_md5"))):
        if src.get("data_md5") and md5 and md5 != src["data_md5"]:
            problems.append(f"{name} were computed on different processed data (MD5 {md5} vs {src['data_md5']})")
    if not rr["config"]["is_default"]:
        problems.append("risk results come from a what-if configuration, not the main run")
    thr = src["thresholds"]
    bands = thr[(thr["model_name"] == model) & (thr["split_column"] == "split_time") & (thr["kind"] == "band")]
    if len(bands) != 2 or float(bands["cut_off"].max()) != rr["config"]["high_cut_off"] \
            or float(bands["cut_off"].min()) != rr["config"]["medium_cut_off"]:
        problems.append("risk_thresholds.csv does not hold the band cut-offs of risk_results.json")
    if float(rr["config"]["high_cut_off"]) != float(mr["deployed"]["threshold"]):
        problems.append("the High band cut-off is not the deployed model's alert threshold")
    preds = src["predictions"]
    if preds[(preds["model_name"] == model) & (preds["split_column"] == "split_time")].empty:
        problems.append(f"model_predictions.csv has no rows for {model}")
    chosen = mr["time_split"]["chosen"]["name"]
    if f"time_split__test__{chosen}" not in src["scores"]:
        problems.append(f"model_scores.npz has no test scores for the chosen candidate {chosen}")
    if problems:
        raise ExportMismatch("Inputs do not belong together: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# fact and dimension tables
# ---------------------------------------------------------------------------
def fact_transactions(df: pd.DataFrame, predictions: pd.DataFrame, model: str, high_cut: float, medium_cut: float) -> pd.DataFrame:
    """One row per transaction. ACTUAL label columns and PREDICTION columns are kept apart and named so.

    risk_score is exported only for sorting and the alert list; it is a ranking, never a probability, and must never be
    summed or averaged (the guide sets it to "Don't summarize"). Rows the model never scored carry the explicit band
    'Not scored' (not a blank), so DAX can never mistake them for 'not alerted'."""
    seconds = df["Time"].round().astype("int64")
    bursts = pd.Series(me.global_burst_ids(df).to_numpy(), index=df.index)    # -1 for genuine rows and duplicate copies
    fact = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype("int64"),
        "time_seconds": seconds,
        "elapsed_hour": seconds // 3600,
        "amount": df["Amount"].round(2),
        "amount_band_id": database.band_id_for(df["Amount"]),
        "actual_fraud": df[TARGET].astype("int64"),
        "actual_class": df[TARGET].map(ACTUAL_LABELS).astype(str),
        "fraud_burst_id": bursts.where(bursts >= 0).astype("Int64"),
        "is_exact_duplicate": df["is_exact_duplicate"].astype("int64"),
        "copy_status": np.where(df["is_exact_duplicate"].astype(bool), "Extra duplicate copy", "Original record"),
        "time_split_part": df["time_split"].astype(str),
    })
    unknown = set(fact["time_split_part"]) - set(PARTS)
    if unknown:
        raise ExportMismatch(f"Unknown time_split values: {sorted(unknown)}")
    mine = predictions[(predictions["model_name"] == model) & (predictions["split_column"] == "split_time")]
    fact = fact.merge(mine[["transaction_id", "part", "risk_score", "predicted_fraud"]], on="transaction_id", how="left",
                      validate="one_to_one")
    scored = fact["risk_score"].notna()
    if not (fact.loc[scored, "part"] == fact.loc[scored, "time_split_part"]).all():
        raise ExportMismatch("A prediction's part does not match the transaction's chronological split.")
    if not (fact["time_split_part"].isin(SCORED_PARTS) == scored).all():
        raise ExportMismatch("Exactly the validation and test rows must carry an out-of-sample score.")
    bands = pd.Series(NOT_SCORED, index=fact.index, dtype=object)
    bands[scored] = ra.assign_bands(fact.loc[scored, "risk_score"].to_numpy(), high_cut, medium_cut)
    fact["risk_band"] = bands
    if not ((fact.loc[scored, "risk_band"] == "High").astype("int64") == fact.loc[scored, "predicted_fraud"].astype("int64")).all():
        raise ExportMismatch("The High band is not the model's alert set (predicted_fraud).")
    order = fact.loc[scored].sort_values(["time_split_part", "risk_score", "transaction_id"], ascending=[True, False, True])
    rank = pd.Series(order.groupby("time_split_part").cumcount().to_numpy() + 1, index=order.index)
    fact["risk_rank_in_part"] = rank.reindex(fact.index).astype("Int64")
    return fact[["transaction_id", "time_seconds", "elapsed_hour", "amount", "amount_band_id", "actual_fraud", "actual_class",
                 "fraud_burst_id", "is_exact_duplicate", "copy_status", "time_split_part", "risk_band", "risk_score",
                 "risk_rank_in_part"]]


def dim_hour() -> pd.DataFrame:
    h = database.dimension_frames()["dim_hour"].copy()
    h["is_assumed_night"] = h["is_assumed_night"].astype("int64")
    h["clock_label_assumed"] = h["hour_of_day_assumed"].map(lambda x: f"{x:02d}:00 (assumed clock)")
    h["day_label"] = "Elapsed day " + h["day_number"].astype(str)
    h["day_hour_label"] = h["day_label"] + ", " + h["hour_of_day_assumed"].map(lambda x: f"{x:02d}:00")
    return h[["elapsed_hour", "day_number", "day_label", "hour_of_day_assumed", "clock_label_assumed", "day_hour_label",
              "is_assumed_night"]]


def dim_amount_band() -> pd.DataFrame:
    b = database.dimension_frames()["dim_amount_band"].rename(columns={"band_id": "amount_band_id", "band_label": "amount_band"})
    b["sort_order"] = b["amount_band_id"]
    return b[["amount_band_id", "amount_band", "sort_order", "lower_exclusive", "upper_inclusive"]]


def dim_risk_band(rr: dict) -> pd.DataFrame:
    c = rr["config"]
    hi, cum = c["high_per_1000"], c["medium_per_1000"]
    rows = [("High", 1, 1, hi, hi, c["high_cut_off"], "Manual review (alert)",
             f"Top {hi:g} per 1,000 validation transactions by risk score - a PREDICTION for review, not confirmed fraud"),
            ("Medium", 2, 1, cum - hi, cum, c["medium_cut_off"], "Watch list (descriptive, assumed action)",
             f"Next {cum - hi:g} per 1,000 validation transactions"),
            ("Low", 3, 1, None, None, None, "No action", "Below the Medium cut-off - not alerted, which is not the same as safe"),
            (NOT_SCORED, 4, 0, None, None, None, "None", "Training-period rows and duplicate copies: never scored out-of-sample")]
    out = pd.DataFrame(rows, columns=["risk_band", "sort_order", "is_scored", "band_budget_per_1000", "cumulative_budget_per_1000",
                                      "score_lower_bound_validation", "action", "meaning"])
    out["colour_hex"] = out["risk_band"].map(BAND_COLOURS)
    return out


def dim_part(fact: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, (sort, role) in PARTS.items():
        sub = fact[fact["time_split_part"] == code]
        rows.append({"time_split_part": code, "sort_order": sort, "is_scored": int(code in SCORED_PARTS), "role": role,
                     "first_elapsed_hour": round(sub["time_seconds"].min() / 3600, 2) if len(sub) else None,
                     "last_elapsed_hour": round(sub["time_seconds"].max() / 3600, 2) if len(sub) else None})
    return pd.DataFrame(rows)


def dim_operating_point() -> pd.DataFrame:
    return pd.DataFrame([{"op_code": k, "operating_point": v[0], "sort_order": v[1], "alert_budget_per_1000": v[2]}
                         for k, v in OPERATING_POINTS.items()])


def band_mix_metric() -> pd.DataFrame:
    """A 3-row helper table for the 'what each band holds' 100% bar (metric on the axis, band in the legend)."""
    return pd.DataFrame({"metric_code": ["transactions", "frauds", "fraud_value"],
                         "metric": ["Transactions", "Labelled frauds", "Labelled fraud value"], "sort_order": [1, 2, 3]})


# ---------------------------------------------------------------------------
# model performance tables (Phase 5 results, copied - never recomputed here)
# ---------------------------------------------------------------------------
def _metric_rows(model: str, family: str, eval_code: str, op_code: str, values: dict, intervals: dict | None, keys) -> list[dict]:
    rows = []
    for key in keys:
        if values.get(key) is None:
            continue
        code, label, sort = METRICS[key]
        ci = (intervals or {}).get(key) or {}
        scale = 100.0 if key in PERCENT_KEYS else 1.0
        rows.append({"model_code": model, "model_label": model_label(model), "family": family, "eval_code": eval_code,
                     "evaluation_set": EVALUATION_SETS[eval_code][0], "eval_sort": EVALUATION_SETS[eval_code][1],
                     "op_code": op_code, "metric_code": code, "metric": label, "metric_sort": sort,
                     "value": float(values[key]) / scale,
                     "ci_low_95": None if ci.get("low") is None else ci["low"] / scale,
                     "ci_high_95": None if ci.get("high") is None else ci["high"] / scale})
    return rows


def model_metrics(mr: dict) -> pd.DataFrame:
    """Long table: one row per (model, evaluation set, operating point, metric) with its 95% burst-bootstrap interval
    where Phase 5 computed one. Validation compares every candidate; test holds only what was scored on test."""
    t = mr["time_split"]
    ranking, at_op = ("pr_auc", "roc_auc"), ("precision", "recall", "f1", "alerts_per_1000", "fraud_value_caught_pct")
    rows = []
    for r in t["validation_table"]:
        rows += _metric_rows(r["name"], r["family"], "validation", "ranking", r,
                             {k: {"low": r.get(f"{k}_low"), "high": r.get(f"{k}_high")} for k in ranking}, ranking)
        rows += _metric_rows(r["name"], r["family"], "validation", "budget_2", r,
                             {"recall": {"low": r.get("recall_low"), "high": r.get("recall_high")}}, at_op)
    chosen_family = next(r["family"] for r in t["validation_table"] if r["name"] == t["chosen"]["name"])
    for eval_code, block, model in (("test_time", t["test"], mr["deployed"]["model_name"]),
                                    ("test_random", mr["split"]["like_for_like"]["test"], mr["deployed"]["random_split_model_name"])):
        ops = block["operating_points"]
        rows += _metric_rows(model, chosen_family, eval_code, "ranking", block["ranking"], ops["budget_2"]["intervals"], ranking)
        for op in ("budget_2", "budget_5", "budget_10", "max_f1"):
            rows += _metric_rows(model, chosen_family, eval_code, op, ops[op], ops[op]["intervals"], at_op)
    for name, b in t["baselines_test"].items():
        if name.startswith("chosen_model"):
            continue                                   # the chosen model at another alert rate - not a separate model
        rows += _metric_rows(name, "Baseline", "test_time", "ranking", b, None, ranking)
        rows += _metric_rows(name, "Baseline", "test_time", "baseline_rule", b, None, at_op)
    out = pd.DataFrame(rows)
    chosen_label = f"Chosen model: {model_label(t['chosen']['name'])} (chronological split)"
    out.loc[out["model_code"] == mr["deployed"]["model_name"], "model_label"] = chosen_label
    out.loc[out["model_code"] == mr["deployed"]["random_split_model_name"], "model_label"] = \
        "Same configuration on the random split (optimistic, different rows)"
    order = {label: i + 1 for i, label in enumerate(dict.fromkeys(out["model_label"]))}
    out["model_sort"] = out["model_label"].map(order)
    return out


def model_comparison_validation(mr: dict) -> pd.DataFrame:
    """Wide table of every candidate on VALIDATION - the only rows on which all candidates were compared."""
    t = mr["time_split"]
    keep = ["name", "family", "role", "imbalance", "pr_auc", "pr_auc_low", "pr_auc_high", "roc_auc", "roc_auc_low",
            "roc_auc_high", "recall", "recall_low", "recall_high", "precision", "f1"]
    out = pd.DataFrame(t["validation_table"])[keep].rename(columns={"name": "model_code"})
    out.insert(1, "model_label", out["model_code"].map(model_label))
    out.insert(2, "is_chosen", (out["model_code"] == t["chosen"]["name"]).astype("int64"))
    out.insert(3, "is_baseline", (out["role"] == "baseline").astype("int64"))
    out = out.sort_values(["is_baseline", "pr_auc"], ascending=[True, False]).reset_index(drop=True)
    out["rank_sort"] = np.arange(1, len(out) + 1)          # best supervised first, baselines last
    return out


def confusion_matrix_test(mr: dict) -> pd.DataFrame:
    """Counts at each operating point on the chronological TEST rows (actual label x model alert)."""
    rows = []
    for op in ("budget_2", "budget_5", "budget_10", "max_f1"):
        m = mr["time_split"]["test"]["operating_points"][op]
        for actual, a_sort, predicted, p_sort, cell, count in (
                ("Fraud (actual label)", 1, "Alert (predicted high risk)", 1, "TP", m["tp"]),
                ("Legitimate (actual label)", 2, "Alert (predicted high risk)", 1, "FP", m["fp"]),
                ("Fraud (actual label)", 1, "No alert", 2, "FN", m["fn"]),
                ("Legitimate (actual label)", 2, "No alert", 2, "TN", m["tn"])):
            rows.append({"op_code": op, "actual": actual, "actual_sort": a_sort, "predicted": predicted, "predicted_sort": p_sort,
                         "cell": cell, "count": int(count)})
    return pd.DataFrame(rows)


def _curve(x: np.ndarray, y: np.ndarray, envelope: bool) -> tuple[np.ndarray, np.ndarray]:
    """One point per distinct x. PR: interpolated precision (max precision at recall >= r); ROC: max TPR at each FPR."""
    frame = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].max().sort_values("x").reset_index(drop=True)
    if envelope:
        frame["y"] = frame["y"][::-1].cummax()[::-1]
    return frame["x"].to_numpy(), frame["y"].to_numpy()


def curve_points(df: pd.DataFrame, scores: dict, chosen: str, model: str, max_points: int = 300) -> pd.DataFrame:
    """Precision-recall and ROC curve points of the chosen model on validation and test, one row per distinct x so a
    Power BI line chart never adds two points together."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    y_by_id = df.set_index("transaction_id")[TARGET]
    rows = []
    for part, eval_code in (("validation", "validation"), ("test", "test_time")):
        ids = scores[f"time_split__{part}__transaction_id"]
        s = scores[f"time_split__{part}__{chosen}"]
        y = y_by_id.loc[ids].to_numpy()
        p, r, _ = precision_recall_curve(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        for curve_code, curve, x, yv, envelope in (("pr", "Precision-recall (interpolated)", r, p, True),
                                                   ("roc", "ROC", fpr, tpr, False)):
            cx, cy = _curve(x, yv, envelope)
            keep = np.unique(np.r_[np.linspace(0, len(cx) - 1, min(max_points, len(cx))).round().astype(int), len(cx) - 1])
            for i, k in enumerate(keep):
                rows.append({"model_code": model, "eval_code": eval_code, "evaluation_set": EVALUATION_SETS[eval_code][0],
                             "eval_sort": EVALUATION_SETS[eval_code][1], "curve_code": curve_code, "curve": curve,
                             "point_order": i + 1, "x": float(cx[k]), "y": float(cy[k])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# risk tables (Phase 6 results, copied)
# ---------------------------------------------------------------------------
def risk_exposure(rr: dict) -> pd.DataFrame:
    """Labelled fraud value reachable by A (holding alerted payments in real time) and B (a review after the payment that
    can stop only LATER attempts of the same attack), per alert budget and review delay. A and B overlap: never add them."""
    rows = []
    high_budget = rr["config"]["high_per_1000"]
    for part in SCORED_PARTS:
        total = rr["scope"][part]["fraud_value"]
        for s in rr[part]["scenarios"]:
            base = {"part": part, "budget_per_1000": s["budget_per_1000"], "is_high_band_budget": int(s["budget_per_1000"] == high_budget),
                    "alerts": s["alerts"], "genuine_payments_alerted": s["genuine_held"], "part_labelled_fraud_value": total}
            h = s["hold"]
            lobo = h.get("leave_one_burst_out") or [None, None]
            rows.append({**base, "action_code": "A", "action": "A. Real-time hold (upper bound)", "action_sort": 1,
                         "review_minutes": None, "labelled_fraud_value": h["fraud_value"], "share": h["share"],
                         "share_without_largest_fraud": h.get("share_without_largest"),
                         "share_one_burst_left_out_low": lobo[0], "share_one_burst_left_out_high": lobo[-1], "frauds": h["frauds"],
                         "assumption": "The alerted payment itself is stopped before it completes; every alerted genuine payment is held too"})
            for latency, r in s["review_after_latency"].items():
                lobo = r.get("leave_one_burst_out") or [None, None]
                rows.append({**base, "action_code": "B", "action": "B. Review after the payment", "action_sort": 2,
                             "review_minutes": int(latency), "labelled_fraud_value": r["fraud_value"], "share": r["share"],
                             "share_without_largest_fraud": r.get("share_without_largest"),
                             "share_one_burst_left_out_low": lobo[0], "share_one_burst_left_out_high": lobo[-1], "frauds": r["frauds"],
                             "assumption": "Only later attempts of the same burst are reachable, and only if the bank can link them to one attacker"})
    out = pd.DataFrame(rows)
    out["review_minutes"] = out["review_minutes"].astype("Int64")
    return out


def risk_queue_replay(rr: dict) -> pd.DataFrame:
    q = rr["queue"]
    names = q.get("policy_names", {})
    rows = []
    for part in SCORED_PARTS:
        for r in q["table"][part]:
            rows.append({"part": part, "capacity_per_hour": r["capacity_per_hour"], "policy_code": r["policy"],
                         "policy": names.get(r["policy"], r["policy"]), "policy_sort": POLICY_SORT.get(r["policy"], 9),
                         "is_chosen_policy": int(r["policy"] == q["chosen_policy"]),
                         "is_primary_capacity": int(r["capacity_per_hour"] == q["primary_capacity"]),
                         "frauds_reviewed_within_30_min": r["frauds_reviewed_within_30"],
                         "frauds_reviewed_within_60_min": r["frauds_reviewed_within_60"],
                         "bursts_reached_within_30_min": r["bursts_reviewed_within_30"],
                         "median_minutes_to_review_end": r["median_wait_minutes"], "p95_minutes_to_review_end": r["p95_wait_minutes"],
                         "longest_wait_minutes": r.get("max_wait_minutes"), "largest_backlog": r["max_backlog"],
                         "carried_over_at_window_start": r.get("carried_over_backlog", 0)})
    return pd.DataFrame(rows)


def alert_rate_control(rr: dict) -> pd.DataFrame:
    rows = []
    for part in SCORED_PARTS:
        for band, ctl in rr[part]["alert_rate_control"].items():
            for h in ctl["hours"]:
                rows.append({"part": part, "risk_band": band, "elapsed_hour": h["elapsed_hour"], "transactions": h["transactions"],
                             "alerts": h["alerts"], "expected_from_budget": h["expected"], "control_low_99": h["low"],
                             "control_high_99": h["high"], "outside_range": int(h["outside"])})
    return pd.DataFrame(rows)


def alert_queue(queue: pd.DataFrame) -> pd.DataFrame:
    """The test-window alerts with their explanation. Amount, score and the historical label come from the fact table
    through the relationship, so they exist in one place only."""
    wait = [c for c in queue.columns if c.startswith("minutes_to_review_end_")]
    if len(wait) != 1:
        raise ExportMismatch("The alert queue file must hold exactly one review-time column.")
    out = queue.rename(columns={wait[0]: "minutes_to_review_end_chosen_policy"})
    keep = ["transaction_id", "arrival_order", "minutes_to_review_end_chosen_policy", "net_vs_typical", "strong_component_block",
            "amount_effect", "other_components", "top_reasons"]
    return out[[c for c in keep if c in out.columns]]


def eda_segments(eda: dict) -> pd.DataFrame:
    """Phase 3 monitoring segments on TRAINING rows with their robust lift interval and verdict."""
    out = pd.DataFrame(eda["segments_training_rows"])
    keep = ["segment", "transactions", "frauds", "fraud_rate_pct", "lift", "lift_robust_low", "lift_robust_high",
            "verdict", "share_of_frauds_pct", "fraud_amount", "share_of_fraud_value_pct"]
    out = out[[c for c in keep if c in out.columns]].copy()
    empty = out["transactions"] == 0          # e.g. duplicate copies: excluded from training rows by construction
    out.loc[empty, "verdict"] = "n/a - no training rows (this segment is excluded from training by construction)"
    out.insert(1, "segment_sort", np.arange(1, len(out) + 1))
    out["rows_used"] = "Training rows of both splits only (Phase 3 modelling view)"
    return out


# ---------------------------------------------------------------------------
# build, write
# ---------------------------------------------------------------------------
def build_tables(src: dict) -> dict[str, pd.DataFrame]:
    check_sources(src)
    mr, rr = src["model_results"], src["risk_results"]
    model = mr["deployed"]["model_name"]
    fact = fact_transactions(src["df"], src["predictions"], model, rr["config"]["high_cut_off"], rr["config"]["medium_cut_off"])
    return {
        "fact_transactions": fact,
        "dim_hour": dim_hour(), "dim_amount_band": dim_amount_band(), "dim_risk_band": dim_risk_band(rr),
        "dim_part": dim_part(fact), "dim_operating_point": dim_operating_point(), "band_mix_metric": band_mix_metric(),
        "model_metrics": model_metrics(mr), "model_comparison_validation": model_comparison_validation(mr),
        "confusion_matrix_test": confusion_matrix_test(mr),
        "curve_points": curve_points(src["df"], src["scores"], mr["time_split"]["chosen"]["name"], model),
        "risk_exposure": risk_exposure(rr), "risk_queue_replay": risk_queue_replay(rr),
        "alert_rate_control": alert_rate_control(rr), "alert_queue_test": alert_queue(src["queue"]),
        "eda_segments_training": eda_segments(src["eda"]),
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path | None = None) -> dict[str, Path]:
    """Write every table as UTF-8 CSV ('.' decimals, blank cell = missing, plain ASCII text)."""
    out_dir = Path(out_dir or EXPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, frame in tables.items():
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8", float_format="%.10g", lineterminator="\n")
        paths[name] = path
    return paths


def main(argv: list[str] | None = None) -> None:
    from src import dashboard_docs, dashboard_preview
    print("Phase 7 - Power BI dashboard exports")
    src = load_sources()
    tables = build_tables(src)
    paths = write_tables(tables)
    for name, frame in tables.items():
        print(f"  {name}.csv: {len(frame):,} rows")
    for p in dashboard_docs.write_all(tables, src):
        print(f"  wrote {Path(p).relative_to(config.PROJECT_ROOT)}")
    for p in dashboard_preview.write_previews(tables, src):
        print(f"  wrote {Path(p).relative_to(config.PROJECT_ROOT)}")
    print(f"Done: {len(paths)} CSV files in {EXPORT_DIR.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
