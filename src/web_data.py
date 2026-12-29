"""
Data for the Streamlit web app (app/streamlit_app.py): read-only views of the project's saved results.

Beginner note
-------------
Every number the web app shows comes from files the pipeline already wrote:

* dashboard/exports/*.csv - the same 16 tables the Power BI dashboard imports;
* reports/*.json - the Phase 3, 5 and 6 results;
* the saved model and risk cut-offs (only for scoring new transactions).

So the web app, the reports and the Power BI dashboard always show the same numbers. Nothing here trains a model,
chooses a threshold or changes a file. The functions are plain pandas; the app adds Streamlit's caching on top, and the
tests (tests/test_web_app.py) check them against the reports.

Words: "labelled" / "actual" fraud = the historical label; an "alert" = the model sent a transaction to review (a
prediction, not confirmed fraud); the risk score RANKS transactions and is never used as a probability.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, predict
from src import fraud_detection as fd
from src import model_evaluation as me
from src import risk_analysis as ra

EXPORTS = config.DASHBOARD_EXPORT_DIR
FIGURES = config.REPORTS_DIR / "figures"
SCREENSHOTS = config.PROJECT_ROOT / "dashboard" / "screenshots"
MODEL_RESULTS_PATH = Path(fd.RESULTS_PATH)
RISK_RESULTS_PATH = Path(ra.RISK_RESULTS_PATH)
EDA_SUMMARY_PATH = config.REPORTS_DIR / "eda_summary.json"
ALERT_QUEUE_PATH = config.REPORTS_DIR / "risk_alert_queue_test.csv"

# file -> the command that creates it (shown by the app when something is missing)
REQUIRED = {
    EXPORTS / "fact_transactions.csv": "python -m src.dashboard_export",
    EXPORTS / "model_metrics.csv": "python -m src.dashboard_export",
    MODEL_RESULTS_PATH: "python -m src.fraud_detection",
    RISK_RESULTS_PATH: "python -m src.risk_analysis",
    EDA_SUMMARY_PATH: "python -m src.eda",
    ALERT_QUEUE_PATH: "python -m src.risk_analysis",
}
FACT_COLUMNS = ["transaction_id", "elapsed_hour", "amount", "amount_band_id", "actual_fraud", "is_exact_duplicate",
                "time_split_part", "risk_band", "risk_score"]


# ---------------------------------------------------------------------------------------------------------- loading
def missing_outputs() -> list[tuple[str, str]]:
    """(file, command that creates it) for every required output that does not exist yet."""
    return [(p.relative_to(config.PROJECT_ROOT).as_posix(), cmd) for p, cmd in REQUIRED.items() if not p.exists()]


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_table(name: str) -> pd.DataFrame:
    """One of the 16 dashboard tables (dashboard/exports/<name>.csv)."""
    return pd.read_csv(EXPORTS / f"{name}.csv")


def load_fact() -> pd.DataFrame:
    """The 284,807-row transaction table: actual label for every row; risk band and score for validation/test rows."""
    return pd.read_csv(EXPORTS / "fact_transactions.csv", usecols=FACT_COLUMNS)


def load_alert_queue() -> pd.DataFrame:
    """The test-window alert queue with a short explanation per alert (historical label in its own column)."""
    return pd.read_csv(ALERT_QUEUE_PATH)


# ------------------------------------------------------------------------------------------------------- overview
def whole_file_kpis(fact: pd.DataFrame) -> dict:
    """Actual labels over the whole file (historical facts, no model involved)."""
    fraud = fact["actual_fraud"] == 1
    total_value, fraud_value = float(fact["amount"].sum()), float(fact.loc[fraud, "amount"].sum())
    return {"transactions": len(fact), "frauds": int(fraud.sum()), "fraud_rate": float(fraud.mean()),
            "total_value": round(total_value, 2), "fraud_value": round(fraud_value, 2),
            "fraud_value_share": fraud_value / total_value if total_value else None,
            "elapsed_hours": float(fact["elapsed_hour"].max() + 1)}


def deployed_model(model_results: dict) -> dict:
    return model_results["deployed"]


def test_window_kpis(model_results: dict, model_metrics: pd.DataFrame) -> dict:
    """The deployed model on the chronological test window at the main operating point (2 alerts per 1,000), with
    the burst-bootstrap intervals the dashboard shows. Test rows were scored once and never used to choose."""
    test = model_results["time_split"]["test"]
    op, scope = test["operating_points"]["budget_2"], test["scope"]
    mm = model_metrics[(model_metrics["model_code"] == deployed_model(model_results)["model_name"])
                       & (model_metrics["eval_code"] == "test_time") & (model_metrics["op_code"] == "budget_2")]
    ci = {r.metric_code: (r.ci_low_95, r.ci_high_95) for r in mm.itertuples()}
    return {"rows": op["rows"], "frauds": op["actual_frauds"], "alerts": op["alerts"],
            "alerts_per_1000": op["alerts_per_1000"], "caught": op["tp"], "genuine_alerted": op["fp"],
            "missed": op["fn"], "recall": op["recall"], "recall_ci": ci.get("recall"),
            "precision": op["precision"], "precision_ci": ci.get("precision"), "threshold": op["threshold"],
            "bursts": scope["bursts"], "first_hour": scope["first_hour"], "last_hour": scope["last_hour"],
            "window_hours": scope["last_hour"] - scope["first_hour"]}


# ------------------------------------------------------------------------------------------- where fraud happens
def amount_band_table(fact: pd.DataFrame, dim_amount_band: pd.DataFrame) -> pd.DataFrame:
    """Actual labels by amount band over the whole file: count risk (fraud rate) next to money risk (fraud value)."""
    g = fact.assign(fraud_amount=fact["amount"].where(fact["actual_fraud"] == 1, 0.0)).groupby("amount_band_id").agg(
        transactions=("actual_fraud", "size"), labelled_frauds=("actual_fraud", "sum"),
        labelled_fraud_value=("fraud_amount", "sum"))
    g["fraud_rate_pct"] = 100 * g["labelled_frauds"] / g["transactions"]
    g["share_of_fraud_value_pct"] = 100 * g["labelled_fraud_value"] / g["labelled_fraud_value"].sum()
    out = dim_amount_band.set_index("amount_band_id").join(g, how="inner").sort_values("sort_order").reset_index()
    out["labelled_fraud_value"] = out["labelled_fraud_value"].round(2)
    return out[["amount_band", "transactions", "labelled_frauds", "fraud_rate_pct", "labelled_fraud_value",
                "share_of_fraud_value_pct"]]


def amount_facts(fact: pd.DataFrame, eda_summary: dict) -> dict:
    """Small vs large frauds: count share and value share (actual labels, whole file). The concentration figure is
    taken from the Phase 3 results, so the app and the EDA report give the same number."""
    frauds = fact.loc[fact["actual_fraud"] == 1, "amount"]
    value = frauds.sum()
    small, large = frauds <= 1.0, frauds > 100.0
    top10 = eda_summary["fraud_value_concentration"]["top_10pct"]
    return {"frauds": len(frauds), "small_share_of_frauds": float(small.mean()),
            "small_share_of_value": float(frauds[small].sum() / value),
            "over_100_share_of_value": float(frauds[large].sum() / value),
            "top10pct_frauds": int(top10["frauds"]), "top10pct_share_of_value": top10["share_of_fraud_value_pct"] / 100}


def segment_table(segments: pd.DataFrame) -> pd.DataFrame:
    """Monitoring segments measured on TRAINING rows only (Phase 3), with robust lift intervals."""
    cols = ["segment", "transactions", "frauds", "fraud_rate_pct", "lift", "lift_robust_low", "lift_robust_high",
            "verdict", "share_of_fraud_value_pct"]
    return segments.sort_values("segment_sort")[cols].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------- the model
METRIC_ORDER = ["pr_auc", "roc_auc", "recall", "precision", "f1", "alerts_per_1000", "value_in_alerts_share"]


def test_metrics_table(model_results: dict, model_metrics: pd.DataFrame) -> pd.DataFrame:
    """Test-window metrics of the deployed model with 95% burst-bootstrap intervals (ranking + 2 per 1,000)."""
    m = model_metrics[(model_metrics["model_code"] == deployed_model(model_results)["model_name"])
                      & (model_metrics["eval_code"] == "test_time")
                      & model_metrics["op_code"].isin(["ranking", "budget_2"])].copy()
    m["order"] = m["metric_code"].map({c: i for i, c in enumerate(METRIC_ORDER)})
    m = m.sort_values("order")
    share = m["metric_code"].isin(["recall", "precision", "value_in_alerts_share"])

    def show(v, is_share, code):
        if pd.isna(v):
            return ""
        return f"{100 * v:.0f}%" if is_share else (f"{v:.1f}" if code == "alerts_per_1000" else f"{v:.3f}")

    return pd.DataFrame({
        "Measure": m["metric"].to_numpy(),
        "Value": [show(v, s, c) for v, s, c in zip(m["value"], share, m["metric_code"])],
        "95% interval": [f"{show(lo, s, c)} - {show(hi, s, c)}" if pd.notna(lo) else ""
                         for lo, hi, s, c in zip(m["ci_low_95"], m["ci_high_95"], share, m["metric_code"])],
    })


def baseline_table(model_results: dict) -> pd.DataFrame:
    """Why accuracy misleads: simple approaches next to the model, on the same test rows."""
    test = model_results["time_split"]
    rows = [("Never alert", test["baselines_test"]["always_legitimate"]),
            ("Amount rule (0 < amount <= 1 or amount > 500)", test["baselines_test"]["rule_amount_le1_or_gt500"]),
            ("The model, 2 alerts per 1,000", test["test"]["operating_points"]["budget_2"])]
    return pd.DataFrame([{"Approach": name, "Alerts per 1,000": round(r["alerts_per_1000"], 1),
                          "Labelled frauds alerted": f"{r['tp']} of {r['actual_frauds']}",
                          "Genuine payments alerted": r["fp"], "Accuracy": f"{100 * r['accuracy']:.2f}%"}
                         for name, r in rows])


def validation_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    """The candidate models on VALIDATION (where the model was chosen), best first."""
    c = comparison.sort_values("rank_sort")
    return pd.DataFrame({
        "Model": c["model_label"].to_numpy(), "Family": c["family"].to_numpy(), "Role": c["role"].to_numpy(),
        "Imbalance handling": c["imbalance"].to_numpy(), "PR-AUC": c["pr_auc"].round(3).to_numpy(),
        "PR-AUC 95% interval": [f"{lo:.3f} - {hi:.3f}" if pd.notna(lo) else "" for lo, hi in zip(c["pr_auc_low"], c["pr_auc_high"])],
        "Chosen": np.where(c["is_chosen"] == 1, "yes", ""),
    })


def budget_explorer(fact: pd.DataFrame, alerts_per_1000: float, part: str = "validation") -> dict:
    """What a review budget would mean on VALIDATION rows - the rows the threshold was chosen on. The score that fills
    the budget is found exactly as in Phase 5 (model_evaluation.threshold_for_budget)."""
    rows = fact[(fact["time_split_part"] == part) & fact["risk_score"].notna()]
    scores, labels = rows["risk_score"].to_numpy(), rows["actual_fraud"].to_numpy()
    threshold = me.threshold_for_budget(scores, alerts_per_1000)
    alerted = scores >= threshold
    alerts, caught, frauds = int(alerted.sum()), int((alerted & (labels == 1)).sum()), int(labels.sum())
    return {"part": part, "rows": len(rows), "frauds": frauds, "threshold": float(threshold), "alerts": alerts,
            "alerts_per_1000": 1000 * alerts / len(rows), "caught": caught, "genuine_alerted": alerts - caught,
            "recall": caught / frauds if frauds else None, "precision": caught / alerts if alerts else None}


# ---------------------------------------------------------------------------------------------- risk & operations
def band_table(risk_results: dict, dim_risk_band: pd.DataFrame, part: str = "test") -> pd.DataFrame:
    """Risk bands in one part: cut-offs chosen on validation, what each band held (actual labels)."""
    dims = dim_risk_band.set_index("risk_band")
    out = []
    for b in risk_results[part]["bands"]:
        d = dims.loc[b["band"]]
        cut = d["score_lower_bound_validation"]
        out.append({"Band": b["band"],
                    "Validation cut-off": f"score >= {cut:.4f}" if pd.notna(cut) else "below the Medium cut-off",
                    "Action": d["action"], "Transactions": b["rows"], "Labelled frauds": b["actual_frauds"],
                    "Share of labelled frauds": f"{100 * b['share_of_part_frauds']:.1f}%",
                    "Labelled fraud value": round(b["value_fraud_value"], 2), "Genuine payments": b["genuine_payments"],
                    "Lift vs average": f"{b['lift']:.1f}x" if b["lift"] < 10 else f"{b['lift']:.0f}x"})
    return pd.DataFrame(out)


def exposure_table(risk_results: dict, budget_per_1000: float = 2.0) -> pd.DataFrame:
    """Share of the test window's labelled fraud value each action could reach (gross; never added together)."""
    s = next(x for x in risk_results["test"]["scenarios"] if x["budget_per_1000"] == budget_per_1000)
    rows = [{"Action": "A. Hold the alerted payment in real time", "Review time (minutes)": "-",
             "Share of labelled fraud value": f"{100 * s['hold']['share']:.0f}%",
             "Genuine payments affected": s["genuine_held"]}]
    for minutes in sorted(s["review_after_latency"], key=int):
        r = s["review_after_latency"][minutes]
        rows.append({"Action": "B. Review after the payment (stops later attempts of the same attack)",
                     "Review time (minutes)": str(int(minutes)), "Share of labelled fraud value": f"{100 * r['share']:.0f}%",
                     "Genuine payments affected": "-"})
    return pd.DataFrame(rows)


def queue_table(queue: pd.DataFrame) -> pd.DataFrame:
    """The alert-queue replay at the main capacity (15 reviews per hour): the policy is chosen on validation."""
    q = queue[queue["is_primary_capacity"] == 1].copy()
    q["part_order"] = q["part"].map({"validation": 0, "test": 1})
    q = q.sort_values(["part_order", "policy_sort"])
    return pd.DataFrame({
        "Part": q["part"].to_numpy(), "Policy": q["policy"].to_numpy(),
        "Chosen (on validation)": np.where(q["is_chosen_policy"] == 1, "yes", ""),
        "Fraud reviews done within 30 min": q["frauds_reviewed_within_30_min"].to_numpy(),
        "Longest wait (min)": q["longest_wait_minutes"].round(0).astype(int).to_numpy(),
        "Alerts still waiting at the start": q["carried_over_at_window_start"].to_numpy(),
    })


# ---------------------------------------------------------------------------------------------------------- scoring
def score_upload(transactions: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, list[str]]:
    """Score an uploaded table with the saved model and the Phase 6 bands (src.predict). A Class column, if present,
    is NOT used: it is copied next to the result under its own name, for comparison only."""
    notes = []
    out = predict.score(transactions, bundle)
    if "Class" in transactions.columns:
        out["actual_label_evaluation_only"] = transactions["Class"].map({1: "fraud", 0: "legitimate"})
        notes.append("The input has a Class column (the actual label). It was NOT used for scoring; it is shown in "
                     "actual_label_evaluation_only for comparison only.")
    if "in_training_period" in out.columns and out["in_training_period"].any():
        notes.append(f"{int(out['in_training_period'].sum())} rows fall in the period the model was trained on, so "
                     "their scores are not honest out-of-sample scores.")
    return out, notes


def sample_input(processed: pd.DataFrame, rows: int = 8) -> pd.DataFrame:
    """A small input file to try the scoring page: test-window rows (half labelled frauds, see predict.demo_rows)
    with only the columns a new transaction would have - the label is removed."""
    picked = predict.demo_rows(processed, rows=rows)
    keep = [c for c in ["transaction_id", "Time", *[f"V{i}" for i in range(1, 29)], "Amount"] if c in picked.columns]
    return picked[keep].reset_index(drop=True)
