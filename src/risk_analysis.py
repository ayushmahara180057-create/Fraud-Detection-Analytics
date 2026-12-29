"""
Phase 6 - financial risk analysis on top of the saved Phase 5 model.

Run from the project root (about 2 minutes):

    python -m src.risk_analysis                          # the pre-registered configuration
    python -m src.risk_analysis --high 3 --medium 12     # a what-if run -> reports/custom/..., never the main outputs

Writes (main run only):
    reports/risk_analysis.md             risk bands, exposure, operations, explanations, monitoring, limitations
    reports/business_insights.md         the brief's five business questions, answered from computed numbers
    reports/risk_results.json            every number
    reports/risk_alert_queue_test.csv    the test-window alert queue with explanations (historical label kept separate)
    data/processed/risk_thresholds.csv   band and scenario cut-offs, loaded into the database by src/database.py
    reports/figures/06_*.png

Rules carried over from Phase 5 (decided before any Phase 6 number was computed)
--------------------------------------------------------------------------------
* Cut-offs, bands and every choice come from VALIDATION rows; TEST rows are only reported ("what happened after the choice").
* Only the ORDER of the risk score is used. It is never multiplied by an amount or added up (not as money, not as an
  expected number of frauds). Money enters only through actual (labelled) amounts.
* An alert is a prediction sent to review - never "fraud". Fraud values are LABELLED values, gross (before recoveries).
* Every model-based figure covers only the rows the model scored out-of-sample (validation + test), and the test window is
  one 7.7-hour stretch of day 2 without night hours. That is said wherever such figures appear.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src import model_evaluation as me
from src.data_loader import load_processed_data
from src.fraud_detection import (MODEL_PATH, PREDICTIONS_PATH, RESULTS_PATH as MODEL_RESULTS_PATH, file_md5, load_model,
                                 risk_scores)
from src.feature_engineering import feature_frame

TARGET = config.TARGET_COLUMN
RS = config.RANDOM_STATE

RISK_RESULTS_PATH = config.REPORTS_DIR / "risk_results.json"
RISK_REPORT_PATH = config.REPORTS_DIR / "risk_analysis.md"
INSIGHTS_PATH = config.REPORTS_DIR / "business_insights.md"
QUEUE_PATH = config.REPORTS_DIR / "risk_alert_queue_test.csv"
THRESHOLDS_PATH = config.PROCESSED_DIR / "risk_thresholds.csv"
CUSTOM_DIR = config.REPORTS_DIR / "custom"

SPLIT_DF = {"split_time": "time_split", "split_random": "split"}     # database name -> processed-data column
BAND_ORDER = ("High", "Medium", "Low")
SCENARIO_BUDGETS = (1, 2, 5, 10, 20)        # alerts per 1,000 transactions
LATENCIES_MIN = (0, 5, 15, 30, 60)          # minutes between an alert and the end of its manual review
CAPACITIES_PER_HOUR = (10, 15, 20, 30)      # reviews an analyst team completes per hour (assumptions)
PRIMARY_CAPACITY = 15
REVIEW_WINDOWS_MIN = (30, 60)
POLICIES = ("fifo", "score_first", "amount_first")
POLICY_NAMES = {"fifo": "first come, first served", "score_first": "highest risk score first",
                "amount_first": "largest amount first"}
DEFAULT_POLICY = "fifo"
POLICY_MIN_EXTRA_FRAUDS = 3                 # a policy replaces FIFO only with >= 3 more frauds reviewed within 30 minutes ...
MIN_FRAUDS_VERDICT = 5                      # ... same minimum as Phase 3 for any "elevated" verdict
STEP_MIN_EXTRA_FRAUDS = 3                   # a budget step adding this many extra frauds or fewer is "not distinguishable".
                                            # Disclosure: fixed in Phase 6, AFTER Phase 5's validation table (steps +2, +3, +1,
                                            # +1) was visible; the report says that the +3 step sits exactly on it.
TARGET_P95_MINUTES = 30                     # capacity "needed" = the smallest replayed capacity with p95 time-to-review <= this
MIN_BURSTS_BOOTSTRAP = 5                    # fewer bursts -> exact Poisson interval on the count instead
N_BOOT = 2000
PSI_EPS = 1e-4
PSI_NULL_DRAWS = 200
CONTROL_LEVEL = 0.99


@dataclass(frozen=True)
class RiskConfig:
    """Risk threshold configuration: the band cut-offs as alert budgets (alerts per 1,000 transactions), turned into
    score cut-offs on VALIDATION scores."""
    high_per_1000: float = 2.0
    medium_per_1000: float = 10.0

    def __post_init__(self):
        # store floats, so --high 2 and the default 2.0 are the same configuration with the same fingerprint
        object.__setattr__(self, "high_per_1000", float(self.high_per_1000))
        object.__setattr__(self, "medium_per_1000", float(self.medium_per_1000))
        if not 0 < self.high_per_1000 < self.medium_per_1000 < 1000:
            raise ValueError("Need 0 < high budget < medium budget < 1000 alerts per 1,000 transactions.")

    @property
    def is_default(self) -> bool:
        return self == RiskConfig()

    @property
    def fingerprint(self) -> str:
        payload = {**asdict(self), "scenarios": SCENARIO_BUDGETS, "latencies": LATENCIES_MIN, "capacities": CAPACITIES_PER_HOUR,
                   "primary_capacity": PRIMARY_CAPACITY, "policies": POLICIES, "policy_rule": POLICY_MIN_EXTRA_FRAUDS,
                   "min_frauds": MIN_FRAUDS_VERDICT, "step_rule": STEP_MIN_EXTRA_FRAUDS, "n_boot": N_BOOT, "seed": RS}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------
def load_inputs(df: pd.DataFrame | None = None, predictions: pd.DataFrame | None = None, bundle: dict | None = None,
                model_results: dict | None = None) -> dict:
    """The processed data, the saved model, its out-of-sample predictions and the Phase 5 results - checked to belong together."""
    df = load_processed_data() if df is None else df
    bundle = load_model() if bundle is None else bundle
    predictions = pd.read_csv(PREDICTIONS_PATH) if predictions is None else predictions
    model_results = json.loads(Path(MODEL_RESULTS_PATH).read_text(encoding="utf-8")) if model_results is None else model_results
    if model_results["deployed"]["model_name"] != bundle["model_name"]:
        raise ValueError("model_results.json and the saved model describe different models - re-run python -m src.fraud_detection")
    return {"df": df, "bundle": bundle, "predictions": predictions, "model_results": model_results}


def scored_rows(df: pd.DataFrame, predictions: pd.DataFrame, model_name: str, split_column: str) -> pd.DataFrame:
    """One model's out-of-sample rows joined to the transactions, with a check that `part` matches the split."""
    mine = predictions[(predictions["model_name"] == model_name) & (predictions["split_column"] == split_column)]
    if mine.empty:
        raise ValueError(f"No predictions for {model_name} / {split_column}.")
    rows = mine.merge(df, on="transaction_id", how="left", validate="one_to_one")
    if rows["Time"].isna().any():
        raise ValueError("Some predictions refer to transactions that are not in the processed data.")
    if not (rows["part"] == rows[SPLIT_DF[split_column]]).all():
        raise ValueError("The 'part' of some predictions does not match the split column - predictions and data disagree.")
    return rows.sort_values(["Time", "transaction_id"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Threshold configuration and bands (validation only)
# ---------------------------------------------------------------------------
def thresholds_from_validation(val_scores: np.ndarray, budgets) -> dict[float, float]:
    """Score cut-off for each alert budget, from validation scores only (no labels)."""
    return {b: me.threshold_for_budget(val_scores, b) for b in budgets}


def assign_bands(scores, high_cut: float, medium_cut: float) -> np.ndarray:
    """High = score >= high cut-off; Medium = medium cut-off <= score < high cut-off; Low = the rest."""
    s = np.asarray(scores, dtype=float)
    if not medium_cut < high_cut:
        raise ValueError("The medium cut-off must be below the high cut-off.")
    return np.where(s >= high_cut, "High", np.where(s >= medium_cut, "Medium", "Low"))


def threshold_table(val_scores_by_model: dict, cfg: RiskConfig) -> pd.DataFrame:
    """The rows of the database table risk_thresholds, for every (model, split) - bands and scenarios, all on validation."""
    rows = []
    for (model_name, split_column), s in val_scores_by_model.items():
        for kind, budgets in (("band", (cfg.high_per_1000, cfg.medium_per_1000)), ("scenario", SCENARIO_BUDGETS)):
            for budget, t in thresholds_from_validation(s, budgets).items():
                if not 0 <= t <= 1:
                    raise ValueError(f"Cut-off for {budget} per 1,000 is outside [0, 1]: too many tied top scores.")
                rows.append({"model_name": model_name, "split_column": split_column, "kind": kind,
                             "budget_per_1000": float(budget), "cut_off": float(t), "chosen_on": "validation",
                             "validation_rows": int(len(s)), "validation_alerts": int((s >= t).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Small statistics helpers
# ---------------------------------------------------------------------------
def garwood_interval(k: int, level: float = 0.95) -> tuple[float, float]:
    """Exact Poisson interval for a count k (works for small counts where the bootstrap does not)."""
    a = 1 - level
    low = 0.0 if k == 0 else stats.chi2.ppf(a / 2, 2 * k) / 2
    high = stats.chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return float(low), float(high)


def value_share_detail(amounts: np.ndarray, in_group: np.ndarray, is_fraud: np.ndarray, bursts: np.ndarray) -> dict:
    """Share of the labelled fraud value that falls in a group, how much one transaction or one burst decides it."""
    fraud_amounts = amounts[is_fraud]
    total = float(fraud_amounts.sum())
    caught = is_fraud & in_group
    value = float(amounts[caught].sum())
    out = {"fraud_value": value, "frauds": int(caught.sum()), "share": value / total if total else None,
           "largest_fraud": float(amounts[caught].max()) if caught.any() else None}
    if caught.any() and total:
        largest = amounts[caught].max()
        out["share_without_largest"] = (value - largest) / (total - largest) if total > largest else None
    shares = []
    for b in np.unique(bursts[is_fraud]):
        keep = ~(is_fraud & (bursts == b))
        t = float(amounts[is_fraud & keep].sum())
        if t:
            shares.append(float(amounts[caught & keep].sum()) / t)
    out["leave_one_burst_out"] = [min(shares), max(shares)] if shares else None
    return out


def _windows_max(times: np.ndarray, width_seconds: float) -> int:
    """Most events in any sliding window of the given width."""
    t = np.sort(np.asarray(times, dtype=float))
    if t.size == 0:
        return 0
    right = np.searchsorted(t, t + width_seconds, side="left")
    return int((right - np.arange(t.size)).max())


# ---------------------------------------------------------------------------
# 4. Band profile, exposure and actions
# ---------------------------------------------------------------------------
def part_scope(rows: pd.DataFrame, bursts: pd.Series) -> dict:
    y = rows[TARGET].to_numpy()
    hours = rows["Time"].to_numpy(dtype=float) / 3600
    return {"rows": int(len(rows)), **me.burst_summary(y, bursts.loc[rows["row_index"]].to_numpy()),
            "fraud_value": float(rows.loc[y == 1, "Amount"].sum()), "first_hour": float(hours.min()),
            "last_hour": float(hours.max()), "window_hours": float(hours.max() - hours.min()),
            "night_rows": int(((np.floor(hours) % 24) < 6).sum())}


def band_profile(rows: pd.DataFrame, bands: np.ndarray, bursts: np.ndarray, cfg: RiskConfig, n_boot: int) -> list[dict]:
    """Per band: size, labelled frauds, fraud rate with an honest interval, lift, verdict, value - for ONE part."""
    y = rows[TARGET].to_numpy()
    amounts = rows["Amount"].to_numpy(dtype=float)
    n, part_rate = len(rows), y.mean()
    hours = max(float(rows["Time"].max() - rows["Time"].min()) / 3600, 1e-9)
    budgets = {"High": cfg.high_per_1000, "Medium": cfg.medium_per_1000 - cfg.high_per_1000, "Low": None}
    plan = me.BurstBootstrap(y, bursts, n_boot=n_boot, seed=RS + 6)
    out = []
    for band in BAND_ORDER:
        mask = bands == band
        k, m = int((y[mask] == 1).sum()), int(mask.sum())
        band_bursts = len(np.unique(bursts[mask & (y == 1)]))
        rate = k / m if m else None
        if k and band_bursts >= MIN_BURSTS_BOOTSTRAP:
            draws = []
            for b in range(plan.n_boot):
                w = plan.counts(b)
                rows_w, frauds_w, all_w = (w * mask).sum(), (w * mask * y).sum(), (w * y).sum() / w.sum()
                draws.append((frauds_w / rows_w) / all_w if rows_w and all_w else np.nan)
            lift_low, lift_high = me.percentile_interval(draws)
            method = f"burst bootstrap ({band_bursts} bursts)"
        else:
            low, high = garwood_interval(k)
            lift_low, lift_high = (low / m / part_rate, high / m / part_rate) if m and part_rate else (None, None)
            method = f"exact Poisson on {k} frauds ({band_bursts} bursts)"
        verdict = ("elevated" if k >= MIN_FRAUDS_VERDICT and lift_low is not None and lift_low > 1 else
                   "lower than average" if k >= MIN_FRAUDS_VERDICT and lift_high is not None and lift_high < 1 else
                   "not evidenced")
        legit = mask & (y == 0)
        out.append({
            "band": band, "rows": m, "share_of_rows": m / n, "per_1000": 1000 * m / n, "budget_per_1000": budgets[band],
            "actual_frauds": k, "fraud_bursts": band_bursts, "fraud_rate": rate,
            "lift": (rate / part_rate) if rate is not None and part_rate else None, "lift_low": lift_low, "lift_high": lift_high,
            "interval_method": method, "verdict": verdict, "share_of_part_frauds": k / y.sum() if y.sum() else None,
            **{f"value_{k_}": v for k_, v in value_share_detail(amounts, mask, y == 1, bursts).items()},
            "transaction_value": float(amounts[mask].sum()), "genuine_payments": int(legit.sum()),
            "genuine_value": float(amounts[legit].sum()), "per_hour": m / hours,
            "genuine_per_hour": int(legit.sum()) / hours,
            "genuine_per_fraud": (int(legit.sum()) / k) if k else None,
            "peak_60_min": _windows_max(rows.loc[mask, "Time"].to_numpy(), 3600),
            "peak_10_min": _windows_max(rows.loc[mask, "Time"].to_numpy(), 600)})
    return out


def burst_timing(rows: pd.DataFrame, alert: np.ndarray, bursts: np.ndarray) -> dict:
    """Per fraud burst in these rows: minutes from its first fraud to its first alert."""
    y = rows[TARGET].to_numpy()
    t = rows["Time"].to_numpy(dtype=float)
    delays, never = [], 0
    for b in np.unique(bursts[y == 1]):
        members = (bursts == b) & (y == 1)
        alerted = members & alert
        if alerted.any():
            delays.append((t[alerted].min() - t[members].min()) / 60)
        else:
            never += 1
    return {"bursts": int(len(np.unique(bursts[y == 1]))), "bursts_alerted": len(delays), "bursts_never_alerted": never,
            "median_minutes_to_first_alert": float(np.median(delays)) if delays else None,
            "worst_minutes_to_first_alert": float(np.max(delays)) if delays else None,
            "minutes_to_first_alert": [float(d) for d in delays]}


def contained_after(rows: pd.DataFrame, start_times: dict, bursts: np.ndarray) -> np.ndarray:
    """Frauds that arrive AFTER their burst's first action time (review end / hold) - what stopping the attack at that moment
    could prevent, IF a burst is one attacker (an assumption: bursts are time clusters, not cards)."""
    y = rows[TARGET].to_numpy()
    t = rows["Time"].to_numpy(dtype=float)
    out = np.zeros(len(rows), dtype=bool)
    for b, start in start_times.items():
        out |= (bursts == b) & (y == 1) & (t > start)
    return out


def scenarios(rows: pd.DataFrame, scores: np.ndarray, cuts: dict, bursts: np.ndarray) -> list[dict]:
    """For each pre-declared alert budget (cut-off from validation): what alerting would have touched in these rows."""
    y = rows[TARGET].to_numpy()
    amounts = rows["Amount"].to_numpy(dtype=float)
    t = rows["Time"].to_numpy(dtype=float)
    n = len(rows)
    out = []
    for budget, cut in cuts.items():
        alert = scores >= cut
        fraud = y == 1
        held = value_share_detail(amounts, alert, fraud, bursts)
        not_alerted = fraud & ~alert
        first_alert = {b: t[(bursts == b) & alert & fraud].min() for b in np.unique(bursts[fraud & alert])}
        review, after = {}, {}
        for latency in LATENCIES_MIN:
            stopped = contained_after(rows, {b: s + 60 * latency for b, s in first_alert.items()}, bursts)
            after[latency] = stopped
            detail = value_share_detail(amounts, stopped, fraud, bursts)
            review[str(latency)] = {
                "frauds": int(stopped.sum()), "fraud_value": float(amounts[stopped].sum()),
                "share": float(amounts[stopped].sum() / amounts[fraud].sum()) if fraud.any() else None,
                "share_without_largest": detail.get("share_without_largest"), "leave_one_burst_out": detail.get("leave_one_burst_out"),
                # later attempts the model ALSO alerted vs ones it did not (those need the attacker to be identified)
                "alerted_frauds": int((stopped & alert).sum()), "alerted_value": float(amounts[stopped & alert].sum()),
                "not_alerted_frauds": int((stopped & ~alert).sum()), "not_alerted_value": float(amounts[stopped & ~alert].sum())}
        # which attack drives the change between a 5- and a 15-minute review?
        drop = {}
        if 5 in after and 15 in after:
            lost = after[5] & ~after[15]
            by_burst = pd.Series(amounts[lost]).groupby(bursts[lost]).sum() if lost.any() else pd.Series(dtype=float)
            drop = {"value": float(amounts[lost].sum()),
                    "largest_burst": int(by_burst.idxmax()) if len(by_burst) else None,
                    "largest_burst_share": float(by_burst.max() / by_burst.sum()) if len(by_burst) and by_burst.sum() else None}
        durations = [(t[(bursts == b) & fraud].max() - t[(bursts == b) & fraud].min()) / 60 for b in np.unique(bursts[fraud])]
        out.append({"budget_per_1000": float(budget), "cut_off": float(cut), "alerts": int(alert.sum()),
                    "alerts_per_1000": 1000 * alert.sum() / n, "frauds_alerted": int((alert & fraud).sum()),
                    "hold": held, "genuine_held": int((alert & ~fraud).sum()), "genuine_held_value": float(amounts[alert & ~fraud].sum()),
                    "not_alerted_frauds": int(not_alerted.sum()), "not_alerted_value": float(amounts[not_alerted].sum()),
                    "largest_not_alerted": float(amounts[not_alerted].max()) if not_alerted.any() else None,
                    "review_after_latency": review, "drop_5_to_15_minutes": drop,
                    "longest_burst_minutes": float(max(durations)) if durations else None,
                    "burst_timing": burst_timing(rows, alert, bursts)})
    return out


# ---------------------------------------------------------------------------
# 5. Queue replay: alerts arrive over time, analysts review a fixed number per hour
# ---------------------------------------------------------------------------
def replay_queue(arrival: np.ndarray, scores: np.ndarray, amounts: np.ndarray, ids: np.ndarray, capacity_per_hour: float,
                 policy: str) -> tuple[np.ndarray, int]:
    """Review start time for every alert, and the largest backlog. One review takes 3600 / capacity seconds; when the
    reviewer is free, the next alert is picked among those that have ALREADY arrived, by the policy:
    fifo (earliest first), score_first (highest risk score), amount_first (largest amount). Ties: arrival, then id."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    n = len(arrival)
    order = np.lexsort((ids, arrival))
    service = 3600.0 / capacity_per_hour
    start = np.full(n, np.nan)
    pending: list[int] = []
    nxt, clock, max_backlog = 0, -np.inf, 0
    keys = {"fifo": lambda i: (arrival[i], ids[i]), "score_first": lambda i: (-scores[i], arrival[i], ids[i]),
            "amount_first": lambda i: (-amounts[i], arrival[i], ids[i])}[policy]
    while nxt < n or pending:
        if not pending:
            clock = max(clock, arrival[order[nxt]])
        while nxt < n and arrival[order[nxt]] <= clock:
            pending.append(order[nxt])
            nxt += 1
        max_backlog = max(max_backlog, len(pending))
        pick = min(pending, key=keys)
        pending.remove(pick)
        start[pick] = clock
        clock += service
    return start, max_backlog


def queue_metrics(rows: pd.DataFrame, alert: np.ndarray, scores: np.ndarray, bursts: np.ndarray,
                  capacity: float, policy: str, report_rows: np.ndarray | None = None) -> dict:
    """Replay every alert in `rows`, then report on the alerts in `report_rows` only (default: all). Reporting on a subset of
    a longer timeline lets earlier alerts still waiting in the queue delay the reported ones, as they would in practice."""
    y = rows[TARGET].to_numpy()
    amounts = rows["Amount"].to_numpy(dtype=float)
    t = rows["Time"].to_numpy(dtype=float)
    report_rows = np.ones(len(rows), dtype=bool) if report_rows is None else np.asarray(report_rows, dtype=bool)
    idx = np.flatnonzero(alert)
    start, _ = replay_queue(t[idx], scores[idx], amounts[idx], rows["transaction_id"].to_numpy()[idx], capacity, policy)
    done = start + 3600.0 / capacity                     # a review counts when it is FINISHED (conservative)
    wait = (done - t[idx]) / 60                          # minutes from the alert to the end of its review
    rep = report_rows[idx]
    fraud = (y[idx] == 1) & rep
    window_start = t[report_rows].min() if report_rows.any() else -np.inf
    window_end = t[report_rows].max() if report_rows.any() else np.inf
    w = wait[rep]
    # backlog: alerts that have arrived but whose review has not started, at each reported arrival
    arrivals = t[idx][rep]
    backlog = int(max((((t[idx] <= a) & (start > a)).sum() for a in arrivals), default=0))
    out = {"capacity_per_hour": capacity, "policy": policy, "alerts": int(rep.sum()),
           "median_wait_minutes": float(np.median(w)) if w.size else None,
           "p95_wait_minutes": float(np.percentile(w, 95)) if w.size else None,
           "max_wait_minutes": float(w.max()) if w.size else None, "max_backlog": backlog,
           "carried_over_backlog": int(((~rep) & (t[idx] < window_start) & (start >= window_start)).sum()),
           "not_reviewed_by_end_of_data": int((rep & (start > window_end)).sum())}
    for window in REVIEW_WINDOWS_MIN:
        quick = fraud & (wait <= window)
        out[f"frauds_reviewed_within_{window}"] = int(quick.sum())
        out[f"fraud_value_reviewed_within_{window}"] = float(amounts[idx][quick].sum())
        out[f"bursts_reviewed_within_{window}"] = int(len(np.unique(bursts[idx][quick])))
    # value contained if the first REVIEW of a burst stops the rest of that attack (assumption)
    first_review = {}
    for j, i in enumerate(idx):
        if y[i] == 1:
            b = bursts[i]
            first_review[b] = min(first_review.get(b, np.inf), done[j])
    stopped = contained_after(rows, first_review, bursts) & report_rows
    out["fraud_value_after_first_review"] = float(amounts[stopped].sum())
    out["frauds_after_first_review"] = int(stopped.sum())
    return out


def choose_policy(validation_rows_at_primary: dict) -> tuple[str, str]:
    """The pre-registered rule, on VALIDATION metrics at the primary capacity: a policy replaces FIFO only if it finishes at
    least POLICY_MIN_EXTRA_FRAUDS more fraud reviews within 30 minutes AND reaches no fewer bursts; the largest gain wins."""
    val = validation_rows_at_primary
    base = val[DEFAULT_POLICY]
    chosen = DEFAULT_POLICY
    reason = f"no policy beat '{POLICY_NAMES[DEFAULT_POLICY]}' by the pre-declared margin on validation"
    for p in POLICIES:
        if p == DEFAULT_POLICY:
            continue
        extra = val[p]["frauds_reviewed_within_30"] - base["frauds_reviewed_within_30"]
        if extra >= POLICY_MIN_EXTRA_FRAUDS and val[p]["bursts_reviewed_within_30"] >= base["bursts_reviewed_within_30"]:
            if chosen == DEFAULT_POLICY or extra > val[chosen]["frauds_reviewed_within_30"] - base["frauds_reviewed_within_30"]:
                chosen, reason = p, (f"'{POLICY_NAMES[p]}' finished {extra} more fraud reviews within 30 minutes than "
                                     f"'{POLICY_NAMES[DEFAULT_POLICY]}' on validation at {PRIMARY_CAPACITY} reviews per hour, "
                                     "reaching no fewer bursts")
    return chosen, reason


def capacity_needed(table: list[dict], policy: str, target_minutes: float = TARGET_P95_MINUTES) -> float | None:
    """The smallest replayed capacity whose 95th-percentile time to review end is within the target."""
    ok = [r["capacity_per_hour"] for r in table if r["policy"] == policy and r["p95_wait_minutes"] is not None
          and r["p95_wait_minutes"] <= target_minutes]
    return min(ok) if ok else None


def queue_study(parts: dict, alert_by_part: dict, scores_by_part: dict, bursts_by_part: dict) -> dict:
    """Validation: replayed on its own, and the policy is CHOSEN there (no later alert can influence it).
    Test: replayed as one continuous timeline after validation, so alerts still waiting when the test window opens delay it
    (reported only)."""
    val, test = parts["validation"], parts["test"]
    table = {"validation": [queue_metrics(val, alert_by_part["validation"], scores_by_part["validation"],
                                         bursts_by_part["validation"], c, p) for c in CAPACITIES_PER_HOUR for p in POLICIES]}
    both = pd.concat([val, test], ignore_index=True)
    alert_both = np.r_[alert_by_part["validation"], alert_by_part["test"]]
    scores_both = np.r_[scores_by_part["validation"], scores_by_part["test"]]
    bursts_both = np.r_[bursts_by_part["validation"], bursts_by_part["test"]]
    is_test = np.r_[np.zeros(len(val), dtype=bool), np.ones(len(test), dtype=bool)]
    table["test"] = [queue_metrics(both, alert_both, scores_both, bursts_both, c, p, report_rows=is_test)
                     for c in CAPACITIES_PER_HOUR for p in POLICIES]
    chosen, reason = choose_policy({r["policy"]: r for r in table["validation"] if r["capacity_per_hour"] == PRIMARY_CAPACITY})
    return {"table": table, "chosen_policy": chosen, "reason": reason, "primary_capacity": PRIMARY_CAPACITY,
            "capacity_needed_validation": capacity_needed(table["validation"], chosen),
            "capacity_needed_validation_by_policy": {p: capacity_needed(table["validation"], p) for p in POLICIES},
            "test_replay": "continuous after validation (alerts still waiting at the start of the test window carry over)"}


# ---------------------------------------------------------------------------
# 6. Explanations: centred TreeSHAP contributions (or exact linear ones), grouped
# ---------------------------------------------------------------------------
def raw_contributions(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Per-feature contributions on the model's internal scale (margin) that add up to the margin, plus the margin.
    XGBoost: built-in TreeSHAP (pred_contribs). Logistic Regression: coefficient x standardised value. Otherwise None."""
    prepare = getattr(model, "named_steps", {}).get("prepare")
    final = getattr(model, "named_steps", {}).get("model")
    if prepare is None or final is None:
        return None
    names = list(prepare.get_feature_names_out())
    Z = prepare.transform(X)
    if hasattr(final, "get_booster"):
        import xgboost as xgb
        dm = xgb.DMatrix(np.asarray(Z, dtype=float), feature_names=names)
        booster = final.get_booster()
        contrib = booster.predict(dm, pred_contribs=True).astype(float)
        return contrib[:, :-1], contrib.sum(axis=1), names
    if hasattr(final, "coef_"):
        contrib = np.asarray(Z, dtype=float) * final.coef_[0]
        return contrib, contrib.sum(axis=1) + float(final.intercept_[0]), names
    return None


def model_margin(model, X: pd.DataFrame) -> np.ndarray:
    """The model's OWN margin (log-odds of its raw output), computed independently of the contributions."""
    p = np.clip(risk_scores(model, X), 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def explain(model, val_rows: pd.DataFrame, target_rows: pd.DataFrame, block: list[str]) -> dict | None:
    """Explanations measured against a TYPICAL validation transaction: each feature's contribution minus its average over
    all validation rows. Then the contributions add up to (this margin - the average validation margin), so an alert's
    explanation says what lifted it above an ordinary transaction."""
    Xv, Xt = feature_frame(val_rows), feature_frame(target_rows)
    base = raw_contributions(model, Xv)
    if base is None:
        return None
    contrib_v, margin_v, names = base
    if len(Xt):
        contrib_t, margin_t, _ = raw_contributions(model, Xt)
    else:                                            # no alerts to explain (possible on small data)
        contrib_t, margin_t = np.empty((0, len(names))), np.empty(0)
    reference = contrib_v.mean(axis=0)
    ref_margin = float(margin_v.mean())
    centred_t = contrib_t - reference
    centred_v = contrib_v - reference
    block = [b for b in block if b in names and b != "Amount"]     # Amount is always shown on its own, never twice
    idx = {n: i for i, n in enumerate(names)}
    in_block = np.array([n in block for n in names])
    amount_i = idx.get("Amount")
    other = ~in_block
    if amount_i is not None:
        other[amount_i] = False
    raw_vals = Xt.to_numpy(dtype=float)
    val_sorted = {n: np.sort(Xv[n].to_numpy(dtype=float)) for n in names}
    per_row = []
    for r in range(len(target_rows)):
        c = centred_t[r]
        top = np.argsort(-np.abs(c))[:3]
        per_row.append({
            "net": float(margin_t[r] - ref_margin), "block": float(c[in_block].sum()),
            "amount": float(c[amount_i]) if amount_i is not None else 0.0, "other": float(c[other].sum()),
            "top": [{"feature": names[i], "contribution": float(c[i]), "raw_value": float(raw_vals[r, i]),
                     "validation_percentile": float(100 * np.searchsorted(val_sorted[names[i]], raw_vals[r, i], side="right")
                                                    / len(val_sorted[names[i]]))} for i in top],
            "top3_share_of_total": float(np.abs(c[top]).sum() / np.abs(c).sum()) if np.abs(c).sum() else None})
    alerts_v = val_rows["band"].to_numpy() == "High"
    def ranking(matrix):
        mean_abs = np.abs(matrix).mean(axis=0)
        order = np.argsort(-mean_abs)[:10]
        return [{"feature": names[i], "mean_abs_contribution": float(mean_abs[i])} for i in order]
    # Check against the MODEL, not just the algebra: the contributions' margin must equal the model's own margin, and the
    # reference + net push must give back the stored risk score of each explained row.
    sample = Xv.head(5000)
    check_margin = float(np.abs(raw_contributions(model, sample)[1] - model_margin(model, sample)).max())
    if len(Xt) and "risk_score" in target_rows.columns:
        rebuilt = 1 / (1 + np.exp(-(ref_margin + (margin_t - ref_margin))))
        check_score = float(np.abs(rebuilt - target_rows["risk_score"].to_numpy(dtype=float)).max())
    else:
        check_score = 0.0
    return {"reference_margin": ref_margin, "reference_score": float(1 / (1 + np.exp(-ref_margin))),
            "median_validation_score": float(np.median(val_rows["risk_score"])) if "risk_score" in val_rows else None,
            "mean_validation_score": float(np.mean(val_rows["risk_score"])) if "risk_score" in val_rows else None,
            "block": block, "per_row": per_row,
            "max_additivity_error": float(np.abs(centred_t.sum(axis=1) - (margin_t - ref_margin)).max()) if len(margin_t) else 0.0,
            "max_margin_error_vs_model": check_margin, "max_score_error_vs_stored": check_score,
            "global_all_validation": ranking(centred_v), "global_validation_alerts": ranking(centred_v[alerts_v]) if alerts_v.any() else [],
            "units": "points on the model's internal scale (margin = log-odds of the raw model output; no calibration was "
                     "applied) - not probability"}


# ---------------------------------------------------------------------------
# 7. Monitoring
# ---------------------------------------------------------------------------
def psi(reference: np.ndarray, current: np.ndarray, edges: np.ndarray) -> float:
    """Population Stability Index of `current` against `reference` on fixed bin edges (epsilon-smoothed)."""
    r = np.histogram(reference, bins=edges)[0] / max(len(reference), 1)
    c = np.histogram(current, bins=edges)[0] / max(len(current), 1)
    r, c = np.maximum(r, PSI_EPS), np.maximum(c, PSI_EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def score_bin_edges(val_scores: np.ndarray, cuts: dict) -> np.ndarray:
    """Frozen on validation: deciles of the scores below the loosest scenario cut-off, then every scenario cut-off, so the
    decision region (where alerts happen) has bins of its own instead of hiding inside the top decile."""
    loosest = min(cuts.values())
    low = val_scores[val_scores < loosest]
    deciles = np.quantile(low, np.linspace(0.1, 0.9, 9)) if low.size else np.array([])
    edges = np.unique(np.r_[0.0, deciles, sorted(cuts.values()), 1.0 + 1e-12])
    return edges


def alert_rate_control(rows: pd.DataFrame, bands: np.ndarray, cfg: RiskConfig) -> dict:
    """Label-free daily/hourly monitor: alerts per elapsed hour against what the budget predicts, with Poisson limits."""
    hours = np.floor(rows["Time"].to_numpy(dtype=float) / 3600).astype(int)
    out = {}
    for band, budget in (("High", cfg.high_per_1000), ("Medium", cfg.medium_per_1000 - cfg.high_per_1000)):
        table = []
        for h in np.unique(hours):
            in_h = hours == h
            n = int(in_h.sum())
            expected = budget * n / 1000
            lo = int(stats.poisson.ppf((1 - CONTROL_LEVEL) / 2, expected))
            hi = int(stats.poisson.ppf(1 - (1 - CONTROL_LEVEL) / 2, expected))
            a = int((bands[in_h] == band).sum())
            table.append({"elapsed_hour": int(h), "transactions": n, "alerts": a, "expected": expected, "low": lo, "high": hi,
                          "outside": bool(a < lo or a > hi)})
        expected_all = budget * len(rows) / 1000
        total = int((bands == band).sum())
        lo_all = int(stats.poisson.ppf((1 - CONTROL_LEVEL) / 2, expected_all))
        hi_all = int(stats.poisson.ppf(1 - (1 - CONTROL_LEVEL) / 2, expected_all))
        out[band] = {"hours": table, "hours_outside": sum(r["outside"] for r in table), "hours_checked": len(table),
                     "hours_below_expected": sum(r["alerts"] < r["expected"] for r in table),
                     "window": {"alerts": total, "expected": expected_all, "low": lo_all, "high": hi_all,
                                "outside": bool(total < lo_all or total > hi_all)}}
    return out


def drift_checks(val: pd.DataFrame, test: pd.DataFrame, df: pd.DataFrame, cuts: dict, features: list[str]) -> dict:
    """Score PSI (validation -> test) next to two references, and feature PSI next to the same clock hours of day 1."""
    vs, ts = val["risk_score"].to_numpy(), test["risk_score"].to_numpy()
    edges = score_bin_edges(vs, cuts)
    rng = np.random.default_rng(RS)
    null = []
    for _ in range(PSI_NULL_DRAWS):        # two samples of the SAME size as the real comparison, drawn from validation
        null.append(psi(rng.choice(vs, len(vs), replace=True), rng.choice(vs, len(ts), replace=True), edges))
    order = np.argsort(val["Time"].to_numpy(), kind="stable")
    first, second = vs[order[: len(vs) // 2]], vs[order[len(vs) // 2:]]
    # where does the PSI come from? share contributed by the bins at or above the loosest alert cut-off
    r = np.maximum(np.histogram(vs, bins=edges)[0] / len(vs), PSI_EPS)
    c = np.maximum(np.histogram(ts, bins=edges)[0] / len(ts), PSI_EPS)
    parts_psi = (c - r) * np.log(c / r)
    alert_region = edges[:-1] >= min(cuts.values())
    total = float(parts_psi.sum())
    out = {"score": {"edges": edges.tolist(), "validation_to_test": psi(vs, ts, edges),
                     "null_95th_percentile": float(np.percentile(null, 95)),
                     "within_daytime_reference": psi(first, second, edges),
                     "alert_region_share": float(parts_psi[alert_region].sum() / total) if total > 0 else None,
                     "lowest_bin_share": float(parts_psi[0] / total) if total > 0 else None,
                     "convention": "0.1 / 0.25 are an industry rule of thumb (credit scoring), not validated on this data"}}
    usable = df[~df["is_exact_duplicate"]]
    feats = {}
    for col in features:
        rows = {}
        for name, part in (("validation", val), ("test", test)):
            lo, hi = part["Time"].min() - 86_400, part["Time"].max() - 86_400
            day1 = usable[(usable["Time"] >= lo) & (usable["Time"] <= hi)][col].to_numpy(dtype=float)
            ref = part[col].to_numpy(dtype=float)
            if day1.size < 10:                         # no same-clock day-1 rows to compare with
                rows[f"day1_same_clock_vs_{name}"] = None
                continue
            e = np.unique(np.quantile(day1, np.linspace(0, 1, 11)))
            e[0], e[-1] = -np.inf, np.inf
            rows[f"day1_same_clock_vs_{name}"] = psi(day1, ref, e)
        e = np.unique(np.quantile(val[col].to_numpy(dtype=float), np.linspace(0, 1, 11)))
        e[0], e[-1] = -np.inf, np.inf
        rows["validation_vs_test"] = psi(val[col].to_numpy(dtype=float), test[col].to_numpy(dtype=float), e)
        feats[col] = rows
    out["features"] = feats
    return out


# ---------------------------------------------------------------------------
# 8. False positives (validation only) and the whole run
# ---------------------------------------------------------------------------
def false_positive_tradeoff(val: pd.DataFrame, model_results: dict, high_cut: float, is_default: bool) -> dict:
    """What Phase 5's stricter best-F1 cut-off would change compared with the configured High band.

    Validation: the best-F1 cut-off was FITTED on these validation labels, so its validation figures are in-sample and
    flatter it. Test (default configuration only): what happened after the choice, from Phase 5's single test scoring -
    reported, never used to choose."""
    t = model_results["time_split"]
    y = val[TARGET].to_numpy()
    s = val["risk_score"].to_numpy()
    a = val["Amount"].to_numpy(dtype=float)
    out = {"validation_is_in_sample_for_max_f1": True}
    for key, cut in (("high_band", high_cut), ("max_f1", t["thresholds"]["max_f1"])):
        alert = s >= cut
        out[key] = {"cut_off": cut, "alerts": int(alert.sum()), "false_alarms": int((alert & (y == 0)).sum()),
                    "frauds": int((alert & (y == 1)).sum()), "fraud_value": float(a[alert & (y == 1)].sum()),
                    "recall_swing_frauds": None}
        st = t["threshold_stability"].get("budget_2" if key == "high_band" and is_default else key)
        if st and (key == "max_f1" or is_default):
            out[key]["recall_swing_frauds"] = int(round(abs((st["validation_recall_at_p05"] or 0) - (st["validation_recall_at_p95"] or 0))
                                                        * y.sum()))
    b, f = out["high_band"], out["max_f1"]
    out["difference"] = {"false_alarms_removed": b["false_alarms"] - f["false_alarms"], "frauds_lost": b["frauds"] - f["frauds"],
                         "fraud_value_lost": b["fraud_value"] - f["fraud_value"]}
    ops = t.get("test", {}).get("operating_points", {})
    if is_default and "budget_2" in ops and "max_f1" in ops:
        tb, tf = ops["budget_2"], ops["max_f1"]
        out["test_after_the_choice"] = {
            "false_alarms_removed": tb["fp"] - tf["fp"], "frauds_lost": tb["tp"] - tf["tp"],
            "fraud_value_lost": (tb.get("fraud_value_caught") or 0) - (tf.get("fraud_value_caught") or 0),
            "fraud_value": tb.get("fraud_value")}
    return out


def _json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def run_risk_analysis(cfg: RiskConfig = RiskConfig(), inputs: dict | None = None, n_boot: int = N_BOOT,
                      save: bool = True, output_dir: Path | None = None, log=print) -> tuple[dict, dict]:
    """The whole Phase 6 analysis. Returns (results, artifacts). A non-default configuration writes only to reports/custom/."""
    started = time.perf_counter()
    if save and inputs is not None and output_dir is None:
        raise ValueError("run_risk_analysis got its own inputs: pass output_dir so the real project files are not overwritten.")
    inputs = inputs or load_inputs()
    df, bundle, predictions, mr = inputs["df"], inputs["bundle"], inputs["predictions"], inputs["model_results"]
    df = df.reset_index(drop=True).assign(row_index=lambda d: d.index)
    bursts_all = me.global_burst_ids(df)
    model_name = bundle["model_name"]
    primary = scored_rows(df, predictions, model_name, "split_time")
    random_name = mr["deployed"].get("random_split_model_name")
    val = primary[primary["part"] == "validation"].reset_index(drop=True)
    test = primary[primary["part"] == "test"].reset_index(drop=True)

    # ---- thresholds (validation only), for the primary model and the comparison model --------------------------------
    val_scores = {(model_name, "split_time"): val["risk_score"].to_numpy()}
    if random_name and ((predictions["model_name"] == random_name) & (predictions["split_column"] == "split_random")).any():
        rrows = scored_rows(df, predictions, random_name, "split_random")
        val_scores[(random_name, "split_random")] = rrows.loc[rrows["part"] == "validation", "risk_score"].to_numpy()
    thresholds = threshold_table(val_scores, cfg)
    mine = thresholds[(thresholds["model_name"] == model_name) & (thresholds["split_column"] == "split_time")]
    band_cut = dict(zip(mine.loc[mine["kind"] == "band", "budget_per_1000"], mine.loc[mine["kind"] == "band", "cut_off"]))
    scenario_cut = dict(zip(mine.loc[mine["kind"] == "scenario", "budget_per_1000"], mine.loc[mine["kind"] == "scenario", "cut_off"]))
    scenario_cut = dict(sorted({**scenario_cut, **band_cut}.items()))     # the band budgets are always reported as scenarios too
    high_cut, medium_cut = band_cut[float(cfg.high_per_1000)], band_cut[float(cfg.medium_per_1000)]
    if cfg.is_default:      # the bands must be exactly the Phase 5 operating points
        ops = mr["time_split"]["thresholds"]
        if not (high_cut == ops["budget_2"] and medium_cut == ops["budget_10"]):
            raise ValueError("Band cut-offs differ from the Phase 5 operating points - the predictions file and model_results.json disagree.")

    parts = {"validation": val, "test": test}
    for part in parts.values():
        part["band"] = assign_bands(part["risk_score"], high_cut, medium_cut)
    bursts = {p: bursts_all.loc[r["row_index"]].to_numpy() for p, r in parts.items()}

    # ---- profile, exposure, operations -----------------------------------------------------------------------------
    results: dict = {"config": {**asdict(cfg), "fingerprint": cfg.fingerprint, "is_default": cfg.is_default,
                                "high_cut_off": high_cut, "medium_cut_off": medium_cut, "scenario_cut_offs": scenario_cut,
                                "scenario_budgets": SCENARIO_BUDGETS, "latencies_min": LATENCIES_MIN,
                                "capacities_per_hour": CAPACITIES_PER_HOUR, "primary_capacity": PRIMARY_CAPACITY,
                                "policies": POLICIES, "default_policy": DEFAULT_POLICY,
                                "policy_min_extra_frauds": POLICY_MIN_EXTRA_FRAUDS, "min_frauds_verdict": MIN_FRAUDS_VERDICT,
                                "min_bursts_bootstrap": MIN_BURSTS_BOOTSTRAP, "step_min_extra_frauds": STEP_MIN_EXTRA_FRAUDS,
                                "step_rule_note": "fixed in Phase 6 after Phase 5's validation break-even table was visible",
                                "target_p95_minutes": TARGET_P95_MINUTES,
                                "n_boot": n_boot},
                     "model_name": model_name, "data_md5": inputs.get("data_md5") or bundle.get("data_md5"),
                     "scope": {p: part_scope(r, bursts_all) for p, r in parts.items()}}
    usable = df[~df["is_exact_duplicate"]]
    results["whole_file"] = {
        "as_published": {"rows": int(len(df)), "frauds": int(df[TARGET].sum()), "fraud_value": float(df.loc[df[TARGET] == 1, "Amount"].sum()),
                         "transaction_value": float(df["Amount"].sum())},
        "deduplicated": {"rows": int(len(usable)), "frauds": int(usable[TARGET].sum()),
                         "fraud_value": float(usable.loc[usable[TARGET] == 1, "Amount"].sum()),
                         "transaction_value": float(usable["Amount"].sum())}}
    covered = pd.concat([val, test])
    results["coverage"] = {"rows": int(len(covered)), "frauds": int(covered[TARGET].sum()),
                           "fraud_value": float(covered.loc[covered[TARGET] == 1, "Amount"].sum()),
                           "test_rows": int(len(test)), "test_frauds": int(test[TARGET].sum()),
                           "test_fraud_value": float(test.loc[test[TARGET] == 1, "Amount"].sum())}
    for p, r in parts.items():
        results[p] = {"bands": band_profile(r, r["band"].to_numpy(), bursts[p], cfg, n_boot),
                      "scenarios": scenarios(r, r["risk_score"].to_numpy(), scenario_cut, bursts[p]),
                      "alert_rate_control": alert_rate_control(r, r["band"].to_numpy(), cfg)}
        log(f"  {p}: bands and scenarios done")
    results["queue"] = queue_study(parts, {p: r["band"].to_numpy() == "High" for p, r in parts.items()},
                                   {p: r["risk_score"].to_numpy() for p, r in parts.items()}, bursts)
    results["queue"]["policy_names"] = POLICY_NAMES
    log(f"  queue replay done (chosen on validation: {results['queue']['chosen_policy']})")

    # ---- explanations, monitoring, false positives -------------------------------------------------------------------
    block = list(mr.get("importance", {}).get("block") or [])
    explanation = explain(bundle["model"], val, test[test["band"] == "High"].reset_index(drop=True), block)
    results["explanations"] = None if explanation is None else {k: v for k, v in explanation.items() if k != "per_row"}
    top_features = ([r["feature"] for r in explanation["global_validation_alerts"] if r["feature"] != "Amount"][:3]
                    if explanation else [])
    results["monitoring"] = drift_checks(val, test, df, scenario_cut, ["Amount"] + top_features)
    results["false_positives_validation"] = false_positive_tradeoff(val, mr, high_cut, cfg.is_default)
    baselines = mr["time_split"].get("baselines_test") or {}
    results["model_results_refs"] = {"break_even_validation": mr["time_split"]["break_even_validation"],
                                     "threshold_stability": mr["time_split"]["threshold_stability"],
                                     "always_legitimate_accuracy_test": (baselines.get("always_legitimate") or {}).get("accuracy"),
                                     "test_primary": {k: mr["time_split"]["test"]["operating_points"]["budget_2"].get(k)
                                                      for k in ("tp", "fp", "fn", "alerts", "recall", "precision")}}
    log("  explanations and monitoring done")

    # ---- the test-window alert queue for analysts and the dashboard ---------------------------------------------------
    queue = test[test["band"] == "High"].reset_index(drop=True)
    policy = results["queue"]["chosen_policy"]
    # waits from the same continuous timeline as the test queue table (validation alerts still waiting carry over)
    both = pd.concat([val[val["band"] == "High"], queue], ignore_index=True)
    all_starts, _ = replay_queue(both["Time"].to_numpy(dtype=float), both["risk_score"].to_numpy(), both["Amount"].to_numpy(dtype=float),
                                 both["transaction_id"].to_numpy(), PRIMARY_CAPACITY, policy)
    starts = all_starts[len(both) - len(queue):]
    rows_out = pd.DataFrame({
        "transaction_id": queue["transaction_id"], "elapsed_hour": queue["Time"] / 3600, "amount": queue["Amount"],
        "risk_score": queue["risk_score"], "band": queue["band"], "arrival_order": np.arange(1, len(queue) + 1),
        f"minutes_to_review_end_{policy}_{PRIMARY_CAPACITY}_per_hour": (starts + 3600.0 / PRIMARY_CAPACITY - queue["Time"].to_numpy()) / 60})
    if explanation:
        per = explanation["per_row"]
        rows_out["net_vs_typical"] = [p["net"] for p in per]
        rows_out["strong_component_block"] = [p["block"] for p in per]
        rows_out["amount_effect"] = [p["amount"] for p in per]
        rows_out["other_components"] = [p["other"] for p in per]
        rows_out["top_reasons"] = ["; ".join(f"{t['feature']} {t['contribution']:+.2f} (value {t['raw_value']:.2f}, "
                                             f"{t['validation_percentile']:.0f}th pct)" for t in p["top"]) for p in per]
    rows_out["actual_fraud_label_historical"] = queue[TARGET].to_numpy()     # NOT used for anything above
    results["runtime_seconds"] = time.perf_counter() - started
    results = _json_ready(results)
    artifacts = {"parts": parts, "thresholds": thresholds, "queue_csv": rows_out, "explanation": explanation, "inputs": inputs}

    if save:
        out_dir = Path(output_dir) if output_dir else (config.REPORTS_DIR if cfg.is_default else CUSTOM_DIR / f"risk_{cfg.fingerprint}")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / RISK_RESULTS_PATH.name).write_text(json.dumps(results, indent=2), encoding="utf-8")
        rows_out.to_csv(out_dir / QUEUE_PATH.name, index=False)
        if cfg.is_default and output_dir is None:
            THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
            thresholds.to_csv(THRESHOLDS_PATH, index=False)          # only the main run feeds the database
        from src import risk_report
        risk_report.write_reports(results, artifacts, out_dir=out_dir,
                                  figures_dir=(config.FIGURES_DIR if cfg.is_default and output_dir is None else out_dir / "figures"),
                                  main_run=cfg.is_default)
    return results, artifacts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Phase 6 - financial risk analysis")
    parser.add_argument("--high", type=float, default=RiskConfig.high_per_1000, help="High band: alerts per 1,000 (default 2)")
    parser.add_argument("--medium", type=float, default=RiskConfig.medium_per_1000, help="High + Medium: alerts per 1,000 (default 10)")
    args = parser.parse_args(argv)
    cfg = RiskConfig(args.high, args.medium)
    print("Phase 6 - financial risk analysis" + ("" if cfg.is_default else f" (what-if run {cfg}, written to reports/custom/)"))
    results, _ = run_risk_analysis(cfg)
    q = results["queue"]
    print(f"Bands chosen on validation: High >= {results['config']['high_cut_off']:.4f}, Medium >= {results['config']['medium_cut_off']:.4f}; "
          f"queue policy: {q['chosen_policy']} ({q['reason']}). Done in {results['runtime_seconds']:.0f}s.")


if __name__ == "__main__":
    main()
