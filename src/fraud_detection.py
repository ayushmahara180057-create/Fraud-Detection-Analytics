"""
Phase 5 - machine-learning fraud detection: train, compare, choose, save and predict.

Run from the project root (about 10-15 minutes on a laptop):

    python -m src.fraud_detection

Writes:
    models/fraud_model.pkl                 the chosen model + its alert threshold (git-ignored)
    models/fraud_model_metadata.json       what the model is, how it was chosen, its scores, rules for Phase 6
    data/processed/model_predictions.csv   out-of-sample risk scores (validation and test rows only)
    reports/model_results.json             every number computed here
    reports/model_performance.md           the same numbers explained (generated, never hand-typed)
    reports/figures/05_*.png               charts

The rules below were written down BEFORE any result was computed
------------------------------------------------------------------
1. Who may influence what. Every fitted step (scaling, SMOTE, the model) learns from TRAIN rows only.
   Model choice and the alert threshold come from VALIDATION rows. TEST rows are scored once, at the end,
   and change nothing.
2. Main estimate = the chronological split (`time_split`): trained on the first 60% of the two days,
   judged on what came later. The random split (`split`) is run afterwards with the frozen choice and is
   reported as an optimistic upper bound (most of its test frauds belong to attacks also seen in training).
3. An alert means "send to manual review". Review capacity is the real limit, so the main operating point
   is an ALERT BUDGET: at most 2 alerts per 1,000 transactions (about the training fraud rate). 5 and 10
   per 1,000 and the best-F1 point are also reported.
4. Choosing the model family: the most accurate family on validation PR-AUC is the reference. A simpler
   family is preferred if the data shows it is at most 0.05 PR-AUC worse (paired burst bootstrap, one-sided
   upper bound, Bonferroni-corrected). Simpler = Logistic Regression, then Random Forest, then XGBoost:
   fewer tuned parts, smoother scores, less risk of memorising. (Not "easier to explain to customers":
   V1-V28 are anonymised, so no model here can give business reasons for an alert.)
5. Risk scores are used as RANKING scores in [0, 1]. No calibration step is done (the models weight frauds
   up while training, which can push scores up), so they are not treated as probabilities and must not be
   multiplied by amounts and added up as money. The report checks how close they come anyway.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import imblearn
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config
from src import model_evaluation as me
from src.data_loader import PROCESSED_PATH, load_processed_data
from src.eda import MIN_MODELLING_FRAUDS, feature_separation, modelling_sample
from src.feature_engineering import FEATURE_SETS, build_preprocessor, feature_frame

TARGET = config.TARGET_COLUMN
RS = config.RANDOM_STATE

MODEL_PATH = config.MODELS_DIR / "fraud_model.pkl"
METADATA_PATH = config.MODELS_DIR / "fraud_model_metadata.json"
PREDICTIONS_PATH = config.PROCESSED_DIR / "model_predictions.csv"
SCORES_PATH = config.PROCESSED_DIR / "model_scores.npz"     # every candidate's out-of-sample scores, so the report can be rebuilt
RESULTS_PATH = config.REPORTS_DIR / "model_results.json"

PRIMARY_SPLIT, SECONDARY_SPLIT = "time_split", "split"
DB_SPLIT_NAMES = {"time_split": "split_time", "split": "split_random"}   # names used by the model_predictions table
SPLIT_TITLES = {"time_split": "chronological split", "split": "random split"}

ALERT_BUDGETS = (2, 5, 10)              # alerts per 1,000 transactions (review-capacity assumptions)
PRIMARY_BUDGET = 2
NON_INFERIORITY_MARGIN = 0.05           # PR-AUC points a simpler family may lose
FAMILY_ORDER = ("Logistic Regression", "Random Forest", "XGBoost")   # simplest first
FAMILY_KEYS = {"Logistic Regression": "logistic_regression", "Random Forest": "random_forest", "XGBoost": "xgboost"}
SIGNIFICANCE = 0.05
FPR_POINTS = (0.0005, 0.001)            # false-alarm rates for prevalence-free comparisons
N_BOOT = 2000
CI_LEVEL = 0.95
PERMUTATION_REPEATS = 30
IMPORTANCE_BLOCK_SIZE = 8               # the EDA's strongest features are permuted together as one block
MODEL_VERSION = "v1"


# ---------------------------------------------------------------------------
# 1. Candidate models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One model configuration. ``role``: selectable (may be deployed), control (imbalance comparison),
    comparison (Isolation Forest) or baseline (simple yardsticks)."""
    name: str
    family: str
    role: str
    imbalance: str
    params: tuple = ()
    feature_set: str = "base"

    @property
    def settings(self) -> dict:
        return dict(self.params)


def candidate_list() -> list[Candidate]:
    """Every configuration that is trained. Grids are small on purpose: the chronological validation set
    has only 57 frauds (13 bursts), so a big search would mostly fit noise."""
    c = [
        Candidate("always_legitimate", "Baseline", "baseline", "none"),
        Candidate("rule_amount_le1_or_gt500", "Baseline", "baseline", "none"),
        Candidate("logreg_v14_only", "Baseline", "baseline", "class weights", (("alpha", 10.0),)),
    ]
    for imbalance, key in (("class weights", "weights"), ("SMOTE 0.1", "smote01")):
        for alpha in (100.0, 10.0, 1.0):
            c.append(Candidate(f"logreg_{key}_alpha{alpha:g}", "Logistic Regression", "selectable", imbalance,
                               (("alpha", alpha),)))
    c += [Candidate("logreg_none_alpha10", "Logistic Regression", "control", "none", (("alpha", 10.0),)),
          Candidate("logreg_smote1_alpha10", "Logistic Regression", "control", "SMOTE 1.0", (("alpha", 10.0),))]
    c += [Candidate("rf_leaf5", "Random Forest", "selectable", "class weights", (("max_depth", None), ("min_samples_leaf", 5))),
          Candidate("rf_depth12", "Random Forest", "selectable", "class weights", (("max_depth", 12), ("min_samples_leaf", 1)))]
    for weighted in (True, False):
        for depth in (3, 5):
            c.append(Candidate(f"xgb_{'weighted' if weighted else 'unweighted'}_depth{depth}", "XGBoost", "selectable",
                               "scale_pos_weight" if weighted else "none", (("max_depth", depth),)))
    c.append(Candidate("isolation_forest", "Isolation Forest", "comparison", "none (unsupervised)", (("n_estimators", 300),)))
    return c


class ConstantScore(BaseEstimator):
    """'Always legitimate': risk score 0 for everything, so it never raises an alert."""

    def fit(self, X, y=None):
        return self

    def risk_score(self, X) -> np.ndarray:
        return np.zeros(len(X))


class AmountRule(BaseEstimator):
    """A rule a bank could run without any model: alert if 0 < Amount <= 1 or Amount > 500.
    Both segments were 'riskier than average' on Phase 3 TRAINING rows. (Night was left out: the
    chronological holdouts contain no night rows. The post-hoc 'exactly 1.00' finding was not used.)"""

    def __init__(self, low_max: float = 1.0, high_min: float = 500.0):
        self.low_max = low_max
        self.high_min = high_min

    def fit(self, X, y=None):
        return self

    def risk_score(self, X) -> np.ndarray:
        a = X["Amount"].to_numpy(dtype=float)
        return (((a > 0) & (a <= self.low_max)) | (a > self.high_min)).astype(float)


class AnomalyPercentile(BaseEstimator):
    """Isolation Forest - unsupervised: it never sees a label. It learns what 'normal' looks like from the
    training rows. Risk score = share of TRAINING rows that look less unusual (a percentile in [0, 1]),
    not a probability of fraud."""

    def __init__(self, n_estimators: int = 300, random_state: int = RS):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y=None):
        self.pipeline_ = Pipeline([("prepare", build_preprocessor("base")),
                                   ("model", IsolationForest(n_estimators=self.n_estimators,
                                                             random_state=self.random_state, n_jobs=-1))])
        self.pipeline_.fit(X)
        self.train_anomaly_ = np.sort(-self.pipeline_.score_samples(X))
        return self

    def risk_score(self, X) -> np.ndarray:
        anomaly = -self.pipeline_.score_samples(X)
        return np.searchsorted(self.train_anomaly_, anomaly, side="right") / self.train_anomaly_.size


def build_estimator(c: Candidate, scale_pos_weight: float):
    """An UNFITTED model for a candidate. Scaling (and SMOTE) sit inside the pipeline, so they learn from
    the rows given to ``fit`` - the training rows - and nothing else."""
    s = c.settings
    if c.name == "always_legitimate":
        return ConstantScore()
    if c.name == "rule_amount_le1_or_gt500":
        return AmountRule()
    if c.name == "logreg_v14_only":
        return Pipeline([("prepare", ColumnTransformer([("v14", StandardScaler(), ["V14"])])),
                         ("model", LogisticRegression(alpha=s["alpha"], class_weight="balanced", max_iter=5000))])
    if c.family == "Logistic Regression":
        model = LogisticRegression(alpha=s["alpha"], class_weight="balanced" if c.imbalance == "class weights" else None,
                                   max_iter=5000)
        if c.imbalance.startswith("SMOTE"):
            ratio = float(c.imbalance.split()[1])
            # imblearn's Pipeline runs SMOTE only while fitting: synthetic frauds are made from TRAINING
            # frauds, and validation/test rows are never resampled.
            return ImbPipeline([("prepare", build_preprocessor(c.feature_set)),
                                ("smote", SMOTE(sampling_strategy=ratio, random_state=RS)), ("model", model)])
        return Pipeline([("prepare", build_preprocessor(c.feature_set)), ("model", model)])
    if c.family == "Random Forest":
        return Pipeline([("prepare", build_preprocessor(c.feature_set)),
                         ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                          n_jobs=-1, random_state=RS, **s))])
    if c.family == "XGBoost":
        weight = scale_pos_weight if c.imbalance == "scale_pos_weight" else 1.0
        return Pipeline([("prepare", build_preprocessor(c.feature_set)),
                         ("model", XGBClassifier(n_estimators=500, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                 scale_pos_weight=weight, tree_method="hist", n_jobs=-1,
                                                 random_state=RS, eval_metric="aucpr", **s))])
    if c.family == "Isolation Forest":
        return AnomalyPercentile(n_estimators=s["n_estimators"])
    raise ValueError(f"Unknown candidate {c.name}")


def risk_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Risk score in [0, 1] for each row (higher = more suspicious; used as a ranking, not as a probability)."""
    s = model.risk_score(X) if hasattr(model, "risk_score") else model.predict_proba(X)[:, 1]
    return np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)


def fit_candidate(c: Candidate, train: pd.DataFrame) -> tuple[object, float, list[str]]:
    """Fit one candidate on TRAINING rows. Returns (model, seconds, warnings raised while fitting)."""
    X = feature_frame(train, c.feature_set)
    y = train[TARGET].to_numpy()
    scale_pos_weight = float((y == 0).sum() / max(int((y == 1).sum()), 1))
    model = build_estimator(c, scale_pos_weight)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if c.family == "Isolation Forest":
            model.fit(X)                 # unsupervised: the label is deliberately not passed
        else:
            model.fit(X, y)
    messages = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught})
    return model, time.perf_counter() - start, messages


# ---------------------------------------------------------------------------
# 2. Small helpers
# ---------------------------------------------------------------------------
def _parts(df: pd.DataFrame, column: str) -> dict[str, pd.DataFrame]:
    return {p: df[df[column] == p] for p in ("train", "validation", "test")}


def _ap(y, s) -> float:
    return float(average_precision_score(y, s))


def _scope(part: pd.DataFrame, bursts: pd.Series) -> dict:
    """Who the numbers are about: rows, frauds, bursts, fraud rate, time window, night rows."""
    y = part[TARGET].to_numpy()
    hours = part["Time"].to_numpy(dtype=float) / 3600
    night = int(((np.floor(hours) % 24) < 6).sum())
    return {"rows": int(len(part)), **me.burst_summary(y, bursts.loc[part.index].to_numpy()),
            "fraud_rate_pct": float(100 * y.mean()) if len(y) else None,
            "first_hour": float(hours.min()) if len(hours) else None, "last_hour": float(hours.max()) if len(hours) else None,
            "night_rows": night}


def _interval_from(draws, estimate, level: float = CI_LEVEL) -> dict:
    low, high = me.percentile_interval(draws, level)
    return {"estimate": estimate, "low": low, "high": high}


def file_md5(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_fingerprint(candidates: list[Candidate]) -> str:
    """Short hash of the pre-registered rules + candidate list (changes if anyone edits them)."""
    payload = {"candidates": [asdict(c) for c in candidates], "budgets": ALERT_BUDGETS, "primary_budget": PRIMARY_BUDGET,
               "margin": NON_INFERIORITY_MARGIN, "family_order": FAMILY_ORDER, "alpha": SIGNIFICANCE,
               "n_boot": N_BOOT, "seed": RS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 3. Validation: compare every candidate, choose the family (paired burst bootstrap)
# ---------------------------------------------------------------------------
def compare_on_validation(y_val: np.ndarray, amounts: np.ndarray, val_scores: dict[str, np.ndarray],
                          candidates: list[Candidate], plan: me.BurstBootstrap) -> tuple[pd.DataFrame, dict]:
    """One row per candidate (validation = the SELECTION set, so these numbers are optimistic), plus the
    family choice. Every candidate is evaluated on the same resamples, so differences are paired."""
    names = [c.name for c in candidates]
    sorted_scores = {n: me.SortedScores(y_val, val_scores[n], amounts) for n in names}
    budget_t = {n: sorted_scores[n].budget_threshold(PRIMARY_BUDGET) for n in names}
    ap_draws = np.full((plan.n_boot, len(names)), np.nan)
    stat_draws = {k: np.full((plan.n_boot, len(names)), np.nan) for k in ("roc_auc", "recall", "precision", "value")}
    for b in range(plan.n_boot):
        w = plan.counts(b)
        for j, n in enumerate(names):
            ap, roc = sorted_scores[n].ap_roc(w)
            at = sorted_scores[n].at_threshold(budget_t[n], w)
            ap_draws[b, j], stat_draws["roc_auc"][b, j] = ap, roc
            for key, src in (("recall", "recall"), ("precision", "precision"), ("value", "fraud_value_caught_pct")):
                stat_draws[key][b, j] = np.nan if at.get(src) is None else at[src]

    prevalence = float(y_val.mean())
    rows = []
    for j, c in enumerate(candidates):
        s = val_scores[c.name]
        rank = me.ranking_metrics(y_val, s)
        at = me.threshold_metrics(y_val, s, budget_t[c.name], amounts)
        row = {"name": c.name, "family": c.family, "role": c.role, "imbalance": c.imbalance,
               "settings": json.dumps(c.settings, default=str),
               "pr_auc": rank["pr_auc"], **{f"pr_auc_{k}": v for k, v in zip(("low", "high"), me.percentile_interval(ap_draws[:, j]))},
               "pr_auc_lift": rank["pr_auc"] / prevalence if rank["pr_auc"] is not None and prevalence else None,
               "roc_auc": rank["roc_auc"],
               **{f"roc_auc_{k}": v for k, v in zip(("low", "high"), me.percentile_interval(stat_draws["roc_auc"][:, j]))},
               "budget_threshold": budget_t[c.name], "alerts_per_1000": at["alerts_per_1000"],
               "recall": at["recall"], **{f"recall_{k}": v for k, v in zip(("low", "high"), me.percentile_interval(stat_draws["recall"][:, j]))},
               "precision": at["precision"], "f1": at["f1"], "fraud_value_caught_pct": at.get("fraud_value_caught_pct"),
               **{f"recall_at_fpr_{p * 100:g}pct": me.recall_at_fpr(y_val, s, p) for p in FPR_POINTS}}
        rows.append(row)
    table = pd.DataFrame(rows)

    selection = choose_family(table, ap_draws, names, candidates)
    return table, {"selection": selection, "ap_draws": ap_draws, "names": names, "budget_thresholds": budget_t,
                   "stat_draws": stat_draws}


def choose_family(table: pd.DataFrame, ap_draws: np.ndarray, names: list[str], candidates: list[Candidate]) -> dict:
    """Apply the pre-registered rule (module docstring, rule 4) to validation results."""
    by_name = {c.name: c for c in candidates}
    point = dict(zip(table["name"], table["pr_auc"]))
    winners = {}
    for family in FAMILY_ORDER:
        members = [n for n in names if by_name[n].family == family and by_name[n].role == "selectable"]
        if members:
            winners[family] = max(members, key=lambda n: (point[n], -members.index(n)))   # ties -> first in grid
    if not winners:
        raise ValueError("No selectable candidates were trained.")
    families = [f for f in FAMILY_ORDER if f in winners]
    reference = max(families, key=lambda f: (point[winners[f]], -families.index(f)))
    ref_col = names.index(winners[reference])
    k = len(families)
    upper_pct = 100 * (1 - SIGNIFICANCE / max(k - 1, 1))
    comparisons = {}
    for family in families:
        d = ap_draws[:, ref_col] - ap_draws[:, names.index(winners[family])]
        upper = 0.0 if family == reference else float(np.nanpercentile(d, upper_pct))
        comparisons[family] = {"config": winners[family], "pr_auc": point[winners[family]],
                               "difference_vs_reference": point[winners[reference]] - point[winners[family]],
                               "difference_upper_bound": upper,
                               "non_inferior": bool(family == reference or upper <= NON_INFERIORITY_MARGIN)}
    chosen = next(f for f in families if comparisons[f]["non_inferior"])

    # Selection stability: redo the whole choice (best config per family, best family) in every resample.
    wins = dict.fromkeys(families, 0)
    for b in range(ap_draws.shape[0]):
        best = {f: max(ap_draws[b, names.index(n)] for n in names
                       if by_name[n].family == f and by_name[n].role == "selectable") for f in families}
        wins[max(families, key=lambda f: (best[f], -families.index(f)))] += 1
    if chosen != reference:
        decided_by = (f"the simplicity rule - {chosen} is simpler than {reference} (best validation PR-AUC) and the data "
                      f"shows it is at most {NON_INFERIORITY_MARGIN} PR-AUC worse")
    elif families.index(chosen) == 0:
        decided_by = "it had the best validation PR-AUC and is also the simplest family, so no trade-off was needed"
    else:
        decided_by = (f"it had the best validation PR-AUC and no simpler family was shown to be within "
                      f"{NON_INFERIORITY_MARGIN} PR-AUC of it")
    return {"reference_family": reference, "chosen_family": chosen, "chosen_config": winners[chosen],
            "family_winners": winners, "comparisons": comparisons, "upper_bound_percentile": upper_pct,
            "margin": NON_INFERIORITY_MARGIN, "families_compared": k,
            "resample_win_share": {f: wins[f] / ap_draws.shape[0] for f in families}, "decided_by": decided_by}


def threshold_choices(y_val: np.ndarray, scores: np.ndarray, plan: me.BurstBootstrap) -> dict:
    """All pre-declared operating points, chosen on validation, plus how much each would move if the
    validation frauds had been a different draw of bursts."""
    ss = me.SortedScores(y_val, scores)
    points = {f"budget_{b}": ss.budget_threshold(b) for b in ALERT_BUDGETS}
    points["max_f1"] = ss.f1_threshold()
    draws = {k: [] for k in points}
    for b in range(plan.n_boot):
        w = plan.counts(b)
        for budget in ALERT_BUDGETS:
            draws[f"budget_{budget}"].append(ss.budget_threshold(budget, w))
        draws["max_f1"].append(ss.f1_threshold(w))
    stability = {}
    for k, v in draws.items():
        lo, hi = np.nanpercentile(v, [5, 95])
        stability[k] = {"threshold_p05": float(lo), "threshold_p95": float(hi),
                        "validation_alerts_per_1000_at_p05": me.threshold_metrics(y_val, scores, lo)["alerts_per_1000"],
                        "validation_alerts_per_1000_at_p95": me.threshold_metrics(y_val, scores, hi)["alerts_per_1000"],
                        "validation_recall_at_p05": me.threshold_metrics(y_val, scores, lo)["recall"],
                        "validation_recall_at_p95": me.threshold_metrics(y_val, scores, hi)["recall"]}
    return {"thresholds": points, "stability_90pct": stability}


# ---------------------------------------------------------------------------
# 4. Test: score ONCE with the frozen model and thresholds
# ---------------------------------------------------------------------------
def evaluate_frozen(part: pd.DataFrame, scores: np.ndarray, thresholds: dict, bursts: pd.Series,
                    reference_prevalence: float, n_boot: int, validation_alerts: dict | None = None) -> dict:
    """Everything reported about one frozen model on one row set (normally the test rows)."""
    y = part[TARGET].to_numpy()
    amounts = part["Amount"].to_numpy(dtype=float)
    b_ids = bursts.loc[part.index].to_numpy()
    plan = me.BurstBootstrap(y, b_ids, n_boot=n_boot, seed=RS + 1)
    ss = me.SortedScores(y, scores, amounts)
    n_legit = int((y == 0).sum())
    rank = me.ranking_metrics(y, scores)
    out = {"scope": None, "ranking": {**rank, "pr_auc_lift": (rank["pr_auc"] / rank["pr_auc_baseline"])
                                      if rank["pr_auc"] is not None and rank["pr_auc_baseline"] else None,
                                      **{f"recall_at_fpr_{p * 100:g}pct": me.recall_at_fpr(y, scores, p) for p in FPR_POINTS}},
           "operating_points": {}}
    for key, t in thresholds.items():
        m = me.threshold_metrics(y, scores, t, amounts)
        fpr = m["fp"] / n_legit if n_legit else None
        m["false_positive_rate"] = fpr
        m["precision_at_reference_prevalence"] = me.precision_at_prevalence(m["recall"], fpr, reference_prevalence)
        if validation_alerts and key in validation_alerts:
            m["validation_alerts_per_1000"] = validation_alerts[key]
        m["intervals"] = me.bootstrap_threshold_metrics(ss, t, plan, CI_LEVEL)
        out["operating_points"][key] = m
    primary = thresholds[f"budget_{PRIMARY_BUDGET}"]
    out["leave_one_burst_out"] = me.leave_one_burst_out_range(ss, primary, plan)
    best = me.threshold_curve(y, scores)
    out["hindsight_best_f1"] = float(best["f1"].max()) if best["tp"].iloc[-1] else None
    out["bursts"] = me.burst_table(y, scores, primary, b_ids, part["Time"], amounts).to_dict("records")
    out["largest_frauds"] = me.largest_frauds(y, scores, primary, amounts, part["transaction_id"]).to_dict("records")
    out["value_concentration"] = me.value_concentration(y, amounts)
    out["reliability"] = me.reliability_table(y, scores).to_dict("records")
    return out


def baselines_on(part: pd.DataFrame, models: dict, val_thresholds: dict, chosen_scores: np.ndarray,
                 rule_matched_threshold: float | None = None) -> dict:
    """Pre-declared yardsticks on one row set (nothing is chosen from these numbers).

    The model is compared with the amount rule at the same alert volume in two ways:
    * ``chosen_model_at_rule_alert_rate``: cut-off matched on THESE rows from scores only (no labels) - an
      evaluation device like 'recall at k', not an operating threshold;
    * ``chosen_model_at_rule_rate_validation_threshold``: the cut-off matched on VALIDATION and carried over
      unchanged (strictly by the protocol), with the alert volume it actually reaches here."""
    y = part[TARGET].to_numpy()
    amounts = part["Amount"].to_numpy(dtype=float)
    out = {}
    s_dummy = risk_scores(models["always_legitimate"], feature_frame(part))
    out["always_legitimate"] = me.threshold_metrics(y, s_dummy, 0.5, amounts)
    s_rule = risk_scores(models["rule_amount_le1_or_gt500"], feature_frame(part))
    rule = me.threshold_metrics(y, s_rule, 0.5, amounts)
    t_same = me.threshold_for_budget(chosen_scores, max(rule["alerts_per_1000"], 1e-9))
    out["rule_amount_le1_or_gt500"] = rule
    out["chosen_model_at_rule_alert_rate"] = me.threshold_metrics(y, chosen_scores, t_same, amounts)
    if rule_matched_threshold is not None:
        out["chosen_model_at_rule_rate_validation_threshold"] = me.threshold_metrics(y, chosen_scores, rule_matched_threshold, amounts)
    s_v14 = risk_scores(models["logreg_v14_only"], feature_frame(part))
    out["logreg_v14_only"] = {**me.ranking_metrics(y, s_v14),
                              **me.threshold_metrics(y, s_v14, val_thresholds["logreg_v14_only"], amounts)}
    return out


# ---------------------------------------------------------------------------
# 5. Experiments: imbalance handling, time of day, feature importance
# ---------------------------------------------------------------------------
def _paired_verdict(draws_a: np.ndarray, draws_b: np.ndarray) -> tuple[float | None, float | None, str]:
    """95% interval of the paired difference a - b over shared resamples, and a plain verdict word."""
    lo, hi = me.percentile_interval(np.asarray(draws_a) - np.asarray(draws_b))
    verdict = "higher" if lo is not None and lo > 0 else "lower" if hi is not None and hi < 0 else "no clear difference"
    return lo, hi, verdict


def imbalance_comparison(table: pd.DataFrame, ap_draws: np.ndarray, names: list[str],
                         recall_draws: np.ndarray | None = None) -> list[dict]:
    """Does class weighting or SMOTE help? Same model, same settings, only the imbalance method differs.
    Two separate questions, each a paired difference against the 'no rebalancing' version on validation:
    RANKING (PR-AUC) and the business operating point (recall at the primary alert budget)."""
    pairs = [("Logistic Regression (alpha 10)", "logreg_none_alpha10",
              ["logreg_weights_alpha10", "logreg_smote01_alpha10", "logreg_smote1_alpha10"]),
             ("XGBoost (depth 3)", "xgb_unweighted_depth3", ["xgb_weighted_depth3"])]
    rows = []
    by_name = table.set_index("name")
    for label, control, others in pairs:
        if control not in names:
            continue
        for other in [control] + [o for o in others if o in names]:
            i, j = names.index(other), names.index(control)
            row = {"model": label, "name": other, "pr_auc": by_name.at[other, "pr_auc"],
                   "recall_at_primary_budget": by_name.at[other, "recall"],
                   "budget_threshold": by_name.at[other, "budget_threshold"], "is_reference": other == control}
            if other == control:
                row.update({"verdict": "reference (no rebalancing)", "recall_verdict": "reference (no rebalancing)"})
            else:
                lo, hi, verdict = _paired_verdict(ap_draws[:, i], ap_draws[:, j])
                row.update({"difference_vs_none": by_name.at[other, "pr_auc"] - by_name.at[control, "pr_auc"],
                            "difference_low": lo, "difference_high": hi, "verdict": verdict})
                if recall_draws is not None:
                    rlo, rhi, rverdict = _paired_verdict(recall_draws[:, i], recall_draws[:, j])
                    row.update({"recall_difference_vs_none": by_name.at[other, "recall"] - by_name.at[control, "recall"],
                                "recall_difference_low": rlo, "recall_difference_high": rhi, "recall_verdict": rverdict})
            rows.append(row)
    return rows


def family_budget_comparison(table: pd.DataFrame, selection: dict, names: list[str], recall_draws: np.ndarray,
                             y_val: np.ndarray) -> list[dict]:
    """The family winners head to head at the BUSINESS operating point (the primary alert budget), with the
    paired recall difference against the chosen model. The family itself was chosen by the pre-registered
    PR-AUC rule; this shows whether the budget point tells them apart."""
    by_name = table.set_index("name")
    chosen = selection["chosen_config"]
    frauds = int(np.asarray(y_val).sum())
    rows = []
    for family, config_name in selection["family_winners"].items():
        recall = by_name.at[config_name, "recall"]
        row = {"family": family, "config": config_name, "chosen": config_name == chosen,
               "frauds_alerted": int(round((recall or 0) * frauds)), "frauds": frauds, "recall": recall,
               "precision": by_name.at[config_name, "precision"],
               "fraud_value_caught_pct": by_name.at[config_name, "fraud_value_caught_pct"]}
        if config_name != chosen:
            lo, hi, verdict = _paired_verdict(recall_draws[:, names.index(config_name)], recall_draws[:, names.index(chosen)])
            row.update({"recall_difference_vs_chosen": recall - by_name.at[chosen, "recall"],
                        "recall_difference_low": lo, "recall_difference_high": hi, "recall_verdict": verdict})
        rows.append(row)
    return rows


def time_of_day_experiment(df: pd.DataFrame, bursts: pd.Series, n_boot: int) -> dict:
    """Does the (assumed) hour of day add anything? Logistic Regression (class weights, alpha 10), with and
    without hour_sin/hour_cos, everything else identical.

    Main check - inside the chronological TRAINING rows only: fit on day 1, evaluate on the rest of the
    training period (night 2 included). No validation or test label is used.
    Secondary check - the random split (fit on train, evaluate on validation); optimistic, because its
    validation frauds mostly share bursts with training frauds.
    Expected beforehand: with about a dozen bursts the answer will probably be 'no clear difference'.
    """
    def run(fit_rows: pd.DataFrame, eval_rows: pd.DataFrame, label: str) -> dict:
        y_eval = eval_rows[TARGET].to_numpy()
        if fit_rows[TARGET].sum() < 2 or y_eval.sum() < 2:
            return {"label": label, "skipped": "too few frauds"}
        out = {"label": label, "fit": _scope(fit_rows, bursts), "evaluate": _scope(eval_rows, bursts)}
        sorted_scores = {}
        for feature_set in ("base", "base_plus_time"):
            c = Candidate(f"logreg_weights_alpha10_{feature_set}", "Logistic Regression", "experiment", "class weights",
                          (("alpha", 10.0),), feature_set)
            model, _, _ = fit_candidate(c, fit_rows)
            s = risk_scores(model, feature_frame(eval_rows, feature_set))
            sorted_scores[feature_set] = me.SortedScores(y_eval, s)
            out[f"pr_auc_{feature_set}"] = _ap(y_eval, s)
        plan = me.BurstBootstrap(y_eval, bursts.loc[eval_rows.index].to_numpy(), n_boot=n_boot, seed=RS + 2)
        diffs = [sorted_scores["base_plus_time"].ap_roc(w)[0] - sorted_scores["base"].ap_roc(w)[0]
                 for w in (plan.counts(b) for b in range(plan.n_boot))]
        lo, hi = me.percentile_interval(diffs)
        out.update({"difference": out["pr_auc_base_plus_time"] - out["pr_auc_base"], "difference_low": lo, "difference_high": hi,
                    "verdict": "helps" if lo is not None and lo > 0 else "hurts" if hi is not None and hi < 0 else "no clear difference"})
        return out

    train = df[df[PRIMARY_SPLIT] == "train"]
    day1 = train["Time"] < 86_400
    random_parts = _parts(df, SECONDARY_SPLIT)
    return {"main": run(train[day1], train[~day1], "chronological training rows: fit on day 1, evaluate on day 2 (to hour 33)"),
            "secondary": run(random_parts["train"], random_parts["validation"], "random split: fit on train, evaluate on validation")}


def eda_feature_directions(df: pd.DataFrame) -> pd.DataFrame | None:
    """Phase 3's feature ranking on the modelling view (rows that are train in BOTH splits)."""
    sample = modelling_sample(df)
    if int(sample[TARGET].sum()) < MIN_MODELLING_FRAUDS:
        return None
    return feature_separation(sample)


def permutation_importance_table(model, part: pd.DataFrame, block: list[str], n_repeats: int,
                                 seed: int = RS) -> pd.DataFrame:
    """How much validation PR-AUC drops when one feature's values are shuffled (its link to the label is
    broken). Also shuffles the EDA's strongest, strongly correlated features TOGETHER as one block: one at a
    time, the others would stand in for it and its importance would look smaller than it is."""
    X = feature_frame(part)
    y = part[TARGET].to_numpy()
    base = _ap(y, risk_scores(model, X))
    rng = np.random.default_rng(seed)
    groups = [[c] for c in X.columns] + ([block] if block else [])
    rows = []
    for group in groups:
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            perm = rng.permutation(len(X))
            shuffled[group] = X[group].to_numpy()[perm]
            drops.append(base - _ap(y, risk_scores(model, shuffled)))
        drops = np.asarray(drops)
        rows.append({"feature": " + ".join(group) if len(group) > 1 else group[0], "is_block": len(group) > 1,
                     "pr_auc_drop_mean": float(drops.mean()), "pr_auc_drop_sd": float(drops.std(ddof=1)) if n_repeats > 1 else 0.0,
                     "share_of_repeats_with_drop": float((drops > 0).mean())})
    return pd.DataFrame(rows).sort_values("pr_auc_drop_mean", ascending=False, kind="stable").reset_index(drop=True)


def logistic_coefficients(model, directions: pd.DataFrame | None) -> pd.DataFrame | None:
    """Coefficients of a fitted Logistic Regression pipeline (on standardised features), with Phase 3's
    direction for comparison. A sign that disagrees with the EDA usually means correlated features are
    sharing the signal - it is flagged, not interpreted."""
    if not isinstance(model, Pipeline) or not isinstance(model.named_steps.get("model"), LogisticRegression):
        return None
    names = model.named_steps["prepare"].get_feature_names_out()
    coef = pd.DataFrame({"feature": names, "coefficient": model.named_steps["model"].coef_[0]})
    if directions is not None:
        d = directions["direction"] if "direction" in directions.columns else None
        coef["eda_direction"] = coef["feature"].map(d) if d is not None else None
        model_dir = np.where(coef["coefficient"] > 0, "higher in fraud", "lower in fraud")
        coef["agrees_with_eda"] = np.where(coef["eda_direction"].isna(), None, coef["eda_direction"] == model_dir)
    return coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Saving, loading and the reusable prediction function
# ---------------------------------------------------------------------------
def library_versions() -> dict:
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}


def save_bundle(bundle: dict, path: Path = MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


REQUIRED_BUNDLE_KEYS = ("model", "model_name", "features", "feature_set", "threshold", "training_period", "versions")


def load_model(path: str | Path = MODEL_PATH) -> dict:
    """Load the saved model bundle (model + threshold + description). Only load files you created
    yourself: unpickling a file from an unknown source can run arbitrary code."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run  python -m src.fraud_detection  first.")
    bundle = joblib.load(path)
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"{path.name} is not a fraud-model bundle (missing {missing}).")
    running = library_versions()
    changed = [f"{lib} {saved} -> {running.get(lib)}" for lib, saved in bundle["versions"].items()
               if lib != "python" and running.get(lib) != saved]
    if changed:
        warnings.warn(f"Model saved with different library versions ({'; '.join(changed)}): scores may differ slightly, "
                      "so alerts near the threshold can change.", stacklevel=2)
    return bundle


def predict_transactions(transactions: pd.DataFrame, bundle: dict | None = None, threshold: float | None = None) -> pd.DataFrame:
    """Score transactions with the saved model.

    Input : a DataFrame with the model's feature columns (V1..V28 and Amount). Extra columns are ignored.
            The actual label (Class), if present, is NOT used.
    Output: one row per input row (same index) with
              transaction_id         (copied if the input has it)
              risk_score             0-1, higher = more suspicious (a ranking; not calibrated as a probability)
              decision_threshold     the cut-off used
              predicted_fraud        1 = ALERT for manual review (a prediction, not confirmed fraud)
              in_training_period     (only if the input has Time) True if the row falls inside the period the
                                     model was trained on - its score is then not an honest out-of-sample score;
                                     <NA> when Time is missing (unknown, so not claimed to be out-of-sample)
    """
    bundle = bundle if bundle is not None else load_model()
    if not isinstance(transactions, pd.DataFrame):
        raise TypeError("transactions must be a pandas DataFrame.")
    features = list(bundle["features"])
    missing = [c for c in features if c not in transactions.columns]
    if missing:
        raise KeyError(f"Missing input columns: {missing}")
    t = float(bundle["threshold"] if threshold is None else threshold)
    if not 0 <= t <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    X = transactions[features]
    if len(X):
        # An empty batch (e.g. a query that returned no rows) may have untyped columns; only real rows are checked.
        non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
        if non_numeric:
            raise TypeError(f"Columns must be numeric: {non_numeric}")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("Inputs contain missing or infinite values.")
        if (X["Amount"] < 0).any():
            raise ValueError("Amount cannot be negative.")
    scores = risk_scores(bundle["model"], X.astype(float)) if len(X) else np.empty(0)
    out = pd.DataFrame(index=transactions.index)
    if "transaction_id" in transactions.columns:
        out["transaction_id"] = transactions["transaction_id"]
    out["risk_score"] = scores.astype(float)
    out["decision_threshold"] = t
    out["predicted_fraud"] = (scores >= t).astype("int64")
    if "Time" in transactions.columns:
        time = pd.to_numeric(transactions["Time"], errors="coerce")
        flag = (time <= bundle["training_period"]["max_time_seconds"]).astype("boolean")
        flag[time.isna()] = pd.NA
        out["in_training_period"] = flag
    return out


def prediction_rows(model_name: str, column: str, parts: dict[str, pd.DataFrame], scores: dict[str, np.ndarray],
                    threshold: float) -> pd.DataFrame:
    """Out-of-sample predictions in the layout of the model_predictions table, plus a `part` column so that
    Phase 6 can choose bands on validation rows and report on test rows only."""
    frames = []
    for part in ("validation", "test"):
        s = np.clip(scores[part], 0, 1)
        frames.append(pd.DataFrame({"model_name": model_name, "split_column": DB_SPLIT_NAMES[column], "part": part,
                                    "transaction_id": parts[part]["transaction_id"].to_numpy(), "risk_score": s,
                                    "decision_threshold": threshold, "predicted_fraud": (s >= threshold).astype("int64")}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 7. The whole Phase 5 run
# ---------------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot serialise {type(obj)}")


def _clean(obj):
    """Replace NaN/inf by None everywhere so the JSON is strictly valid."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _records(frame: pd.DataFrame | None) -> list[dict] | None:
    if frame is None:
        return None
    clean = frame.astype(object)
    return clean.where(pd.notna(clean), None).to_dict("records")


def save_scores(artifacts: dict, path: Path = SCORES_PATH) -> Path:
    """Store every out-of-sample score array with its transaction ids (keys: '<split>__<part>__<name>')."""
    arrays = {}
    for column, parts in artifacts["df_parts"].items():
        for part in ("validation", "test"):
            arrays[f"{column}__{part}__transaction_id"] = parts[part]["transaction_id"].to_numpy()
            for name, scores in artifacts["scores"][column][part].items():
                arrays[f"{column}__{part}__{name}"] = np.asarray(scores)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def _output_paths(custom_data: bool, save: bool, **paths) -> dict:
    """Where to write. The real project files are the defaults ONLY for the real data: a run on a DataFrame passed
    in (tests, experiments) must name every output path, so it can never overwrite the real outputs."""
    defaults = {"model_path": MODEL_PATH, "metadata_path": METADATA_PATH, "predictions_path": PREDICTIONS_PATH,
                "results_path": RESULTS_PATH, "scores_path": SCORES_PATH, "report_path": None, "figures_dir": None}
    if save and custom_data:
        missing = [k for k, v in paths.items() if v is None]
        if missing:
            raise ValueError(f"run_modelling got its own DataFrame: pass every output path explicitly (missing {missing}) "
                             "so the real project files are not overwritten.")
    return {k: (Path(v) if v is not None else defaults[k]) for k, v in paths.items()}


def _deployable_threshold(t: float, what: str) -> float:
    """A threshold that is saved or written next to predictions must lie in [0, 1] (the schema's CHECK)."""
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"{what} threshold {t!r} is outside [0, 1]: more rows tie at the top score than the alert budget "
                         "allows, so the budget cannot be met. Choose a larger budget.")
    return float(t)


def run_modelling(df: pd.DataFrame | None = None, candidates: list[Candidate] | None = None, n_boot: int = N_BOOT,
                  permutation_repeats: int = PERMUTATION_REPEATS, save: bool = True,
                  model_path: Path | None = None, metadata_path: Path | None = None,
                  predictions_path: Path | None = None, results_path: Path | None = None,
                  scores_path: Path | None = None,
                  report_path: Path | None = None, figures_dir: Path | None = None, log=print) -> tuple[dict, dict]:
    """Train, compare, choose, test once, save. Returns (results, artifacts).

    ``results`` is JSON-ready; ``artifacts`` holds the fitted models and score arrays (for charts and the
    notebook). Smaller ``n_boot`` / ``candidates`` are only for tests on small synthetic data; a run on a
    DataFrame passed in must give every output path (see ``_output_paths``)."""
    started = time.perf_counter()
    out = _output_paths(df is not None, save, model_path=model_path, metadata_path=metadata_path,
                        predictions_path=predictions_path, results_path=results_path, scores_path=scores_path,
                        report_path=report_path, figures_dir=figures_dir)
    source_md5 = None
    if df is None:
        df = load_processed_data()
        source_md5 = file_md5(PROCESSED_PATH)
    candidates = candidates or candidate_list()
    by_name = {c.name: c for c in candidates}
    bursts = me.global_burst_ids(df)
    usable = df[~df["is_exact_duplicate"]]
    reference_prevalence = float(usable[TARGET].mean())
    results: dict = {"protocol": {"fingerprint": protocol_fingerprint(candidates), "alert_budgets_per_1000": ALERT_BUDGETS,
                                  "primary_budget_per_1000": PRIMARY_BUDGET, "non_inferiority_margin": NON_INFERIORITY_MARGIN,
                                  "family_order": FAMILY_ORDER, "significance": SIGNIFICANCE, "n_boot": n_boot, "seed": RS,
                                  "ci_level": CI_LEVEL, "fpr_points": FPR_POINTS,
                                  "reference_prevalence": reference_prevalence,
                                  "burst_gap_seconds": me.BURST_GAP_SECONDS,
                                  "all_bursts": int(bursts.max() + 1) if (bursts >= 0).any() else 0},
                     "candidates": [asdict(c) | {"settings": c.settings} for c in candidates], "versions": library_versions(),
                     "data_md5": source_md5}
    artifacts: dict = {"models": {}, "scores": {}}

    # ---- A. chronological split: fit everything on train, compare on validation --------------------
    parts = _parts(df, PRIMARY_SPLIT)
    results["scope"] = {PRIMARY_SPLIT: {p: _scope(parts[p], bursts) for p in parts}}
    val, y_val = parts["validation"], parts["validation"][TARGET].to_numpy()
    val_scores, fit_info = {}, {}
    for c in candidates:
        model, seconds, messages = fit_candidate(c, parts["train"])
        artifacts["models"][(PRIMARY_SPLIT, c.name)] = model
        val_scores[c.name] = risk_scores(model, feature_frame(val, c.feature_set))
        fit_info[c.name] = {"seconds": seconds, "warnings": messages}
        log(f"  [{PRIMARY_SPLIT}] {c.name:28s} fitted in {seconds:6.1f}s  validation PR-AUC {_ap(y_val, val_scores[c.name]):.3f}")
    plan_val = me.BurstBootstrap(y_val, bursts.loc[val.index].to_numpy(), n_boot=n_boot, seed=RS)
    table, extra = compare_on_validation(y_val, val["Amount"].to_numpy(dtype=float), val_scores, candidates, plan_val)
    table["fit_seconds"] = table["name"].map(lambda n: fit_info[n]["seconds"])
    selection = extra["selection"]
    chosen = by_name[selection["chosen_config"]]
    chosen_model = artifacts["models"][(PRIMARY_SPLIT, chosen.name)]
    log(f"  chosen: {chosen.name} ({selection['decided_by']})")

    choice = threshold_choices(y_val, val_scores[chosen.name], plan_val)
    thresholds = choice["thresholds"]
    val_alerts = {k: me.threshold_metrics(y_val, val_scores[chosen.name], t)["alerts_per_1000"] for k, t in thresholds.items()}
    validation_points = {k: me.threshold_metrics(y_val, val_scores[chosen.name], t, val["Amount"]) for k, t in thresholds.items()}

    # Break-even view on validation (selection set): extra fraud value caught per extra alert.
    ss_val = me.SortedScores(y_val, val_scores[chosen.name], val["Amount"].to_numpy(dtype=float))
    val_amounts = val["Amount"].to_numpy(dtype=float)
    break_even, previous, previous_caught = [], None, np.zeros(len(val), dtype=bool)
    for budget in (1, 2, 5, 10, 20):
        t_budget = ss_val.budget_threshold(budget)
        m = me.threshold_metrics(y_val, val_scores[chosen.name], t_budget, val["Amount"])
        caught = (val_scores[chosen.name] >= t_budget) & (y_val == 1)
        newly_caught = caught & ~previous_caught
        row = {"alerts_per_1000_budget": budget, "alerts": m["alerts"], "frauds_caught": m["tp"],
               "fraud_value_caught": m["fraud_value_caught"],
               "value_per_alert": m["fraud_value_caught"] / m["alerts"] if m["alerts"] else None,
               "extra_frauds": int(newly_caught.sum()) if previous is not None else None,
               "largest_extra_fraud": (float(val_amounts[newly_caught].max())
                                       if previous is not None and newly_caught.any() else None)}
        if previous is not None and m["alerts"] > previous["alerts"]:
            row["extra_value_per_extra_alert"] = ((m["fraud_value_caught"] - previous["fraud_value_caught"])
                                                  / (m["alerts"] - previous["alerts"]))
        break_even.append(row)
        previous, previous_caught = row, caught

    # ---- B. the ONE look at the chronological test rows ------------------------------------------------
    test = parts["test"]
    test_scores = risk_scores(chosen_model, feature_frame(test, chosen.feature_set))
    test_eval = evaluate_frozen(test, test_scores, thresholds, bursts, reference_prevalence, n_boot, val_alerts)
    test_eval["scope"] = results["scope"][PRIMARY_SPLIT]["test"]
    models_time = {n: artifacts["models"][(PRIMARY_SPLIT, n)] for n in ("always_legitimate", "rule_amount_le1_or_gt500", "logreg_v14_only")
                   if (PRIMARY_SPLIT, n) in artifacts["models"]}
    val_baselines = baselines = None
    if len(models_time) == 3:
        val_baselines = baselines_on(val, models_time, extra["budget_thresholds"], val_scores[chosen.name])
        rule_rate_val = max(val_baselines["rule_amount_le1_or_gt500"]["alerts_per_1000"], 1e-9)
        t_rule_val = me.threshold_for_budget(val_scores[chosen.name], rule_rate_val)      # chosen on validation
        baselines = baselines_on(test, models_time, extra["budget_thresholds"], test_scores, rule_matched_threshold=t_rule_val)
    artifacts["scores"][PRIMARY_SPLIT] = {"validation": val_scores, "test": {chosen.name: test_scores}}
    log(f"  test scored once: PR-AUC {test_eval['ranking']['pr_auc']:.3f}")

    results[PRIMARY_SPLIT] = {
        "validation_table": _records(table), "selection": selection, "fit": fit_info,
        "chosen": asdict(chosen) | {"settings": chosen.settings}, "thresholds": thresholds,
        "threshold_stability": choice["stability_90pct"], "validation_operating_points": validation_points,
        "break_even_validation": break_even, "test": test_eval, "baselines_test": baselines, "baselines_validation": val_baselines,
        "imbalance_comparison": imbalance_comparison(table, extra["ap_draws"], extra["names"], extra["stat_draws"]["recall"]),
        "family_budget_comparison": family_budget_comparison(table, selection, extra["names"], extra["stat_draws"]["recall"], y_val),
        "reliability_validation": me.reliability_table(y_val, val_scores[chosen.name]).to_dict("records"),
        "score_totals": {"validation": {"sum_risk_score": float(val_scores[chosen.name].sum()), "actual_frauds": int(y_val.sum())},
                         "test": {"sum_risk_score": float(test_scores.sum()), "actual_frauds": int(test[TARGET].sum())}},
        "validation_value_concentration": me.value_concentration(y_val, val["Amount"]),
    }

    # ---- C. random split, AFTER the chronological choice is frozen -------------------------------------
    rparts = _parts(df, SECONDARY_SPLIT)
    results["scope"][SECONDARY_SPLIT] = {p: _scope(rparts[p], bursts) for p in rparts}
    selectable = [c for c in candidates if c.role == "selectable"]
    r_val, ry_val = rparts["validation"], rparts["validation"][TARGET].to_numpy()
    r_scores = {}
    for c in selectable:
        model, seconds, _ = fit_candidate(c, rparts["train"])
        artifacts["models"][(SECONDARY_SPLIT, c.name)] = model
        r_scores[c.name] = risk_scores(model, feature_frame(r_val, c.feature_set))
        log(f"  [{SECONDARY_SPLIT}] {c.name:28s} fitted in {seconds:6.1f}s  validation PR-AUC {_ap(ry_val, r_scores[c.name]):.3f}")
    r_plan = me.BurstBootstrap(ry_val, bursts.loc[r_val.index].to_numpy(), n_boot=n_boot, seed=RS)
    r_table, r_extra = compare_on_validation(ry_val, r_val["Amount"].to_numpy(dtype=float), r_scores, selectable, r_plan)
    r_model = artifacts["models"][(SECONDARY_SPLIT, chosen.name)]
    r_choice = threshold_choices(ry_val, r_scores[chosen.name], r_plan)
    r_val_alerts = {k: me.threshold_metrics(ry_val, r_scores[chosen.name], t)["alerts_per_1000"]
                    for k, t in r_choice["thresholds"].items()}
    r_test = rparts["test"]
    r_test_scores = risk_scores(r_model, feature_frame(r_test, chosen.feature_set))
    r_eval = evaluate_frozen(r_test, r_test_scores, r_choice["thresholds"], bursts, reference_prevalence, n_boot, r_val_alerts)
    r_eval["scope"] = results["scope"][SECONDARY_SPLIT]["test"]
    train_bursts = set(bursts.loc[rparts["train"].index][rparts["train"][TARGET] == 1].tolist())
    test_fraud_bursts = bursts.loc[r_test.index][r_test[TARGET] == 1]
    shared = int(test_fraud_bursts.isin(train_bursts).sum())
    night = (np.floor(r_test["Time"].to_numpy(dtype=float) / 3600) % 24) < 6
    night_day = {}
    for label, mask in (("night (00:00-05:59, assumed clock)", night), ("day (06:00-23:59, assumed clock)", ~night)):
        sub = r_test[mask]
        m = me.threshold_metrics(sub[TARGET], r_test_scores[mask], r_choice["thresholds"][f"budget_{PRIMARY_BUDGET}"], sub["Amount"])
        night_day[label] = {"rows": int(len(sub)), **me.burst_summary(sub[TARGET].to_numpy(), bursts.loc[sub.index].to_numpy()),
                            "alerts_per_1000": m["alerts_per_1000"], "recall": m["recall"], "precision": m["precision"]}
    artifacts["scores"][SECONDARY_SPLIT] = {"validation": r_scores, "test": {chosen.name: r_test_scores}}
    results[SECONDARY_SPLIT] = {
        "like_for_like": {"config": chosen.name, "thresholds": r_choice["thresholds"],
                          "threshold_stability": r_choice["stability_90pct"], "test": r_eval},
        "would_have_chosen": r_extra["selection"], "validation_table": _records(r_table),
        "test_frauds_sharing_a_burst_with_training_frauds": shared, "test_frauds": int(r_test[TARGET].sum()),
        "night_day_test": night_day,
    }
    log(f"  random split like-for-like test PR-AUC {r_eval['ranking']['pr_auc']:.3f}")

    # ---- D. experiments that change nothing above ------------------------------------------------------
    results["time_of_day_experiment"] = time_of_day_experiment(df, bursts, n_boot)
    directions = eda_feature_directions(df)
    block = list(directions.sort_values("ks_rank").index[:IMPORTANCE_BLOCK_SIZE]) if directions is not None else []
    block = [b for b in block if b in FEATURE_SETS["base"]]
    importance = permutation_importance_table(chosen_model, val, block, permutation_repeats)
    results["importance"] = {"permutation_validation": _records(importance), "block": block,
                             "repeats": permutation_repeats,
                             "eda_ranking": None if directions is None else
                             _records(directions.reset_index().rename(columns={"index": "feature"})[["feature", "ks_rank", "direction"]].head(10)),
                             "logistic_coefficients": _records(logistic_coefficients(chosen_model, directions))}
    log("  experiments done")

    # ---- E. the deployable bundle and the hand-off to Phase 6 ------------------------------------------
    family_key = FAMILY_KEYS.get(chosen.family, chosen.family.lower().replace(" ", "_"))
    model_name = f"{family_key}_time_{MODEL_VERSION}"
    random_name = f"{family_key}_random_{MODEL_VERSION}"
    train_rows = parts["train"]
    training_period = {"split_column": PRIMARY_SPLIT, "part": "train", "rows": int(len(train_rows)),
                       "frauds": int(train_rows[TARGET].sum()), "max_time_seconds": float(train_rows["Time"].max()),
                       "max_elapsed_hour": float(train_rows["Time"].max() / 3600),
                       "refit_on_validation": False}
    primary_threshold = _deployable_threshold(thresholds[f"budget_{PRIMARY_BUDGET}"], "The saved model's")
    random_threshold = _deployable_threshold(r_choice["thresholds"][f"budget_{PRIMARY_BUDGET}"], "The random-split model's")
    holdout = pd.concat([parts["validation"], parts["test"]])
    contract = {
        "dashboard_rows": f"model_predictions rows with split_column = '{DB_SPLIT_NAMES[PRIMARY_SPLIT]}' and model_name = '{model_name}'",
        "choose_bands_and_thresholds_on": "part = 'validation' only",
        "report_performance_and_exposure_on": "part = 'test' only (scored once; never used to choose anything)",
        "part_in_the_database": (f"the model_predictions table has no part column: derive it with JOIN transactions t USING "
                                 f"(transaction_id) and t.{DB_SPLIT_NAMES[PRIMARY_SPLIT]} = 'validation' (or 'test')"),
        "risk_score_meaning": ("ranking score in [0, 1], higher = more suspicious; no calibration step was done, so only its "
                               "ORDER is used (see the reliability check in reports/model_performance.md)"),
        "forbidden": ["multiplying risk_score by anything or adding it up - e.g. risk_score x amount summed as money "
                      "('expected loss'), or the sum of risk_score used as an expected number of frauds",
                      "calling an alert 'fraud'", "choosing a threshold or band from test rows",
                      "scoring training-period rows and calling the scores out-of-sample"],
        "allowed": ["ranking transactions by risk_score",
                    "within the alerts (or within one validation-defined risk band), reviewing larger amounts first - "
                    "this brings money into the order without using the score's scale",
                    "bands defined by validation alert rates or validation score quantiles"],
        "coverage": {"rows": int(len(holdout)), "frauds": int(holdout[TARGET].sum()),
                     "fraud_value": float(holdout.loc[holdout[TARGET] == 1, "Amount"].sum()),
                     "all_rows": int(len(df)), "all_frauds": int(df[TARGET].sum()),
                     "all_fraud_value": float(df.loc[df[TARGET] == 1, "Amount"].sum()),
                     "elapsed_hours": [results["scope"][PRIMARY_SPLIT]["validation"]["first_hour"],
                                       results["scope"][PRIMARY_SPLIT]["test"]["last_hour"]]},
        "comparison_rows": f"split_column = '{DB_SPLIT_NAMES[SECONDARY_SPLIT]}' (model '{random_name}') is an optimistic comparison only",
    }
    results["deployed"] = {"model_name": model_name, "random_split_model_name": random_name, "candidate": chosen.name,
                           "family": chosen.family, "threshold": primary_threshold,
                           "threshold_rule": f"alert budget of {PRIMARY_BUDGET} per 1,000 transactions, chosen on validation",
                           "operating_points": thresholds, "training_period": training_period, "phase6_contract": contract}
    results["runtime_seconds"] = time.perf_counter() - started
    results = _clean(results)

    predictions = pd.concat([
        prediction_rows(model_name, PRIMARY_SPLIT, parts, {"validation": val_scores[chosen.name], "test": test_scores}, primary_threshold),
        prediction_rows(random_name, SECONDARY_SPLIT, rparts, {"validation": r_scores[chosen.name], "test": r_test_scores},
                        random_threshold),
    ], ignore_index=True)
    artifacts.update({"predictions": predictions, "chosen_name": chosen.name, "importance": importance,
                      "validation_table": table, "df_parts": {PRIMARY_SPLIT: parts, SECONDARY_SPLIT: rparts}})

    bundle = {"model": chosen_model, "model_name": model_name, "candidate": asdict(chosen) | {"settings": chosen.settings},
              "feature_set": chosen.feature_set, "features": FEATURE_SETS[chosen.feature_set], "threshold": primary_threshold,
              "operating_points": thresholds, "training_period": training_period, "versions": library_versions(),
              "protocol_fingerprint": results["protocol"]["fingerprint"], "data_md5": source_md5,
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notes": "risk_score is a ranking score (not calibrated as a probability); predicted_fraud = alert for manual review"}
    artifacts["bundle"] = bundle
    if save:
        model_path, metadata_path, predictions_path = out["model_path"], out["metadata_path"], out["predictions_path"]
        results_path, scores_path = out["results_path"], out["scores_path"]
        save_bundle(bundle, model_path)
        metadata = {k: v for k, v in bundle.items() if k != "model"}
        metadata.update({"validation": {"pr_auc": float(table.set_index("name").at[chosen.name, "pr_auc"]),
                                        "note": "selection set - optimistic"},
                         "test": {"pr_auc": test_eval["ranking"]["pr_auc"], "roc_auc": test_eval["ranking"]["roc_auc"],
                                  "primary_operating_point": {k: test_eval["operating_points"][f"budget_{PRIMARY_BUDGET}"].get(k)
                                                              for k in ("alerts_per_1000", "recall", "precision", "tp", "fp", "fn", "tn")},
                                  "scope": test_eval["scope"]},
                         "phase6_contract": contract})
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metadata_path).write_text(json.dumps(_clean(metadata), indent=2, default=_json_default), encoding="utf-8")
        Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(predictions_path, index=False)
        save_scores(artifacts, scores_path)
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        Path(results_path).write_text(json.dumps(results, indent=2, default=_json_default), encoding="utf-8")
        from src import model_report   # imported here: charts need matplotlib, the model code does not
        model_report.write_report(results, artifacts, report_path=out["report_path"], figures_dir=out["figures_dir"])
    return results, artifacts


def main() -> None:
    print("Phase 5 - training and comparing fraud models (this takes a while)...")
    results, _ = run_modelling()
    d = results["deployed"]
    test = results[PRIMARY_SPLIT]["test"]
    op = test["operating_points"][f"budget_{PRIMARY_BUDGET}"]
    print(f"\nChosen model: {d['model_name']} ({results[PRIMARY_SPLIT]['selection']['decided_by']})")
    print(f"Test (chronological, scored once): PR-AUC {test['ranking']['pr_auc']:.3f}; at {PRIMARY_BUDGET} alerts per 1,000: "
          f"{op['tp']} of {op['tp'] + op['fn']} actual frauds alerted, {op['fp']} false alarms")
    print(f"Saved {MODEL_PATH.relative_to(config.PROJECT_ROOT)}, {RESULTS_PATH.relative_to(config.PROJECT_ROOT)}, "
          f"{PREDICTIONS_PATH.relative_to(config.PROJECT_ROOT)} and reports/model_performance.md "
          f"in {results['runtime_seconds'] / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
