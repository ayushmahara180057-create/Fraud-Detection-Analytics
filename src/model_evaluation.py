"""
How good is a fraud model?  Metrics, threshold choice and honest uncertainty.

Vocabulary used everywhere in this project
------------------------------------------
* ``actual`` / ``y_true``   the HISTORICAL label from the data (Class: 1 = fraud, 0 = legitimate).
* ``risk_score``            what a model outputs for a transaction, between 0 and 1. Higher = more suspicious.
                            It is used as a RANKING score. No calibration step is done, and class weights /
                            SMOTE can push scores upwards, so "0.7" must not be read as "70% chance of fraud"
                            unless a reliability check (``reliability_table``) supports it.
* ``threshold``             the cut-off: a transaction is an ALERT (``predicted_fraud`` = 1) when
                            risk_score >= threshold. In this project an alert means "send to manual
                            review" - it is a prediction, never confirmed fraud and not an automatic decline.

The four outcomes of an alert decision, in banking terms
--------------------------------------------------------
* True positive  (TP)  fraud that raised an alert          -> an analyst can stop it (if the review is in time).
* False negative (FN)  fraud that raised NO alert          -> the money is likely lost; chargebacks, an unhappy customer.
* False positive (FP)  legitimate payment that raised one  -> analyst time is spent; if the bank calls or blocks
                                                              the card, a genuine customer is inconvenienced.
* True negative  (TN)  legitimate payment, no alert        -> nothing happens (the normal case).
The data shows only the counts and amounts. It does NOT show review cost, customer friction,
recoveries or who bears a loss - those stay assumptions and are never turned into money figures here.

Why not accuracy?  Only about 0.17% of transactions are fraud, so a "model" that never raises an
alert is 99.8% accurate and catches nothing. Precision, recall, F1, PR-AUC and ROC-AUC look at the
fraud class directly; the confusion matrix shows all four outcomes.

Honest uncertainty (beginner note)
----------------------------------
Frauds arrive in BURSTS (several attempts minutes apart, probably the same attacker). Catching or
missing one burst moves recall by many points at once, so the frauds are not independent cases.
The bootstrap below therefore resamples whole bursts (with ``global_burst_ids``), not single rows,
and every interval is printed next to the number of frauds AND bursts it rests on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config
from src.eda import BURST_GAP_SECONDS, fraud_bursts

FEW_BURSTS = 20   # with fewer independent bursts than this, percentile intervals are flagged as approximate


def _as_arrays(y_true, scores, amounts=None):
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"y_true has {y.size} values but scores has {s.size}.")
    if y.size == 0:
        raise ValueError("No rows to evaluate.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 (legitimate) and 1 (fraud).")
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or infinite values.")
    a = None
    if amounts is not None:
        a = np.asarray(amounts, dtype=np.float64).ravel()
        if a.shape != y.shape:
            raise ValueError(f"amounts has {a.size} values but y_true has {y.size}.")
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("amounts must be finite and not negative.")
    return y, s, a


def _div(numerator: float, denominator: float) -> float | None:
    """A ratio, or None when it is undefined (for example precision when there are no alerts)."""
    return float(numerator / denominator) if denominator else None


def confusion_counts(y_true, predicted) -> dict[str, int]:
    """TN, FP, FN, TP for 0/1 actual labels and 0/1 predictions."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.asarray(predicted, dtype=np.int64).ravel()
    if y.shape != p.shape:
        raise ValueError("y_true and predicted have different lengths.")
    return {"tn": int(((y == 0) & (p == 0)).sum()), "fp": int(((y == 0) & (p == 1)).sum()),
            "fn": int(((y == 1) & (p == 0)).sum()), "tp": int(((y == 1) & (p == 1)).sum())}


def threshold_metrics(y_true, scores, threshold: float, amounts=None) -> dict:
    """Everything that depends on the alert decision (risk_score >= threshold).

    ``amounts`` (optional) adds money-based measures: how much of the actual fraud VALUE the
    alerts would have caught. Undefined ratios (e.g. precision with no alerts) are None, not 0.
    """
    y, s, a = _as_arrays(y_true, scores, amounts)
    predicted = (s >= threshold).astype(np.int64)
    c = confusion_counts(y, predicted)
    tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
    out = {
        "threshold": float(threshold), "rows": int(y.size), "actual_frauds": int(tp + fn), **c,
        "alerts": int(tp + fp),
        "precision": _div(tp, tp + fp),            # of the alerts, how many were actual fraud
        "recall": _div(tp, tp + fn),               # of the actual frauds, how many raised an alert
        "f1": _div(2 * tp, 2 * tp + fp + fn),      # balance of precision and recall
        "accuracy": _div(tp + tn, y.size),         # shown only to explain why it misleads
        "specificity": _div(tn, tn + fp),          # of the legitimate payments, how many were left alone
        "alerts_per_1000": 1000 * (tp + fp) / y.size,
        "false_alarms_per_caught_fraud": _div(fp, tp),
    }
    if a is not None:
        fraud_value = float(a[y == 1].sum())
        caught_value = float(a[(y == 1) & (predicted == 1)].sum())
        out.update({"fraud_value": fraud_value, "fraud_value_caught": caught_value,
                    "fraud_value_missed": fraud_value - caught_value,
                    "fraud_value_caught_pct": _div(100 * caught_value, fraud_value)})
    return out


def ranking_metrics(y_true, scores) -> dict:
    """Threshold-free measures: how well the scores put actual frauds above legitimate payments.

    * ROC-AUC: chance that a random fraud scores higher than a random legitimate payment.
      With 99.8% legitimate rows it can look excellent even when alerts are mostly false.
    * PR-AUC (average precision): average precision over all recall levels. It focuses on the
      fraud class, so it is the main ranking metric here. A useless model scores about the
      fraud rate (``pr_auc_baseline``), not 0.5.
    """
    y, s, _ = _as_arrays(y_true, scores)
    both = 0 < y.sum() < y.size
    return {"roc_auc": float(roc_auc_score(y, s)) if both else None,
            "pr_auc": float(average_precision_score(y, s)) if y.sum() else None,
            "pr_auc_baseline": float(y.mean())}


def evaluate(y_true, scores, threshold: float, amounts=None) -> dict:
    """Ranking metrics + decision metrics in one dictionary."""
    return {**ranking_metrics(y_true, scores), **threshold_metrics(y_true, scores, threshold, amounts)}


def threshold_curve(y_true, scores, amounts=None) -> pd.DataFrame:
    """Precision, recall, F1 and alert counts at EVERY possible threshold (each distinct score).

    Row k means "alert on every transaction whose score is >= score_k". Sorted from the
    strictest threshold (fewest alerts) to the loosest. ``next_lower_score`` is the next
    distinct score below, used to place the final cut-off half-way between the two.
    """
    y, s, a = _as_arrays(y_true, scores, amounts)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    distinct, first = np.unique(-s_sorted, return_index=True)       # distinct scores, high -> low
    last = np.r_[first[1:], s_sorted.size] - 1                      # last row of each tie block
    tp = np.cumsum(y_sorted)[last]
    alerts = last + 1
    fp = alerts - tp
    total_fraud = int(y.sum())
    curve = pd.DataFrame({"score": -distinct, "alerts": alerts, "tp": tp, "fp": fp,
                          "fn": total_fraud - tp, "tn": (y.size - total_fraud) - fp})
    with np.errstate(divide="ignore", invalid="ignore"):
        curve["precision"] = tp / alerts
        curve["recall"] = tp / total_fraud if total_fraud else np.nan
        curve["f1"] = 2 * tp / (2 * tp + fp + (total_fraud - tp))
    if a is not None:
        value = np.cumsum(np.where(y_sorted == 1, a[order], 0.0))[last]
        curve["fraud_value_caught"] = value
        curve["fraud_value_missed"] = float(a[y == 1].sum()) - value
    curve["next_lower_score"] = np.r_[-distinct[1:], np.nan]
    return curve


# ---------------------------------------------------------------------------
# Choosing a threshold (always on VALIDATION rows)
# ---------------------------------------------------------------------------
def _cut_below(score: float, next_lower: float) -> float:
    """Half-way between the last score we alert on and the next lower score (same decisions on the
    rows used to choose it, a little margin for new rows)."""
    return float(score) if np.isnan(next_lower) else float((score + next_lower) / 2)


def threshold_for_budget(scores, alerts_per_1000: float) -> float:
    """The threshold that raises at most ``alerts_per_1000`` alerts per 1,000 transactions.

    Uses no labels: a review team's capacity decides how many alerts it can handle, and the model's
    scores decide which transactions fill that capacity. Tied scores are kept together, so the
    budget is never exceeded; if even the top score is shared by too many rows, nothing is alerted.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("scores must be a non-empty array of finite numbers.")
    if not alerts_per_1000 > 0:
        raise ValueError("alerts_per_1000 must be positive.")
    curve = threshold_curve(np.zeros(s.size, dtype=np.int64), s)
    allowed = alerts_per_1000 * s.size / 1000
    fits = curve.index[curve["alerts"] <= allowed + 1e-9]
    if len(fits) == 0:
        return float(np.nextafter(s.max(), np.inf))       # no alerts at all
    k = fits[-1]
    return _cut_below(curve.at[k, "score"], curve.at[k, "next_lower_score"])


def threshold_max_f1(y_true, scores) -> float:
    """The threshold with the highest F1 on these rows (ties -> the strictest, i.e. fewest alerts).
    A statistical reference point: F1 weighs a missed fraud and a false alarm equally."""
    curve = threshold_curve(y_true, scores)
    if curve["tp"].iloc[-1] == 0:
        raise ValueError("No actual frauds in these rows - F1 is undefined.")
    k = int(np.nanargmax(curve["f1"].to_numpy()))           # first maximum = strictest threshold
    return _cut_below(curve.at[k, "score"], curve.at[k, "next_lower_score"])


def recall_at_fpr(y_true, scores, max_fpr: float) -> float | None:
    """Highest recall reachable while the false-positive RATE (false alarms / legitimate rows) stays
    <= max_fpr. Unlike precision, this does not depend on how common fraud is in the evaluated rows."""
    y, s, _ = _as_arrays(y_true, scores)
    n_fraud, n_legit = int(y.sum()), int((y == 0).sum())
    if n_fraud == 0 or n_legit == 0:
        return None
    curve = threshold_curve(y, s)
    ok = curve["fp"] / n_legit <= max_fpr + 1e-12
    return float((curve.loc[ok, "tp"].max() if ok.any() else 0) / n_fraud)


def precision_at_prevalence(recall: float | None, fpr: float | None, prevalence: float) -> float | None:
    """Precision this operating point WOULD have if fraud were ``prevalence`` common.

    Precision rises mechanically with the fraud rate, so comparing precision across row sets with
    different fraud rates (0.100% vs 0.130% vs 0.167% here) mixes model quality with base rate.
    """
    if recall is None or fpr is None:
        return None
    hit, false = recall * prevalence, fpr * (1 - prevalence)
    return _div(hit, hit + false)


# ---------------------------------------------------------------------------
# Bursts and the burst bootstrap
# ---------------------------------------------------------------------------
def global_burst_ids(df: pd.DataFrame, gap_seconds: float = BURST_GAP_SECONDS) -> pd.Series:
    """Burst id for every fraud row (-1 for legitimate rows and for extra duplicate copies).

    Computed ONCE on all non-duplicate frauds of the whole file. Computing it inside a holdout would
    cut real bursts apart (their other members sit in train) and make frauds look more independent
    than they are.
    """
    ids = pd.Series(-1, index=df.index, dtype="int64", name="burst_id")
    keep = df[config.TARGET_COLUMN].to_numpy() == 1
    if "is_exact_duplicate" in df.columns:
        keep &= ~df["is_exact_duplicate"].to_numpy(dtype=bool)
    if keep.any():
        ids.iloc[np.flatnonzero(keep)] = fraud_bursts(df["Time"].to_numpy()[keep], gap_seconds)
    return ids


def kish_effective_n(cluster_sizes) -> float:
    """Effective number of independent cases when cases come in clusters of these sizes
    (equals the number of clusters when they are all the same size)."""
    m = np.asarray(cluster_sizes, dtype=float)
    return float(m.sum() ** 2 / (m ** 2).sum()) if m.size else 0.0


def burst_summary(y_true, burst_ids) -> dict:
    """How many frauds, how many independent bursts, and the effective sample size."""
    y = np.asarray(y_true, dtype=np.int64)
    b = np.asarray(burst_ids, dtype=np.int64)[y == 1]
    sizes = np.unique(b, return_counts=True)[1]
    return {"frauds": int(y.sum()), "bursts": int(sizes.size), "effective_n": kish_effective_n(sizes),
            "largest_burst": int(sizes.max()) if sizes.size else 0,
            "intervals_approximate": bool(sizes.size < FEW_BURSTS)}


class BurstBootstrap:
    """Resampling plan for one set of rows (e.g. the time-split validation rows).

    Each resample draws, with replacement, as many fraud BURSTS as there are bursts (whole bursts,
    so attempts by the same attacker stay together) and as many legitimate rows as there are
    legitimate rows. It is expressed as a count per row (how often the row was drawn), so every
    metric is a weighted metric and every model is evaluated on exactly the same resamples
    (a PAIRED comparison). Resample b is generated from the seed (seed, b): reproducible, and
    nothing large has to be stored.
    """

    def __init__(self, y_true, burst_ids, n_boot: int = 2000, seed: int = config.RANDOM_STATE):
        y = np.asarray(y_true, dtype=np.int64).ravel()
        b = np.asarray(burst_ids, dtype=np.int64).ravel()
        if y.shape != b.shape:
            raise ValueError("y_true and burst_ids have different lengths.")
        if ((y == 1) & (b < 0)).any():
            raise ValueError("Every fraud row needs a burst id (>= 0).")
        self.n, self.n_boot, self.seed = y.size, int(n_boot), int(seed)
        self.legit = np.flatnonzero(y == 0)
        fraud = np.flatnonzero(y == 1)
        _, inverse = np.unique(b[fraud], return_inverse=True)
        self.fraud_rows = fraud
        self.fraud_burst = inverse                       # 0..n_bursts-1 for each fraud row
        self.n_bursts = int(inverse.max()) + 1 if fraud.size else 0

    def counts(self, b: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, int(b)])
        w = np.zeros(self.n, dtype=np.float64)
        if self.legit.size:
            w[self.legit] = np.bincount(rng.integers(0, self.legit.size, self.legit.size), minlength=self.legit.size)
        if self.n_bursts:
            drawn = np.bincount(rng.integers(0, self.n_bursts, self.n_bursts), minlength=self.n_bursts)
            w[self.fraud_rows] = drawn[self.fraud_burst]
        return w

    def leave_one_burst_out(self) -> list[np.ndarray]:
        """One weight vector per burst, with that burst removed (a jackknife)."""
        out = []
        for k in range(self.n_bursts):
            w = np.ones(self.n)
            w[self.fraud_rows[self.fraud_burst == k]] = 0
            out.append(w)
        return out


class SortedScores:
    """One model's scores on one set of rows, pre-sorted so that weighted metrics (bootstrap
    resamples) cost one pass over the data instead of a full re-sort."""

    def __init__(self, y_true, scores, amounts=None):
        y, s, a = _as_arrays(y_true, scores, amounts)
        order = np.argsort(-s, kind="stable")
        self.y = y[order]
        self.s = s[order]
        self.a = a[order] if a is not None else None
        self.order = order
        distinct, first = np.unique(-self.s, return_index=True)
        self.block_end = np.r_[first[1:], self.s.size] - 1
        self.block_score = -distinct
        self.next_lower = np.r_[-distinct[1:], np.nan]

    def _sorted(self, w):
        return np.ones(self.s.size) if w is None else np.asarray(w, dtype=np.float64)[self.order]

    def cumulative(self, w=None):
        """Weighted true-positive and false-positive totals at every distinct threshold."""
        ws = self._sorted(w)
        tp = np.cumsum(ws * self.y)[self.block_end]
        fp = np.cumsum(ws * (1 - self.y))[self.block_end]
        return tp, fp

    def ap_roc(self, w=None) -> tuple[float, float]:
        """Weighted average precision (= sklearn average_precision_score) and ROC-AUC (trapezoid)."""
        tp, fp = self.cumulative(w)
        pos, neg = tp[-1], fp[-1]
        if pos <= 0:
            return np.nan, np.nan
        recall = tp / pos
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
        if neg <= 0:
            return ap, np.nan
        tpr, fpr = np.r_[0.0, recall], np.r_[0.0, fp / neg]
        roc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
        return ap, roc

    def budget_threshold(self, alerts_per_1000: float, w=None) -> float:
        ws = self._sorted(w)
        alerts = np.cumsum(ws)[self.block_end]
        fits = np.flatnonzero(alerts <= alerts_per_1000 * ws.sum() / 1000 + 1e-9)
        if fits.size == 0:
            return float(np.nextafter(self.block_score[0], np.inf))
        k = fits[-1]
        return _cut_below(self.block_score[k], self.next_lower[k])

    def f1_threshold(self, w=None) -> float:
        tp, fp = self.cumulative(w)
        pos = tp[-1]
        if pos <= 0:
            return np.nan
        f1 = 2 * tp / (2 * tp + fp + (pos - tp))
        k = int(np.nanargmax(f1))
        return _cut_below(self.block_score[k], self.next_lower[k])

    def at_threshold(self, threshold: float, w=None) -> dict:
        """Weighted decision metrics at a fixed threshold."""
        ws = self._sorted(w)
        alert = self.s >= threshold
        tp = float((ws * self.y * alert).sum())
        fp = float((ws * (1 - self.y) * alert).sum())
        pos, total = float((ws * self.y).sum()), float(ws.sum())
        out = {"recall": _div(tp, pos), "precision": _div(tp, tp + fp), "f1": _div(2 * tp, tp + fp + pos),
               "alerts_per_1000": 1000 * (tp + fp) / total if total else None}
        if self.a is not None:
            value = float((ws * self.y * self.a).sum())
            out["fraud_value_caught_pct"] = _div(100 * float((ws * self.y * self.a * alert).sum()), value)
        return out


def percentile_interval(values, level: float = 0.95) -> tuple[float | None, float | None]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None, None
    tail = (1 - level) / 2 * 100
    return float(np.percentile(v, tail)), float(np.percentile(v, 100 - tail))


@dataclass
class Interval:
    estimate: float | None
    low: float | None
    high: float | None

    def as_dict(self) -> dict:
        return {"estimate": self.estimate, "low": self.low, "high": self.high}


def bootstrap_threshold_metrics(scored: SortedScores, threshold: float, plan: BurstBootstrap,
                                level: float = 0.95) -> dict[str, dict]:
    """Burst-bootstrap intervals for the decision metrics of one model at a FIXED threshold, plus
    PR-AUC and ROC-AUC. Returns {metric: {"estimate", "low", "high"}}."""
    draws: dict[str, list] = {}
    for b in range(plan.n_boot):
        w = plan.counts(b)
        ap, roc = scored.ap_roc(w)
        row = {"pr_auc": ap, "roc_auc": roc, **scored.at_threshold(threshold, w)}
        for k, v in row.items():
            draws.setdefault(k, []).append(v)
    point = {"pr_auc": scored.ap_roc()[0], "roc_auc": scored.ap_roc()[1], **scored.at_threshold(threshold)}
    return {k: Interval(point.get(k), *percentile_interval(v, level)).as_dict() for k, v in draws.items()}


def leave_one_burst_out_range(scored: SortedScores, threshold: float, plan: BurstBootstrap) -> dict[str, dict]:
    """Smallest and largest value of each headline metric when ONE burst is removed at a time."""
    values: dict[str, list] = {}
    for w in plan.leave_one_burst_out():
        ap, roc = scored.ap_roc(w)
        for k, v in {"pr_auc": ap, "roc_auc": roc, **scored.at_threshold(threshold, w)}.items():
            if v is not None and np.isfinite(v):
                values.setdefault(k, []).append(v)
    return {k: {"min": float(min(v)), "max": float(max(v))} for k, v in values.items()}


# ---------------------------------------------------------------------------
# Descriptive tables
# ---------------------------------------------------------------------------
def burst_table(y_true, scores, threshold: float, burst_ids, times, amounts) -> pd.DataFrame:
    """One row per fraud burst in these rows: size, frauds alerted, frauds that came BEFORE the first
    alert (a bank would act after the first alert, so later attempts are what review can stop),
    and the fraud value caught."""
    y = np.asarray(y_true, dtype=np.int64)
    frame = pd.DataFrame({"burst_id": np.asarray(burst_ids)[y == 1], "time": np.asarray(times, dtype=float)[y == 1],
                          "amount": np.asarray(amounts, dtype=float)[y == 1],
                          "alert": np.asarray(scores, dtype=float)[y == 1] >= threshold})
    rows = []
    for burst, g in frame.sort_values(["burst_id", "time"], kind="stable").groupby("burst_id", sort=True):
        alerts = g["alert"].to_numpy()
        first = int(np.argmax(alerts)) if alerts.any() else len(g)
        rows.append({"burst_id": int(burst), "first_hour": float(g["time"].min() / 3600), "frauds": len(g),
                     "frauds_alerted": int(alerts.sum()), "frauds_before_first_alert": first,
                     "fraud_value": float(g["amount"].sum()), "fraud_value_caught": float(g.loc[g["alert"], "amount"].sum())})
    return pd.DataFrame(rows, columns=["burst_id", "first_hour", "frauds", "frauds_alerted",
                                       "frauds_before_first_alert", "fraud_value", "fraud_value_caught"])


RELIABILITY_EDGES = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def reliability_table(y_true, scores, edges=RELIABILITY_EDGES) -> pd.DataFrame:
    """Average risk score vs ACTUAL fraud rate per score band. If the score were a probability the two
    would match, and ``sum_risk_score`` (the frauds a probability would predict) would match
    ``actual_frauds`` in every band - not just in total, where errors in opposite directions can cancel."""
    y, s, _ = _as_arrays(y_true, scores)
    band = pd.cut(s, bins=list(edges), include_lowest=True)
    frame = pd.DataFrame({"band": band, "y": y, "s": s})
    out = frame.groupby("band", observed=False).agg(rows=("y", "size"), actual_frauds=("y", "sum"),
                                                    mean_risk_score=("s", "mean"), sum_risk_score=("s", "sum"))
    out["actual_fraud_rate"] = out["actual_frauds"] / out["rows"].where(out["rows"] > 0)
    out.index = out.index.astype(str)
    return out.reset_index().rename(columns={"band": "risk_score_band"})


def largest_frauds(y_true, scores, threshold: float, amounts, transaction_ids, top: int = 5) -> pd.DataFrame:
    """The ``top`` largest actual frauds by amount, their risk score and whether they raised an alert."""
    y = np.asarray(y_true, dtype=np.int64)
    frame = pd.DataFrame({"transaction_id": np.asarray(transaction_ids)[y == 1], "amount": np.asarray(amounts, dtype=float)[y == 1],
                          "risk_score": np.asarray(scores, dtype=float)[y == 1]})
    frame["alerted"] = frame["risk_score"] >= threshold
    return frame.sort_values(["amount", "transaction_id"], ascending=[False, True]).head(top).reset_index(drop=True)


def value_concentration(y_true, amounts) -> dict:
    """How few frauds carry half of the fraud value (a warning that value metrics are fragile)."""
    a = np.sort(np.asarray(amounts, dtype=float)[np.asarray(y_true) == 1])[::-1]
    total = a.sum()
    if total <= 0:
        return {"fraud_value": 0.0, "frauds_for_half_of_value": None, "top5_share_pct": None}
    return {"fraud_value": float(total), "frauds_for_half_of_value": int(np.searchsorted(np.cumsum(a), total / 2) + 1),
            "top5_share_pct": float(100 * a[:5].sum() / total)}
