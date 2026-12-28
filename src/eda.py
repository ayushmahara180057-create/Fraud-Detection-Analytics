"""
Exploratory data analysis (EDA): business tables, feature signals and charts.

Run everything from the project root:

    python -m src.eda

It reads data/processed/transactions_clean.csv (from Phase 2) and writes:
    reports/figures/03_*.png      one chart per business question
    reports/eda_summary.json      every number behind the charts
    reports/eda_findings.md       the findings in plain English (generated, never hand-typed)

Two data scopes (beginner note - this is how leakage is avoided)
----------------------------------------------------------------
* BUSINESS VIEW - all 284,807 rows. Counts, amounts, exposure, time patterns and monitoring
  segments describe what happened. No modelling decision is taken from them.
* MODELLING VIEW - only rows that are training rows in BOTH Phase 2 splits (``split`` and
  ``time_split``). Anything that could steer model design (which features separate fraud,
  how features relate, which patterns justify a feature or a rule) is computed here, so no
  validation or test label of either evaluation influences the model.

Uncertainty (beginner note)
---------------------------
Frauds arrive in BURSTS (many within minutes). Textbook confidence intervals (Wilson) assume
every transaction is independent, so they come out too narrow for fraud data. Verdicts such
as "significantly riskier" therefore use an HOUR-LEVEL BOOTSTRAP: whole hours are resampled,
so a burst stays together. The ROBUST interval reported for a segment is the envelope (union)
of that bootstrap interval and the Wilson interval, so it is never narrower than either.

Vocabulary: ``Class`` is the ACTUAL historical label. "Fraud rate" here always means the
share of transactions labelled fraud - never a model prediction.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src import config
from src.data_loader import V_COLUMNS, load_processed_data
from src.plot_style import COLORS, INK, INK_SECONDARY, apply_style, save_figure

TARGET = config.TARGET_COLUMN
MODEL_FEATURES = V_COLUMNS + ["Amount"]
NEUTRAL_BAR = "#9c9c9c"   # for quantities that describe BOTH classes (not a class colour)

# Amount bands, fixed round numbers (not tuned to the data). Right-closed: (1, 10] = "more than 1, up to 10".
AMOUNT_BAND_EDGES = [-np.inf, 0, 1, 10, 50, 100, 500, 1000, np.inf]
AMOUNT_BAND_LABELS = ["0 (zero)", ">0 to 1", ">1 to 10", ">10 to 50", ">50 to 100", ">100 to 500",
                      ">500 to 1,000", ">1,000"]

# The data has no clock time. 00:00-05:59 is a conventional night window, fixed in advance; it
# is only meaningful IF the first transaction happened at midnight (an assumption). In the data,
# the quietest hours are elapsed hours 1-6 and 25-30, which largely overlap this window.
NIGHT_HOURS = tuple(range(0, 6))
SECONDS_PER_HOUR = 3600

N_HOUR_BOOTSTRAP = 2000      # resamples of whole hours (bursts stay together)
N_RANK_BOOTSTRAP = 500       # burst-level resamples for the stability of the feature ranking
BURST_GAP_SECONDS = 600      # a fraud at most 10 minutes after the previous one joins its burst (bursts can last longer)
MIN_MODELLING_FRAUDS = 10    # below this, feature statistics are meaningless
MIN_SEGMENT_FRAUDS = 5       # below this, no verdict is given for a segment (intervals are unreliable)

SUMMARY_PATH = config.REPORTS_DIR / "eda_summary.json"
FINDINGS_PATH = config.REPORTS_DIR / "eda_findings.md"

# Diverging colour scale for correlations: blue (negative) - grey (zero) - red (positive).
CORR_CMAP = LinearSegmentedColormap.from_list(
    "corr", ["#0f4a96", "#519ced", "#efefef", "#ee7172", "#b3292a"])


# ---------------------------------------------------------------------------
# Small statistical helpers
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% confidence interval for a proportion (Wilson score method).

    Assumes independent trials. For bursty fraud data it is too narrow - see
    the hour-level bootstrap functions below for the robust alternative.
    """
    if trials == 0:
        return None, None
    p = successes / trials
    denom = 1 + z ** 2 / trials
    centre = (p + z ** 2 / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z ** 2 / (4 * trials ** 2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def noise_mean_abs_r(n: int) -> float:
    """Average |correlation| expected from pure noise with n rows (about sqrt(2 / (pi * (n - 1))))."""
    return math.sqrt(2 / (math.pi * (n - 1))) if n > 1 else float("nan")


def _f(value, spec: str, suffix: str = "") -> str:
    """Format a number for text, or 'n/a' when it is missing (None / NaN)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:{spec}}{suffix}"


def _pct(numerator: float, denominator: float) -> float | None:
    return float(numerator) / float(denominator) * 100 if denominator else None


def _verdict(low: float | None, high: float | None, reference: float = 1.0) -> str:
    """'higher' / 'lower' if the whole interval is above / below `reference`, else 'unclear'."""
    if low is None or high is None or np.isnan(low) or np.isnan(high):
        return "unclear"
    if low > reference:
        return "higher"
    if high < reference:
        return "lower"
    return "unclear"


# ---------------------------------------------------------------------------
# Data scopes and derived columns
# ---------------------------------------------------------------------------
def modelling_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that are TRAINING rows in both the random and the chronological split."""
    for col in ("split", "time_split"):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' missing - load the processed data from Phase 2.")
    return df[(df["split"] == "train") & (df["time_split"] == "train")]


def elapsed_hour(df: pd.DataFrame) -> pd.Series:
    return (df["Time"] // SECONDS_PER_HOUR).astype(int)


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """elapsed_hour (0-47), day (1 or 2) and hour_of_day_assumed (0-23, IF Time 0 was midnight)."""
    out = df.copy()
    out["elapsed_hour"] = elapsed_hour(out)
    out["day"] = np.where(out["Time"] >= 24 * SECONDS_PER_HOUR, 2, 1)
    out["hour_of_day_assumed"] = out["elapsed_hour"] % 24
    return out


def amount_band(amount: pd.Series) -> pd.Series:
    """Fixed amount bands as an ordered categorical. Negative amounts are rejected, not hidden."""
    if (amount < 0).any():
        raise ValueError("Negative amounts found - fix them (Phase 2 consistency checks) before banding.")
    return pd.cut(amount, bins=AMOUNT_BAND_EDGES, labels=AMOUNT_BAND_LABELS, right=True)


# ---------------------------------------------------------------------------
# Hour-level bootstrap (robust to fraud bursts)
# ---------------------------------------------------------------------------
def _hour_counts(df: pd.DataFrame, mask: pd.Series | np.ndarray) -> pd.DataFrame:
    """Per elapsed hour: all transactions/frauds and those inside `mask`."""
    hours = elapsed_hour(df).to_numpy()
    fraud = (df[TARGET] == 1).to_numpy()
    mask = np.asarray(mask, dtype=bool)
    frame = pd.DataFrame({"hour": hours, "n": 1, "k": fraud.astype(int),
                          "n_in": mask.astype(int), "k_in": (mask & fraud).astype(int)})
    return frame.groupby("hour")[["n", "k", "n_in", "k_in"]].sum()


def lift_interval_hour_bootstrap(df: pd.DataFrame, mask, n_boot: int = N_HOUR_BOOTSTRAP,
                                 random_state: int = config.RANDOM_STATE) -> tuple[float | None, float | None]:
    """95% interval for a segment's lift (its fraud rate / overall fraud rate), resampling whole hours.

    Because the overall rate is a weighted average of the segment and everything else,
    lift > 1 is the same as "the segment is riskier than the rest".
    """
    counts = _hour_counts(df, mask).to_numpy(dtype=float)
    if counts[:, 2].sum() == 0 or counts[:, 1].sum() == 0:
        return None, None
    rng = np.random.default_rng(random_state)
    idx = rng.integers(0, len(counts), size=(n_boot, len(counts)))
    sums = counts[idx].sum(axis=1)                       # n_boot x 4: n, k, n_in, k_in
    with np.errstate(divide="ignore", invalid="ignore"):
        lifts = (sums[:, 3] / sums[:, 2]) / (sums[:, 1] / sums[:, 0])
    lifts = lifts[np.isfinite(lifts)]
    if len(lifts) == 0:
        return None, None
    return float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))


def ratio_interval_hour_bootstrap(df: pd.DataFrame, mask_a, mask_b, n_boot: int = N_HOUR_BOOTSTRAP,
                                  random_state: int = config.RANDOM_STATE) -> tuple[float | None, float | None]:
    """95% interval for (fraud rate in group A) / (fraud rate in group B), resampling whole hours."""
    a, b = _hour_counts(df, mask_a), _hour_counts(df, mask_b)
    counts = np.column_stack([a["n_in"], a["k_in"], b["n_in"], b["k_in"]]).astype(float)
    if counts[:, 1].sum() == 0 or counts[:, 3].sum() == 0:
        return None, None
    rng = np.random.default_rng(random_state)
    sums = counts[rng.integers(0, len(counts), size=(n_boot, len(counts)))].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = (sums[:, 1] / sums[:, 0]) / (sums[:, 3] / sums[:, 2])
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) == 0:
        return None, None
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


# ---------------------------------------------------------------------------
# Business view
# ---------------------------------------------------------------------------
def kpis(df: pd.DataFrame) -> dict:
    """Headline numbers. 'Fraud amount' = total amount of transactions labelled fraud: the
    historical EXPOSURE if every fraudulent amount was lost (recoveries/chargebacks unknown)."""
    fraud = df[TARGET] == 1
    unique = ~df["is_exact_duplicate"] if "is_exact_duplicate" in df.columns else pd.Series(True, index=df.index)
    return {
        "transactions": int(len(df)),
        "fraud_transactions": int(fraud.sum()),
        "fraud_rate_pct": _pct(fraud.sum(), len(df)),
        "total_amount": float(df["Amount"].sum()),
        "fraud_amount": float(df.loc[fraud, "Amount"].sum()),
        "fraud_share_of_value_pct": _pct(df.loc[fraud, "Amount"].sum(), df["Amount"].sum()),
        "fraud_amount_mean": float(df.loc[fraud, "Amount"].mean()) if fraud.any() else None,
        "fraud_amount_median": float(df.loc[fraud, "Amount"].median()) if fraud.any() else None,
        "legit_amount_mean": float(df.loc[~fraud, "Amount"].mean()) if (~fraud).any() else None,
        "legit_amount_median": float(df.loc[~fraud, "Amount"].median()) if (~fraud).any() else None,
        "fraud_transactions_dedup": int((fraud & unique).sum()),
        "fraud_amount_dedup": float(df.loc[fraud & unique, "Amount"].sum()),
    }


def rate_table(df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """For each group: transactions, frauds, fraud rate with a Wilson 95% CI (assumes independent
    transactions), lift vs the overall rate, and the group's share of all frauds and fraud value."""
    fraud = df[TARGET] == 1
    # reset_index keeps the dtype: for amount bands that is an ORDERED categorical, so the
    # table comes out in band order (0, >0 to 1, ...) rather than alphabetical order.
    work = pd.DataFrame({"group": groups.reset_index(drop=True), "fraud": fraud.to_numpy(),
                         "fraud_amount": np.where(fraud, df["Amount"], 0.0)})
    t = work.groupby("group", observed=False, sort=True).agg(
        transactions=("fraud", "size"), frauds=("fraud", "sum"), fraud_amount=("fraud_amount", "sum"))
    overall = fraud.mean() if len(df) else 0
    total_frauds, total_value = fraud.sum(), work["fraud_amount"].sum()
    ci = [wilson_interval(int(k), int(n)) for k, n in zip(t["frauds"], t["transactions"])]
    t["fraud_rate_pct"] = np.where(t["transactions"] > 0, t["frauds"] / t["transactions"].clip(lower=1) * 100, np.nan)
    t["ci_low_pct"] = [lo * 100 if lo is not None else np.nan for lo, _ in ci]
    t["ci_high_pct"] = [hi * 100 if hi is not None else np.nan for _, hi in ci]
    t["lift"] = t["fraud_rate_pct"] / (overall * 100) if overall else np.nan
    t["share_of_frauds_pct"] = t["frauds"] / total_frauds * 100 if total_frauds else np.nan
    t["share_of_fraud_value_pct"] = t["fraud_amount"] / total_value * 100 if total_value else np.nan
    t["frauds"] = t["frauds"].astype(int)
    return t


def amount_band_table(df: pd.DataFrame) -> pd.DataFrame:
    """Q: Which amount ranges are riskiest per transaction, and where is the money lost?"""
    return rate_table(df, amount_band(df["Amount"]))


def exact_one_check(df: pd.DataFrame) -> dict:
    """Inside the '>0 to 1' band: amounts of exactly 1.00 versus amounts strictly between 0 and 1.

    POST-HOC: this split was noticed after the bands were fixed (during review), so it is a
    hypothesis to test on new data, not a confirmed pattern. Per-group intervals are Wilson
    (independence assumed); the rate RATIO also gets an hour-level bootstrap interval."""
    out = {}
    exactly = df["Amount"] == 1.0
    between = (df["Amount"] > 0) & (df["Amount"] < 1)
    for name, mask in (("exactly_1", exactly), ("between_0_and_1", between)):
        n, k = int(mask.sum()), int(df.loc[mask, TARGET].sum())
        lo, hi = wilson_interval(k, n)
        out[name] = {"transactions": n, "frauds": k, "fraud_rate_pct": _pct(k, n),
                     "ci_low_pct": None if lo is None else lo * 100, "ci_high_pct": None if hi is None else hi * 100}
    a, b = out["exactly_1"]["fraud_rate_pct"], out["between_0_and_1"]["fraud_rate_pct"]
    out["rate_ratio"] = a / b if (a is not None and b) else None
    out["rate_ratio_ci_low"], out["rate_ratio_ci_high"] = (
        ratio_interval_hour_bootstrap(df, exactly.to_numpy(), between.to_numpy()) if "Time" in df.columns else (None, None))
    return out


def hourly_table(df: pd.DataFrame) -> pd.DataFrame:
    """Q: When does fraud happen? One row per elapsed hour (0 to the last hour).
    Hours with no transactions get 0 counts but NaN (unknown) rates - never a fake 0%."""
    hours = elapsed_hour(df)
    t = rate_table(df, hours)
    if len(hours) == 0:
        return t
    t = t.reindex(range(int(hours.max()) + 1))
    for col in ("transactions", "frauds", "fraud_amount", "share_of_frauds_pct", "share_of_fraud_value_pct"):
        t[col] = t[col].fillna(0)
    t["transactions"] = t["transactions"].astype(int)
    t["frauds"] = t["frauds"].astype(int)
    return t


def hour_of_day_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud rate by ASSUMED clock hour (both days pooled). Valid only if Time 0 was midnight."""
    return rate_table(df, elapsed_hour(df) % 24)


def quiet_hours_comparison(hourly: pd.DataFrame, quantile: float = 0.25, n_boot: int = N_HOUR_BOOTSTRAP,
                           random_state: int = config.RANDOM_STATE) -> dict:
    """Compare the quietest hours (volume in the bottom `quantile` of hours that HAVE transactions)
    with all other hours.

    Defined generically (bottom quarter by volume), not by looking at fraud. The rate ratio gets a
    stratified hour-level bootstrap interval; 'direction' is 'higher' / 'lower' / 'unclear' from it.
    Fraud COUNTS per hour are also reported for each day separately, because a pooled count can
    hide that the two nights behaved differently.
    """
    h = hourly[hourly["transactions"] > 0]
    if h.empty:
        return {"quiet_hours": [], "direction": "unclear", "rate_ratio": None}
    threshold = h["transactions"].quantile(quantile)
    quiet = h["transactions"] <= threshold
    out: dict = {"quantile": quantile, "volume_threshold": float(threshold), "quiet_hours": [int(x) for x in h.index[quiet]]}
    for name, mask in (("quiet", quiet), ("other", ~quiet)):
        n, k = int(h.loc[mask, "transactions"].sum()), int(h.loc[mask, "frauds"].sum())
        lo, hi = wilson_interval(k, n)
        n_hours = int(mask.sum())
        out[name] = {"hours": n_hours, "transactions": n, "frauds": k, "fraud_rate_pct": _pct(k, n),
                     "ci_low_pct": None if lo is None else lo * 100, "ci_high_pct": None if hi is None else hi * 100,
                     "transactions_per_hour": n / n_hours if n_hours else None,
                     "frauds_per_hour": k / n_hours if n_hours else None}
    q, o = out["quiet"], out["other"]
    out["rate_ratio"] = q["fraud_rate_pct"] / o["fraud_rate_pct"] if (q["fraud_rate_pct"] is not None and o["fraud_rate_pct"]) else None
    out["volume_ratio"] = (q["transactions_per_hour"] / o["transactions_per_hour"]
                           if q["transactions_per_hour"] and o["transactions_per_hour"] else None)
    out["fraud_count_ratio"] = (q["frauds_per_hour"] / o["frauds_per_hour"]
                                if q["frauds_per_hour"] is not None and o["frauds_per_hour"] else None)

    # stratified hour bootstrap of the rate ratio (quiet hours resampled among quiet, others among others)
    rng = np.random.default_rng(random_state)
    qa, oa = h.loc[quiet, ["transactions", "frauds"]].to_numpy(float), h.loc[~quiet, ["transactions", "frauds"]].to_numpy(float)
    if len(qa) and len(oa):
        qs = qa[rng.integers(0, len(qa), size=(n_boot, len(qa)))].sum(axis=1)
        os_ = oa[rng.integers(0, len(oa), size=(n_boot, len(oa)))].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (qs[:, 1] / qs[:, 0]) / (os_[:, 1] / os_[:, 0])
        ratios = ratios[~np.isnan(ratios)]      # keep +inf (no frauds in busier hours) - it is evidence too
        # non-interpolating percentiles: interpolating between two infinite values would give NaN
        lo, hi = ((float(np.percentile(ratios, 2.5, method="lower")), float(np.percentile(ratios, 97.5, method="higher")))
                  if len(ratios) else (None, None))
    else:
        lo, hi = None, None
    finite = lambda v: v if v is not None and math.isfinite(v) else None       # JSON cannot hold infinity
    out["rate_ratio_ci_low"], out["rate_ratio_ci_high"] = finite(lo), finite(hi)
    # Is there enough data to see a difference? A side says nothing when it has few frauds AND few
    # would be expected if both sides shared one pooled rate (e.g. 0 seen where 1 was expected).
    # 0 seen where ~20 were expected, or 10 seen where 1 was expected, IS evidence.
    pooled = (q["frauds"] + o["frauds"]) / max(q["transactions"] + o["transactions"], 1)
    out["expected_frauds_if_equal"] = {"quiet": q["transactions"] * pooled, "other": o["transactions"] * pooled}
    enough = all(max(side["frauds"], out["expected_frauds_if_equal"][name]) >= MIN_SEGMENT_FRAUDS
                 for name, side in (("quiet", q), ("other", o)))
    out["direction"] = _verdict(lo, hi) if enough else "too few frauds"

    # fraud counts per hour, day by day
    per_day = {}
    for day, hours_of_day in ((1, h.index < 24), (2, h.index >= 24)):
        qd, od = quiet & hours_of_day, ~quiet & hours_of_day
        if qd.any() and od.any():
            per_day[f"day_{day}"] = {
                "quiet_frauds_per_hour": float(h.loc[qd, "frauds"].mean()),
                "other_frauds_per_hour": float(h.loc[od, "frauds"].mean()),
                "fraud_count_ratio": (float(h.loc[qd, "frauds"].mean() / h.loc[od, "frauds"].mean())
                                      if h.loc[od, "frauds"].mean() else None),
            }
    out["per_day"] = per_day
    return out


def fraud_value_concentration(df: pd.DataFrame, top_shares=(0.05, 0.10, 0.20)) -> tuple[pd.DataFrame, dict]:
    """Q: How concentrated is fraud exposure? Frauds sorted from largest to smallest amount;
    returns the cumulative share of fraud value against the share of fraud transactions."""
    amounts = np.sort(df.loc[df[TARGET] == 1, "Amount"].to_numpy())[::-1]
    if len(amounts) == 0 or amounts.sum() == 0:
        return pd.DataFrame(columns=["share_of_frauds_pct", "share_of_fraud_value_pct"]), {}
    curve = pd.DataFrame({
        "share_of_frauds_pct": np.arange(1, len(amounts) + 1) / len(amounts) * 100,
        "share_of_fraud_value_pct": amounts.cumsum() / amounts.sum() * 100,
    })
    summary = {}
    for share in top_shares:
        k = max(1, math.ceil(share * len(amounts)))
        summary[f"top_{round(share * 100)}pct"] = {
            "frauds": k, "share_of_fraud_value_pct": float(curve["share_of_fraud_value_pct"].iloc[k - 1]),
            "smallest_amount_in_group": float(amounts[k - 1])}
    return curve, summary


DATA_QUALITY_SEGMENTS = ("Exact duplicate record (extra copy)",)


def segment_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Monitoring segments chosen from common fraud-monitoring logic (tiny, zero and large amounts,
    night hours) and from Phase 2 observations (duplicates, repeated features). They were NOT found by
    searching many candidate segments for the highest lift. They overlap - one transaction can be in several."""
    hour_of_day = elapsed_hour(df) % 24
    masks = {
        "All transactions": pd.Series(True, index=df.index),
        "Amount = 0": df["Amount"] == 0,
        "Amount > 0 and <= 1": (df["Amount"] > 0) & (df["Amount"] <= 1),
        "Amount > 500": df["Amount"] > 500,
        "Night 00:00-05:59 (assumed clock)": hour_of_day.isin(NIGHT_HOURS),
        "Day 06:00-23:59 (assumed clock)": ~hour_of_day.isin(NIGHT_HOURS),
    }
    if "feature_group_id" in df.columns:
        masks["Features repeat another transaction"] = df.groupby("feature_group_id")[TARGET].transform("size") > 1
    if "is_exact_duplicate" in df.columns:
        masks["Exact duplicate record (extra copy)"] = df["is_exact_duplicate"].astype(bool)
    return masks


def segment_table(df: pd.DataFrame, n_boot: int = N_HOUR_BOOTSTRAP) -> pd.DataFrame:
    """Q: Which transaction patterns deserve extra monitoring?

    Per segment: fraud rate with a Wilson CI (assumes independence), lift vs overall, and a
    ROBUST interval for the lift = the envelope (union) of the hour-level bootstrap interval and
    the Wilson-based interval: its lower end is the lower of the two, its upper end the higher.
    The bootstrap alone breaks down when a segment has (almost) no frauds - every resample then
    has none, giving a fake 0-0 interval - so a segment needs MIN_SEGMENT_FRAUDS frauds before
    any verdict ('higher' / 'lower' / 'unclear'); otherwise its verdict is 'too few frauds'.
    'kind' separates monitoring patterns from data-quality signals.
    """
    rows = []
    overall = df[TARGET].mean() * 100 if len(df) else 0
    fraud_total = df[TARGET].sum()
    value_total = df.loc[df[TARGET] == 1, "Amount"].sum()
    for name, mask in segment_masks(df).items():
        part = df[mask.to_numpy()]
        n, k = len(part), int(part[TARGET].sum())
        lo, hi = wilson_interval(k, n)
        lift = (_pct(k, n) / overall) if (n and overall) else None
        if name == "All transactions":
            robust_lo, robust_hi = 1.0, 1.0
            verdict = "baseline"
        else:
            b_lo, b_hi = lift_interval_hour_bootstrap(df, mask.to_numpy(), n_boot=n_boot) if n else (None, None)
            w_lo = lo * 100 / overall if (lo is not None and overall) else None
            w_hi = hi * 100 / overall if (hi is not None and overall) else None
            lows = [v for v in (b_lo, w_lo) if v is not None]
            highs = [v for v in (b_hi, w_hi) if v is not None]
            robust_lo, robust_hi = (min(lows) if lows else None), (max(highs) if highs else None)
            verdict = "too few frauds" if k < MIN_SEGMENT_FRAUDS else _verdict(robust_lo, robust_hi)
        rows.append({
            "segment": name, "kind": "data quality" if name in DATA_QUALITY_SEGMENTS else "monitoring",
            "transactions": n, "frauds": k,
            "fraud_rate_pct": _pct(k, n), "ci_low_pct": None if lo is None else lo * 100,
            "ci_high_pct": None if hi is None else hi * 100, "lift": lift,
            "lift_robust_low": robust_lo, "lift_robust_high": robust_hi, "verdict": verdict,
            "significantly_higher": verdict == "higher", "significantly_lower": verdict == "lower",
            "share_of_frauds_pct": _pct(k, fraud_total),
            "fraud_amount": float(part.loc[part[TARGET] == 1, "Amount"].sum()),
            "share_of_fraud_value_pct": _pct(part.loc[part[TARGET] == 1, "Amount"].sum(), value_total),
        })
    return pd.DataFrame(rows).set_index("segment")


def duplicate_record_stats(df: pd.DataFrame) -> dict:
    """Record-level view of exact duplicates: how many DISTINCT records were copied, and how many
    of those are fraud (counting each record once, not once per copy)."""
    content = config.EXPECTED_COLUMNS
    dup_rows = df[df.duplicated(subset=content, keep=False)]
    if dup_rows.empty:
        return {"duplicated_records": 0, "fraud_records": 0, "fraud_rate_pct": None}
    records = dup_rows.groupby(content, sort=False).size()
    fraud_records = int(np.asarray(records.index.get_level_values(TARGET), dtype=int).sum())
    lo, hi = wilson_interval(fraud_records, len(records))
    return {"duplicated_records": int(len(records)), "fraud_records": fraud_records,
            "fraud_rate_pct": _pct(fraud_records, len(records)),
            "ci_low_pct": None if lo is None else lo * 100, "ci_high_pct": None if hi is None else hi * 100}


# ---------------------------------------------------------------------------
# Modelling view (training rows of BOTH splits only)
# ---------------------------------------------------------------------------
def _ks_sorted(legit_sorted: np.ndarray, fraud_sorted: np.ndarray, legit_ecdf_at_legit: np.ndarray) -> float:
    """Two-sample KS statistic from sorted samples (same value as scipy.stats.ks_2samp)."""
    n_f = len(fraud_sorted)
    fraud_ecdf_at_legit = np.searchsorted(fraud_sorted, legit_sorted, side="right") / n_f
    legit_ecdf_at_fraud = np.searchsorted(legit_sorted, fraud_sorted, side="right") / len(legit_sorted)
    fraud_ecdf_at_fraud = np.searchsorted(fraud_sorted, fraud_sorted, side="right") / n_f
    return float(max(np.abs(legit_ecdf_at_legit - fraud_ecdf_at_legit).max(),
                     np.abs(legit_ecdf_at_fraud - fraud_ecdf_at_fraud).max()))


def feature_separation(sample: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Q: Which features distinguish fraud from legitimate transactions?

    ks         : Kolmogorov-Smirnov statistic - the largest gap between the two classes'
                 cumulative distributions (0 = identical, 1 = completely separated).
    auc        : single-feature ROC-AUC, folded so 0.5 = no signal and 1.0 = perfect.
    direction  : whether fraud tends to have LOWER or HIGHER values (by median).
    corr_with_class : point-biserial correlation (Pearson correlation with the 0/1 label).
    """
    features = features or MODEL_FEATURES
    fraud = sample[TARGET] == 1
    if fraud.sum() == 0 or (~fraud).sum() == 0:
        raise ValueError("The sample needs both fraud and legitimate rows.")
    rows = []
    for col in features:
        a, b = sample.loc[~fraud, col], sample.loc[fraud, col]
        raw_auc = roc_auc_score(fraud, sample[col])
        rows.append({
            "feature": col,
            "ks": float(ks_2samp(a, b).statistic),
            "auc": float(max(raw_auc, 1 - raw_auc)),
            "direction": "higher in fraud" if b.median() > a.median() else "lower in fraud",
            "median_legit": float(a.median()), "median_fraud": float(b.median()),
            "corr_with_class": float(np.corrcoef(sample[col], fraud.astype(float))[0, 1]),
        })
    out = pd.DataFrame(rows).set_index("feature").sort_values("ks", ascending=False)
    out["ks_rank"] = np.arange(1, len(out) + 1)
    out["auc_rank"] = out["auc"].rank(ascending=False, method="min").astype(int)
    return out


def fraud_bursts(times: np.ndarray, gap_seconds: float = BURST_GAP_SECONDS) -> np.ndarray:
    """Burst id for each fraud time: a new burst starts when the gap to the previous fraud
    (in time order) exceeds `gap_seconds`. Returned in the order of `times`."""
    times = np.asarray(times, dtype=float)
    order = np.argsort(times, kind="stable")
    new_burst = np.r_[True, np.diff(times[order]) > gap_seconds]
    ids = np.empty(len(times), dtype=int)
    ids[order] = np.cumsum(new_burst) - 1
    return ids


def ks_rank_stability(sample: pd.DataFrame, features: list[str] | None = None, n_boot: int = N_RANK_BOOTSTRAP,
                      random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """How stable is the KS ranking? Resample the frauds BURST by BURST (frauds minutes apart
    are not independent) and re-rank the features each time. Only frauds are resampled: they
    are the source of uncertainty, while the legitimate distribution rests on ~100,000 rows.

    Returns per feature: an integer 90% rank range (rank_p05 = 5th percentile rounded down,
    rank_p95 = 95th percentile rounded up) and how often it ranks first.
    """
    features = features or MODEL_FEATURES
    fraud = (sample[TARGET] == 1).to_numpy()
    rng = np.random.default_rng(random_state)
    bursts = fraud_bursts(sample.loc[fraud, "Time"].to_numpy())
    members = [np.flatnonzero(bursts == b) for b in range(bursts.max() + 1)]
    legit_sorted = {c: np.sort(sample.loc[~fraud, c].to_numpy()) for c in features}
    legit_ecdf = {c: np.searchsorted(v, v, side="right") / len(v) for c, v in legit_sorted.items()}
    fraud_values = {c: sample.loc[fraud, c].to_numpy() for c in features}
    ks = np.empty((n_boot, len(features)))
    for b in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(members), size=len(members))])
        for j, c in enumerate(features):
            ks[b, j] = _ks_sorted(legit_sorted[c], np.sort(fraud_values[c][pick]), legit_ecdf[c])
    ranks = (-ks).argsort(axis=1).argsort(axis=1) + 1           # 1 = highest KS in that resample
    return pd.DataFrame({"rank_p05": np.percentile(ranks, 5, axis=0, method="lower"),
                         "rank_p95": np.percentile(ranks, 95, axis=0, method="higher"),
                         "share_rank_1": (ranks == 1).mean(axis=0),
                         "fraud_bursts": len(members)}, index=features)


def close_behind_leader(separation: pd.DataFrame, stability: pd.DataFrame, top: int = 3) -> list[str]:
    """Features (other than the leader) whose 90% rank range reaches the top `top` places:
    they cannot be clearly separated from the features ranked 2nd to `top`."""
    return [f for f in separation.index[1:] if stability.loc[f, "rank_p05"] <= top]


def amount_feature_correlation(sample: pd.DataFrame) -> pd.Series:
    """Spearman (rank) correlation of Amount with each V feature. V1-V28 are uncorrelated with EACH
    OTHER, but not with Amount - the main correlation structure among the model inputs. Rank
    correlation is used because Amount is extremely skewed (Pearson would be driven by a few huge
    amounts) and because it is unchanged by the log transform the models apply to Amount."""
    corr = sample[V_COLUMNS].corrwith(sample["Amount"], method="spearman")
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def within_class_correlation(sample: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlation matrices of `features` computed separately for legitimate and fraud rows."""
    fraud = sample[TARGET] == 1
    return sample.loc[~fraud, features].corr(), sample.loc[fraud, features].corr()


def mean_abs_offdiag(corr: pd.DataFrame) -> float:
    values = corr.to_numpy(copy=True)
    upper = values[np.triu_indices(len(values), k=1)]
    return float(np.abs(upper).mean()) if len(upper) else float("nan")


def strong_fraud_correlation(mean_fraud: float, mean_legit: float, n_fraud: int) -> bool:
    """Is the within-fraud correlation clearly beyond noise AND clearly above the legitimate one?"""
    return bool(mean_fraud > 3 * noise_mean_abs_r(n_fraud) and mean_fraud > 2 * mean_legit)


# ---------------------------------------------------------------------------
# Charts (each answers one business question; titles state the computed answer)
# ---------------------------------------------------------------------------
QUIET_WORDS = {"higher": "higher", "lower": "lower", "unclear": "not clearly different",
               "too few frauds": "not assessable (too few frauds)"}


def _suptitle(fig, text, subtitle=None):
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, fontweight="semibold", color=INK)
    if subtitle:
        fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=9.5, color=INK_SECONDARY)


def _ref_vline(ax, x):
    ax.axvline(x, color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)


def _label_box():
    return dict(facecolor="white", edgecolor="none", pad=1)


def plot_amount_distribution(df: pd.DataFrame) -> plt.Figure:
    """Q: Do fraudulent transactions have different amounts from legitimate ones?"""
    fraud = df[TARGET] == 1
    positive = df["Amount"] > 0
    bins = np.logspace(-2, np.log10(df["Amount"].max() * 1.01), 60)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for label, mask, color in (("Legitimate", ~fraud, COLORS["legitimate"]), ("Fraud", fraud, COLORS["fraud"])):
        values = df.loc[mask & positive, "Amount"]
        weights = np.full(len(values), 100 / mask.sum())          # % of ALL transactions in that class
        ax.hist(values, bins=bins, weights=weights, histtype="step", linewidth=2, color=color, label=label)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.2f}" if x < 1 else f"{x:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Transaction amount (log scale; currency not stated in the source)")
    ax.set_ylabel("Share of the class's transactions")
    ax.legend(loc="upper right")
    share_le1 = {c: (df.loc[df[TARGET] == c, "Amount"] <= 1).mean() for c in (0, 1)}
    zero_frauds = int((fraud & ~positive).sum())
    _suptitle(fig, f"{share_le1[1]:.0%} of frauds are for 1.00 or less, against {share_le1[0]:.0%} of legitimate transactions",
              f"Amount distribution by actual label. Zero amounts cannot be drawn on a log scale: {int((~positive).sum()):,} "
              f"rows, including {zero_frauds} frauds that ARE counted in the title's percentage.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_amount_bands(bands: pd.DataFrame, overall_rate_pct: float) -> plt.Figure:
    """Q: Which amount ranges are riskiest per transaction, and where is the money lost?"""
    y = np.arange(len(bands))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    rate = bands["fraud_rate_pct"].to_numpy(dtype=float)
    lo, hi = bands["ci_low_pct"].to_numpy(dtype=float), bands["ci_high_pct"].to_numpy(dtype=float)
    ax1.barh(y, rate, height=0.4, color=COLORS["fraud"])
    ax1.errorbar(rate, y, xerr=[rate - lo, hi - rate], fmt="none", ecolor=INK_SECONDARY, elinewidth=1)
    for yi, (r, h) in enumerate(zip(rate, hi)):
        if np.isfinite(r):
            ax1.text(h + 0.04, yi, f"{r:.2f}%", va="center", color=INK, fontsize=9, bbox=_label_box())
    _ref_vline(ax1, overall_rate_pct)
    ax1.set_xlabel(f"dashed line = all transactions ({overall_rate_pct:.2f}%)")
    ax1.set_xlim(0, np.nanmax(hi) * 1.25)
    ax1.xaxis.set_major_formatter(PercentFormatter(decimals=1))
    ax1.set_title("Fraud rate (line = 95% CI, assumes independent transactions)", fontsize=10.5)

    value = bands["share_of_fraud_value_pct"].to_numpy(dtype=float)
    ax2.barh(y, value, height=0.4, color=COLORS["fraud"])
    for yi, v in enumerate(value):
        if np.isfinite(v):
            ax2.text(v + 0.8, yi, f"{v:.1f}%", va="center", color=INK, fontsize=9)
    ax2.set_xlim(0, np.nanmax(value) * 1.2)
    ax2.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax2.set_title("Share of total fraud value (exposure)", fontsize=10.5)

    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    ax1.set_yticks(y, bands.index.astype(str))
    ax1.invert_yaxis()
    ax1.set_ylabel("Transaction amount")

    riskiest = bands["fraud_rate_pct"].idxmax()
    costliest = bands["share_of_fraud_value_pct"].idxmax()
    big = bands.loc[AMOUNT_BAND_LABELS[-3:], "share_of_fraud_value_pct"].sum()   # the bands above 100
    subtitle = ("Counts and money point to different priorities. Bands are fixed round numbers."
                if riskiest != costliest else "The riskiest band is also where most fraud value sits.")
    _suptitle(fig, f"Riskiest per transaction: '{riskiest}' ({bands.loc[riskiest, 'fraud_rate_pct']:.2f}%). "
                   f"Amounts above 100 carry {big:.0f}% of fraud value", subtitle)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def plot_hourly_patterns(hourly: pd.DataFrame, overall_rate_pct: float, quiet: dict) -> plt.Figure:
    """Q: When does fraud happen? Volume, fraud count and fraud rate per elapsed hour."""
    hours = hourly.index.to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    panels = [
        (hourly["transactions"], COLORS["legitimate"], f"Transactions per hour (all; {100 - overall_rate_pct:.1f}% legitimate)",
         lambda v, _: f"{v / 1000:,.0f}K"),
        (hourly["frauds"], COLORS["fraud"], "Frauds per hour", lambda v, _: f"{v:,.0f}"),
        (hourly["fraud_rate_pct"], COLORS["fraud"], "Fraud rate (band = 95% CI, assumes independent transactions)",
         lambda v, _: f"{v:.1f}%"),
    ]
    for ax, (series, color, title, fmt) in zip(axes, panels):
        for start in (0, 24):   # assumed night hours on each day
            ax.axvspan(start - 0.5, start + 5.5, color="#f2f2f2", zorder=0, linewidth=0)
        ax.plot(hours, series.to_numpy(dtype=float), color=color, linewidth=2, marker="o", markersize=3.5)
        ax.set_title(title, fontsize=10.5)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt))
        ax.set_ylim(bottom=0)
    axes[2].fill_between(hours, hourly["ci_low_pct"].to_numpy(dtype=float), hourly["ci_high_pct"].to_numpy(dtype=float),
                         color=COLORS["fraud"], alpha=0.12, linewidth=0)
    axes[2].axhline(overall_rate_pct, color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    axes[2].annotate(f"all hours {overall_rate_pct:.2f}%", xy=(1, overall_rate_pct), xycoords=("axes fraction", "data"),
                     xytext=(-2, 4), textcoords="offset points", ha="right", va="bottom", color=INK_SECONDARY, fontsize=9)
    axes[2].set_ylim(0, np.nanmax(hourly["ci_high_pct"].to_numpy(dtype=float)) * 1.05)
    axes[2].set_xticks(range(0, int(hours.max()) + 2, 6))
    axes[2].set_xlabel("Hours since the first transaction in the file")
    q = quiet
    word = QUIET_WORDS[q["direction"]]
    _suptitle(fig, f"Fraud rate in the quietest quarter of hours is {word} than in busier hours: "
                   f"{_f(q['quiet']['fraud_rate_pct'], '.2f', '%')} vs {_f(q['other']['fraud_rate_pct'], '.2f', '%')} "
                   f"({_f(q['rate_ratio'], '.1f', 'x')})",
              f"Hour-level bootstrap 95% interval for the ratio: {_f(q['rate_ratio_ci_low'], '.1f')} to "
              f"{_f(q['rate_ratio_ci_high'], '.1f')}. Grey = hours 00-05 IF the file started at midnight (assumption).")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_value_concentration(curve: pd.DataFrame, summary: dict) -> plt.Figure:
    """Q: If investigators could review only the largest frauds, how much exposure would that cover?"""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot([0, 100], [0, 100], color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate("if every fraud had the same amount", xy=(62, 55), color=INK_SECONDARY, fontsize=9, rotation=33)
    ax.plot(curve["share_of_frauds_pct"], curve["share_of_fraud_value_pct"], color=COLORS["fraud"], linewidth=2)
    for key in ("top_10pct", "top_20pct"):
        if key in summary:
            x = summary[key]["frauds"] / len(curve) * 100
            yv = summary[key]["share_of_fraud_value_pct"]
            ax.plot([x], [yv], marker="o", markersize=8, color=COLORS["fraud"], markeredgecolor="white", markeredgewidth=2)
            ax.annotate(f"largest {key[4:6]}% of frauds\n= {yv:.0f}% of fraud value", xy=(x, yv), xytext=(12, -28),
                        textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlim(0, 100), ax.set_ylim(0, 102)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Share of fraud transactions (largest amounts first)")
    ax.set_ylabel("Share of total fraud value")
    t10 = summary.get("top_10pct", {}).get("share_of_fraud_value_pct")
    _suptitle(fig, f"The largest 10% of frauds account for {t10:.0f}% of fraud value" if t10 is not None
              else "Fraud value concentration",
              "Actual labels, all rows. Fraud value = exposure, assuming each fraud amount was fully lost.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_segment_lift(segments: pd.DataFrame) -> plt.Figure:
    """Q: Which transaction patterns deserve extra monitoring?"""
    seg = segments.drop(index="All transactions").sort_values("lift", ascending=True)
    lift = seg["lift"].to_numpy(dtype=float)
    lo = seg["lift_robust_low"].to_numpy(dtype=float)
    hi = seg["lift_robust_high"].to_numpy(dtype=float)
    y = np.arange(len(seg))
    fig, ax = plt.subplots(figsize=(10.5, 0.55 * len(seg) + 1.9))
    colors = [NEUTRAL_BAR if kind == "data quality" else COLORS["fraud"] for kind in seg["kind"]]
    ax.barh(y, lift, height=0.4, color=colors)
    ax.errorbar(lift, y, xerr=[lift - lo, hi - lift], fmt="none", ecolor=INK_SECONDARY, elinewidth=1)
    for yi, (l_, h_) in enumerate(zip(lift, hi)):
        if np.isfinite(l_):
            ax.text(max(h_ + 0.15, 1.15), yi, f"{l_:.1f}x", va="center", color=INK, fontsize=9, bbox=_label_box())
    _ref_vline(ax, 1.0)
    labels = [f"{name}{' [data quality]' if kind == 'data quality' else ''}  ({k:,} of {n:,})"
              for name, kind, n, k in zip(seg.index, seg["kind"], seg["transactions"], seg["frauds"])]
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, np.nanmax(hi) * 1.12)
    ax.set_xlabel("Fraud rate relative to all transactions (whisker = robust 95% interval: envelope of hour-level "
                  "bootstrap and Wilson; dashed = average)")
    robust = seg[(seg["verdict"] == "higher") & (seg["kind"] == "monitoring")]
    if len(robust):
        top = robust["lift"].idxmax()
        title = f"'{top}' transactions are fraud {robust.loc[top, 'lift']:.1f}x as often as average"
    else:
        title = "No monitoring segment is robustly riskier than average"
    _suptitle(fig, title, "Grey bar = data-quality signal, not a monitoring rule. Segments overlap. "
                          "(frauds of transactions) after each name.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def plot_feature_separation(sep: pd.DataFrame, stability: pd.DataFrame, sample_rows: int, sample_frauds: int,
                            label_top: int = 6) -> plt.Figure:
    """Q: Which (anonymised) features carry the most fraud signal? (modelling view)"""
    s = sep.sort_values("ks")
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(9, 8.5))
    ax.barh(y, s["ks"], height=0.55, color=NEUTRAL_BAR)
    top_names = set(sep.index[:label_top])
    for yi, (name, ks) in enumerate(zip(s.index, s["ks"])):
        if name in top_names:
            st = stability.loc[name]
            ax.text(ks + 0.01, yi, f"{ks:.2f}  (rank {st['rank_p05']:.0f}-{st['rank_p95']:.0f})", va="center",
                    color=INK, fontsize=9)
    ax.set_yticks(y, s.index)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Separation between fraud and legitimate (Kolmogorov-Smirnov statistic, 0 = none, 1 = perfect)")
    leader = sep.index[0]
    close = close_behind_leader(sep, stability)
    title = f"{leader} separates fraud best" + (f"; {', '.join(close)} follow, not clearly separable from each other"
                                               if close else "")
    _suptitle(fig, title,
              f"Training rows of both splits only ({sample_rows:,} rows, {sample_frauds} frauds). (rank a-b) = 90% range "
              f"of the rank over {N_RANK_BOOTSTRAP} resamples of whole fraud bursts.")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_amount_feature_correlation(corr: pd.Series, top: int = 10) -> plt.Figure:
    """Q: Does Amount overlap with the anonymised features? (modelling view)"""
    c = corr.head(top).iloc[::-1]
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8.5, 0.4 * len(c) + 1.8))
    ax.barh(y, c.to_numpy(), height=0.5, color=NEUTRAL_BAR)
    for yi, v in enumerate(c.to_numpy()):
        ax.text(v + (0.015 if v >= 0 else -0.015), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                color=INK, fontsize=9)
    ax.axvline(0, color=INK_SECONDARY, linewidth=1)
    ax.set_yticks(y, c.index)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    lim = max(0.1, float(np.abs(c).max()) * 1.3)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Spearman (rank) correlation with Amount")
    first, second = corr.index[0], corr.index[1]
    _suptitle(fig, f"Amount is most related to {first} (rho = {corr[first]:+.2f}) and {second} (rho = {corr[second]:+.2f})",
              f"Training rows of both splits only. Rank correlation (robust to the skew of Amount). Top {top} of 28 by |rho|.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def plot_top_feature_distributions(sample: pd.DataFrame, features: list[str], ks: pd.Series) -> plt.Figure:
    """Q: What does 'separation' look like for the strongest features? (modelling view)"""
    fraud = sample[TARGET] == 1
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, col in zip(axes.ravel(), features):
        lo, hi = np.percentile(sample[col], [0.5, 99.5])
        lo = min(lo, sample.loc[fraud, col].quantile(0.02))   # make sure the fraud class is visible too
        hi = max(hi, sample.loc[fraud, col].quantile(0.98))
        bins = np.linspace(lo, hi, 50)
        for label, mask, color in (("Legitimate", ~fraud, COLORS["legitimate"]), ("Fraud", fraud, COLORS["fraud"])):
            values = sample.loc[mask, col].clip(lo, hi)
            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)), histtype="step",
                    linewidth=2, color=color, label=label)
        ax.set_title(f"{col} (KS {ks[col]:.2f})", fontsize=11)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[0, 0].legend(loc="upper left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of the class")
    k_min = ks[features].min()
    strength = "differ strongly" if k_min >= 0.5 else "differ" if k_min >= 0.2 else "barely differ"
    _suptitle(fig, f"The fraud and legitimate distributions of {', '.join(features)} {strength}",
              "Training rows of both splits only. Values beyond the plotted range are piled into the end bins.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def plot_within_class_correlation(corr_legit: pd.DataFrame, corr_fraud: pd.DataFrame, n_fraud: int) -> plt.Figure:
    """Q: Do the strongest features carry the same information? (modelling view)"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    image = None
    for ax, corr, title in ((axes[0], corr_legit, "Legitimate transactions"), (axes[1], corr_fraud, "Fraud transactions")):
        image = ax.imshow(corr.to_numpy(), cmap=CORR_CMAP, vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
        ax.set_yticks(range(len(corr)), corr.index)
        ax.grid(False)
        ax.set_title(f"{title}: mean |r| = {mean_abs_offdiag(corr):.2f}", fontsize=10.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.06, right=0.88, wspace=0.3)
    cax = fig.add_axes([0.91, 0.2, 0.015, 0.55])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Correlation (r)", color=INK_SECONDARY)
    mf, ml = mean_abs_offdiag(corr_fraud), mean_abs_offdiag(corr_legit)
    title = ("The strongest features move together in fraud, but not in legitimate transactions"
             if strong_fraud_correlation(mf, ml, n_fraud) else
             f"Within-class correlation of the strongest features: fraud {mf:.2f}, legitimate {ml:.2f}")
    _suptitle(fig, title, f"Training rows of both splits only. Colour = sign of the correlation, NOT the class. "
                          f"Pure noise with {n_fraud} frauds would give mean |r| of about {noise_mean_abs_r(n_fraud):.2f}.")
    return fig


# ---------------------------------------------------------------------------
# Whole EDA run
# ---------------------------------------------------------------------------
def _records(table: pd.DataFrame, index_name: str) -> list[dict]:
    clean = table.rename_axis(index_name).reset_index().astype(object)
    clean = clean.where(pd.notna(clean), None)
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()} for row in clean.to_dict("records")]


def _json_default(obj):
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    raise TypeError(f"Cannot serialise {type(obj)}")


def compute_eda(df: pd.DataFrame) -> tuple[dict, dict]:
    """All tables (as DataFrames) and a JSON-ready summary. No files are written here."""
    sample = modelling_sample(df)
    n_model_frauds = int(sample[TARGET].sum())
    if n_model_frauds < MIN_MODELLING_FRAUDS:
        raise ValueError(f"The modelling view has only {n_model_frauds} frauds; at least {MIN_MODELLING_FRAUDS} are "
                         "needed for meaningful feature statistics.")
    k = kpis(df)
    tables = {
        "bands": amount_band_table(df),
        "hourly": hourly_table(df),
        "hour_of_day": hour_of_day_table(df),
        "segments": segment_table(df),
        "segments_train": segment_table(sample),           # the evidence later phases may use
        "separation": feature_separation(sample),
    }
    tables["stability"] = ks_rank_stability(sample)
    tables["amount_corr"] = amount_feature_correlation(sample)
    tables["curve"], concentration = fraud_value_concentration(df)
    quiet = quiet_hours_comparison(tables["hourly"])
    quiet_train = quiet_hours_comparison(hourly_table(sample))
    top4 = list(tables["separation"].index[:4])
    top8 = list(tables["separation"].index[:8])
    tables["corr_legit"], tables["corr_fraud"] = within_class_correlation(sample, top8)
    tables["sample"], tables["top4"] = sample, top4

    hour_of_day = elapsed_hour(df) % 24
    night = hour_of_day.isin(NIGHT_HOURS)
    holdout_night_rows = {f"{col}_{part}": int((night & (df[col] == part)).sum())
                          for col in ("split", "time_split") for part in ("validation", "test")}

    summary = {
        "scope": {"business_rows": len(df), "modelling_rows": len(sample), "modelling_frauds": n_model_frauds,
                  "modelling_definition": "split == 'train' AND time_split == 'train'",
                  "modelling_hours": [float(sample["Time"].min() / 3600), float(sample["Time"].max() / 3600)]},
        "assumptions": {
            "fraud_amount": "Total amount of transactions labelled fraud; assumes the full amount is lost (recoveries unknown).",
            "clock_hours": "The data has no clock time. Hour-of-day assumes the first transaction was at 00:00.",
            "night_hours": list(NIGHT_HOURS),
            "uncertainty": "Wilson intervals assume independent transactions; verdicts use an hour-level bootstrap "
                           f"({N_HOUR_BOOTSTRAP} resamples) because frauds arrive in bursts.",
        },
        "kpis": k,
        "amount_bands": _records(tables["bands"], "band"),
        "exact_one_check": exact_one_check(df),
        "hourly": _records(tables["hourly"], "elapsed_hour"),
        "hour_of_day_assumed": _records(tables["hour_of_day"], "hour_of_day"),
        "quiet_hours": quiet,
        "quiet_hours_training_rows": quiet_train,
        "night_rows_in_holdouts": holdout_night_rows,
        "fraud_value_concentration": concentration,
        "segments": _records(tables["segments"], "segment"),
        "segments_training_rows": _records(tables["segments_train"], "segment"),
        "duplicate_records": duplicate_record_stats(df),
        "feature_separation": _records(tables["separation"].join(tables["stability"]), "feature"),
        "features_close_behind_leader": close_behind_leader(tables["separation"], tables["stability"]),
        "amount_feature_correlation": {f: float(v) for f, v in tables["amount_corr"].items()},
        "within_class_correlation": {
            "features": top8,
            "mean_abs_corr_legit": mean_abs_offdiag(tables["corr_legit"]),
            "mean_abs_corr_fraud": mean_abs_offdiag(tables["corr_fraud"]),
            "noise_baseline_fraud": noise_mean_abs_r(n_model_frauds),
            "legit": tables["corr_legit"].round(4).to_dict(),
            "fraud": tables["corr_fraud"].round(4).to_dict(),
        },
        "small_amount_share": {
            "fraud_le_1_pct": _pct((df.loc[df[TARGET] == 1, "Amount"] <= 1).sum(), (df[TARGET] == 1).sum()),
            "legit_le_1_pct": _pct((df.loc[df[TARGET] == 0, "Amount"] <= 1).sum(), (df[TARGET] == 0).sum()),
            "zero_amount_frauds": int(((df[TARGET] == 1) & (df["Amount"] == 0)).sum()),
        },
    }
    return tables, summary


def build_figures(df: pd.DataFrame, tables: dict, summary: dict) -> dict[str, plt.Figure]:
    """Create every chart (not saved yet). Keys are the PNG file names. If one chart fails,
    the charts already created are closed before the error is passed on."""
    apply_style()
    k = summary["kpis"]
    builders = {
        "03_amount_distribution": lambda: plot_amount_distribution(df),
        "03_amount_bands": lambda: plot_amount_bands(tables["bands"], k["fraud_rate_pct"]),
        "03_hourly_patterns": lambda: plot_hourly_patterns(tables["hourly"], k["fraud_rate_pct"], summary["quiet_hours"]),
        "03_fraud_value_concentration": lambda: plot_value_concentration(tables["curve"], summary["fraud_value_concentration"]),
        "03_segment_lift": lambda: plot_segment_lift(tables["segments"]),
        "03_feature_separation": lambda: plot_feature_separation(tables["separation"], tables["stability"],
                                                                 summary["scope"]["modelling_rows"],
                                                                 summary["scope"]["modelling_frauds"]),
        "03_amount_feature_correlation": lambda: plot_amount_feature_correlation(tables["amount_corr"]),
        "03_top_feature_distributions": lambda: plot_top_feature_distributions(tables["sample"], tables["top4"],
                                                                               tables["separation"]["ks"]),
        "03_within_class_correlation": lambda: plot_within_class_correlation(tables["corr_legit"], tables["corr_fraud"],
                                                                             summary["scope"]["modelling_frauds"]),
    }
    figures: dict[str, plt.Figure] = {}
    try:
        for name, build in builders.items():
            figures[name] = build()
    except Exception:
        for fig in figures.values():
            plt.close(fig)
        raise
    return figures


def build_findings(summary: dict) -> str:
    """Markdown findings. Every number - and every data-dependent sentence - comes from `summary`."""
    k, sc = summary["kpis"], summary["scope"]
    bands = {b["band"]: b for b in summary["amount_bands"]}
    segs = {s["segment"]: s for s in summary["segments"]}
    segs_train = {s["segment"]: s for s in summary["segments_training_rows"]}
    sep = summary["feature_separation"]
    conc = summary["fraud_value_concentration"]
    wc = summary["within_class_correlation"]
    small = summary["small_amount_share"]
    hourly = summary["hourly"]
    qh, qt = summary["quiet_hours"], summary["quiet_hours_training_rows"]
    one = summary["exact_one_check"]
    dup = summary["duplicate_records"]
    holdouts = summary["night_rows_in_holdouts"]

    riskiest = max(summary["amount_bands"], key=lambda b: -1 if b["fraud_rate_pct"] is None else b["fraud_rate_pct"])
    costliest = max(summary["amount_bands"], key=lambda b: -1 if b["share_of_fraud_value_pct"] is None
                    else b["share_of_fraud_value_pct"])
    value_above_100 = sum(bands[b]["share_of_fraud_value_pct"] or 0 for b in AMOUNT_BAND_LABELS[-3:])
    frauds_le_1 = sum(bands[b]["frauds"] for b in AMOUNT_BAND_LABELS[:2])
    value_le_1 = sum(bands[b]["share_of_fraud_value_pct"] or 0 for b in AMOUNT_BAND_LABELS[:2])
    top_hours = sorted([h for h in hourly if h["fraud_rate_pct"] is not None],
                       key=lambda h: h["fraud_rate_pct"], reverse=True)[:3]
    in_quiet = [h["elapsed_hour"] for h in top_hours if h["elapsed_hour"] in qh.get("quiet_hours", [])]

    verdict_words = {"higher": "riskier than average (robust)", "lower": "safer than average (robust)",
                     "unclear": "not clearly different from average", "baseline": "baseline",
                     "too few frauds": f"too few frauds (< {MIN_SEGMENT_FRAUDS}) for a verdict"}

    def seg_row(name, s):
        return (f"| {name}{' *(data quality)*' if s['kind'] == 'data quality' else ''} | {s['transactions']:,} | "
                f"{s['frauds']:,} | {_f(s['fraud_rate_pct'], '.3f', '%')} | {_f(s['lift'], '.1f', 'x')} | "
                f"{_f(s['lift_robust_low'], '.1f')}–{_f(s['lift_robust_high'], '.1f', 'x')} | {verdict_words[s['verdict']]} |")

    seg_rows = "\n".join(seg_row(n, s) for n, s in sorted(segs.items(), key=lambda kv: -(kv[1]["lift"] or 0))
                         if n != "All transactions")
    train_rows = "\n".join(
        f"| {n} | {s['transactions']:,} | {s['frauds']:,} | {_f(s['lift'], '.1f', 'x')} | "
        f"{_f(s['lift_robust_low'], '.1f')}–{_f(s['lift_robust_high'], '.1f', 'x')} | {verdict_words[s['verdict']]} |"
        for n, s in sorted(segs_train.items(), key=lambda kv: -(kv[1]["lift"] or 0))
        if n != "All transactions" and s["kind"] == "monitoring")
    band_rows = "\n".join(
        f"| {b['band']} | {b['transactions']:,} | {b['frauds']:,} | {_f(b['fraud_rate_pct'], '.3f', '%')} "
        f"({_f(b['ci_low_pct'], '.3f')}–{_f(b['ci_high_pct'], '.3f', '%')}) | {_f(b['share_of_frauds_pct'], '.1f', '%')} | "
        f"{_f(b['share_of_fraud_value_pct'], '.1f', '%')} |" for b in summary["amount_bands"])
    sep_rows = "\n".join(
        f"| {s['feature']} | {s['ks']:.3f} | {s['rank_p05']:.0f}–{s['rank_p95']:.0f} | {s['auc']:.3f} (#{s['auc_rank']}) | "
        f"{s['direction']} | {s['corr_with_class']:+.3f} |" for s in sep[:10])
    weakest = ", ".join(s["feature"] for s in sep[-5:])
    close = summary["features_close_behind_leader"]
    leader = sep[0]
    amount_corr = list(summary["amount_feature_correlation"].items())[:4]

    # --- time sentences (all derived)
    q_word = QUIET_WORDS[qh["direction"]]
    per_day = "; ".join(f"day {d[-1]}: {_f(v['fraud_count_ratio'], '.0%')}" for d, v in qh.get("per_day", {}).items())
    if qh.get("per_day") and len(qh["per_day"]) == 2:
        ratios = [v["fraud_count_ratio"] for v in qh["per_day"].values() if v["fraud_count_ratio"] is not None]
        consistent = len(ratios) == 2 and (min(ratios) >= 1 or max(ratios) < 1)
        count_note = ("" if consistent else
                      " The two nights behave differently, so no firm statement about fraud *counts* is possible.")
    else:
        count_note = ""
    night, night_t = segs["Night 00:00-05:59 (assumed clock)"], segs_train.get("Night 00:00-05:59 (assumed clock)")
    time_split_night = holdouts.get("time_split_validation", 0) + holdouts.get("time_split_test", 0)
    holdout_note = (
        f"- **Evaluation caveat:** the chronological validation and test periods contain "
        f"**{time_split_night:,}** rows in the assumed 00:00–05:59 window"
        + (", so the chronological evaluation **cannot** tell whether a time-of-day effect generalises. Only the random "
           f"split can ({holdouts.get('split_validation', 0):,} validation and {holdouts.get('split_test', 0):,} test rows "
           "fall in that window), and its bursts can straddle train and test (Phase 2)." if time_split_night == 0
           else "."))

    corr_sentence = (
        f"Among the 8 strongest features, the average absolute correlation is **{wc['mean_abs_corr_fraud']:.2f} within "
        f"fraud** rows (pure noise would give about {wc['noise_baseline_fraud']:.2f}) but **{wc['mean_abs_corr_legit']:.2f} "
        "within legitimate** rows. Frauds tend to be extreme on several of these features at once, so the features "
        "partly carry the *same* signal."
        if strong_fraud_correlation(wc["mean_abs_corr_fraud"], wc["mean_abs_corr_legit"], sc["modelling_frauds"]) else
        f"Within-class correlation among the 8 strongest features: fraud {wc['mean_abs_corr_fraud']:.2f} (noise baseline "
        f"{wc['noise_baseline_fraud']:.2f}), legitimate {wc['mean_abs_corr_legit']:.2f}. This is not clearly beyond noise.")

    dq = segs.get("Exact duplicate record (extra copy)")
    dup_text = ("" if not dq else
                f"- **Exact duplicate records** are a *data-quality* signal, not a monitoring rule: it is unknown whether "
                f"copies are capture errors or genuine repeats. Counted once per record, {dup['fraud_records']} of "
                f"{dup['duplicated_records']:,} duplicated records are fraud ({_f(dup['fraud_rate_pct'], '.2f', '%')}), and "
                f"the robust lift interval is {_f(dq['lift_robust_low'], '.1f')}–{_f(dq['lift_robust_high'], '.1f', 'x')} "
                f"({verdict_words[dq['verdict']]}).")
    repeat = segs.get("Features repeat another transaction")
    repeat_text = ("" if not repeat or repeat["verdict"] != "unclear" else
                   f"- 'Features repeat another transaction' (lift {_f(repeat['lift'], '.1f', 'x')}, robust interval "
                   f"{_f(repeat['lift_robust_low'], '.1f')}–{_f(repeat['lift_robust_high'], '.1f', 'x')}) is *not clearly "
                   "different*. That is absence of evidence, not evidence that it has no effect.")

    return f"""# Exploratory Data Analysis: Findings

*Generated by `python -m src.eda` from `data/processed/transactions_clean.csv`. Every number and data-dependent
statement is computed; rerunning the script regenerates this file. Charts are in `reports/figures/03_*.png`.*

**Two data scopes.** Business figures use **all {sc['business_rows']:,} transactions**. Anything that could steer
model design uses only the **{sc['modelling_rows']:,} rows ({sc['modelling_frauds']} frauds) that are training rows in
both Phase 2 splits** (elapsed hours {sc['modelling_hours'][0]:.1f}–{sc['modelling_hours'][1]:.1f}), so no validation
or test label influenced it.

**Uncertainty.** Frauds arrive in bursts, so textbook (Wilson) intervals, which assume independent transactions, are
too narrow. Verdicts below use a **robust interval**: the envelope (union) of an hour-level bootstrap interval
({N_HOUR_BOOTSTRAP:,} resamples of whole hours) and the Wilson interval. A segment needs at least {MIN_SEGMENT_FRAUDS}
frauds for any verdict.

**Vocabulary.** "Fraud" always means the **actual historical label** (`Class = 1`). Nothing here is a prediction.

## 1. How big is the problem?

| Measure | Value |
|---|---|
| Transactions | {k['transactions']:,} |
| Labelled fraud | {k['fraud_transactions']:,} ({_f(k['fraud_rate_pct'], '.3f', '%')}) |
| Total transaction value | {k['total_amount']:,.2f} |
| Fraud value (historical exposure) | {k['fraud_amount']:,.2f} ({_f(k['fraud_share_of_value_pct'], '.3f', '%')} of all value) |
| Fraud value, duplicate copies removed | {k['fraud_amount_dedup']:,.2f} ({k['fraud_transactions_dedup']:,} frauds) |
| Fraud amount: median / mean | {_f(k['fraud_amount_median'], ',.2f')} / {_f(k['fraud_amount_mean'], ',.2f')} |
| Legitimate amount: median / mean | {_f(k['legit_amount_median'], ',.2f')} / {_f(k['legit_amount_mean'], ',.2f')} |

*Exposure assumes each fraudulent amount was fully lost. Recoveries and chargebacks are not in the data. The currency
is not stated in the source. Business figures include the duplicate copies (as published); the deduplicated figure is
shown alongside.*

## 2. Amounts: count risk and money risk are different problems

Fraud rates use Wilson 95% intervals (independence assumed).

| Amount band | Transactions | Frauds | Fraud rate (95% CI) | Share of frauds | Share of fraud value |
|---|---|---|---|---|---|
{band_rows}

- **Per transaction**, the riskiest band is **{riskiest['band']}** ({_f(riskiest['fraud_rate_pct'], '.2f', '%')}, {_f(riskiest['lift'], '.1f', 'x')} the average).
- **{_f(small['fraud_le_1_pct'], '.0f', '%')} of frauds are for 1.00 or less** ({frauds_le_1} frauds, {small['zero_amount_frauds']} of them zero), against
  {_f(small['legit_le_1_pct'], '.0f', '%')} of legitimate transactions, yet they make up only {value_le_1:.1f}% of fraud value.
- Inside the ">0 to 1" band, the risk sits at **exactly 1.00**: {one['exactly_1']['frauds']} of {one['exactly_1']['transactions']:,}
  transactions ({_f(one['exactly_1']['fraud_rate_pct'], '.2f', '%')}), against {_f(one['between_0_and_1']['fraud_rate_pct'], '.2f', '%')}
  for amounts strictly between 0 and 1. *This was noticed after the bands were fixed (post-hoc), so treat it as a
  hypothesis (round "test" amounts?) to check on new data.* The rate ratio is {_f(one['rate_ratio'], '.1f', 'x')}
  (hour-level bootstrap 95% interval {_f(one['rate_ratio_ci_low'], '.1f')}–{_f(one['rate_ratio_ci_high'], '.1f', 'x')}).
- **By money**, the largest share of exposure is in **{costliest['band']}** ({_f(costliest['share_of_fraud_value_pct'], '.1f', '%')}).
  Amounts above 100 carry **{value_above_100:.0f}% of all fraud value**.
- **Concentration:** the largest 10% of frauds ({conc['top_10pct']['frauds']} transactions, each at least
  {conc['top_10pct']['smallest_amount_in_group']:,.2f}) account for **{conc['top_10pct']['share_of_fraud_value_pct']:.0f}%**
  of fraud value. The largest 20% account for {conc['top_20pct']['share_of_fraud_value_pct']:.0f}%.

**Business implication:** ranking alerts only by the model's risk score ignores the amount at stake. Phase 6 compares that
with reviewing **larger amounts first within the alerts** (or within one risk band). The model's risk score is only a
ranking (see reports/model_performance.md), so it is never multiplied by the amount.

## 3. Time: when does fraud happen?

- The three hours with the highest fraud rate are hours
  {", ".join(f"**{h['elapsed_hour']}** ({h['fraud_rate_pct']:.2f}%, {h['frauds']} of {h['transactions']:,})" for h in top_hours)}
  after the first transaction. {len(in_quiet)} of these 3 are among the quietest quarter of hours by volume.
- **Quiet hours** (the quarter of hours with the lowest volume, {_f(qh.get('volume_threshold'), ',.0f')} transactions or fewer):
  fraud rate **{_f(qh['quiet']['fraud_rate_pct'], '.3f', '%')}** against **{_f(qh['other']['fraud_rate_pct'], '.3f', '%')}**
  in busier hours, a ratio of **{_f(qh['rate_ratio'], '.1f', 'x')}** (hour-level bootstrap 95% interval
  {_f(qh['rate_ratio_ci_low'], '.1f')}–{_f(qh['rate_ratio_ci_high'], '.1f', 'x')}). The rate is **{q_word}**.
- Volume per hour in quiet hours is {_f(qh['volume_ratio'], '.0%')} of busier hours. Fraud *counts* per hour are
  {_f(qh['fraud_count_ratio'], '.0%')} of busier hours overall ({per_day}).{count_note}
- **Assuming the file starts at midnight** (no clock time in the data), the 00:00–05:59 fraud rate is
  {_f(night['fraud_rate_pct'], '.3f', '%')} (lift {_f(night['lift'], '.1f', 'x')}, robust interval
  {_f(night['lift_robust_low'], '.1f')}–{_f(night['lift_robust_high'], '.1f', 'x')}: {verdict_words[night['verdict']]}).
- **On training rows only** (the evidence Phase 5 may use): the night lift is {_f(night_t['lift'] if night_t else None, '.1f', 'x')}
  ({verdict_words[night_t['verdict']] if night_t else 'n/a'}), and the quiet-hour rate ratio is {_f(qt.get('rate_ratio'), '.1f', 'x')}
  ({_f(qt.get('rate_ratio_ci_low'), '.1f')}–{_f(qt.get('rate_ratio_ci_high'), '.1f', 'x')}).
{holdout_note}
- Only two days of data: this is a pattern in these 48 hours, not a proven weekly or seasonal trend.

## 4. Which patterns deserve extra monitoring?

Segments come from common fraud-monitoring logic (tiny, zero and large amounts; night hours) and from Phase 2
observations (duplicates, repeated features). They were **not** found by searching many candidates for the highest
lift, which would make the lifts look better than they are. They overlap.

| Segment | Transactions | Frauds | Fraud rate | Lift | Robust 95% interval (lift) | Verdict |
|---|---|---|---|---|---|---|
{seg_rows}

{dup_text}
{repeat_text}

These lifts are **descriptive**. A high-lift segment can still produce many false alarms ("Amount > 0 and <= 1"
contains tens of thousands of legitimate transactions).

### Training rows only (what later phases may build on)

| Segment | Transactions | Frauds | Lift | Robust 95% interval | Verdict |
|---|---|---|---|---|---|
{train_rows}

Because the all-rows view above has already been seen, a later test of rules built from these segments is not
perfectly blind. The training-rows table is the evidence used for design, and the final test is still used only once.

## 5. Which features carry fraud signal? (training rows only)

| Feature | KS | KS rank range (90%, burst bootstrap) | Single-feature AUC (rank) | Direction | Correlation with label |
|---|---|---|---|---|---|
{sep_rows}

- **{leader['feature']}** separates fraud best (KS {leader['ks']:.2f}; rank 1 in {leader['share_rank_1']:.0%} of
  {N_RANK_BOOTSTRAP} resamples of whole fraud bursts). {"**" + ", ".join(close) + "** follow and cannot be clearly separated from each other (their 90% rank ranges reach the top 3)." if close else ""}
  The weakest five are {weakest}.
- The ranking **depends on the measure**: by single-feature AUC the top three are
  {", ".join(s["feature"] for s in sorted(sep, key=lambda s: s["auc_rank"])[:3])}.
- {corr_sentence}
- **Amount vs the V features:** V1–V28 are uncorrelated with *each other*, but Amount is not uncorrelated with them.
  By rank (Spearman) correlation, which is robust to Amount's skew and unchanged by a log transform:
  {", ".join(f"{f} (rho = {v:+.2f})" for f, v in amount_corr)}. Amount therefore shares part of its information with
  these features.
- Because `V1`–`V28` are anonymised PCA components, we can say **that** they separate fraud, but **not what business
  behaviour** they represent.
- **Use in Phase 5:** this ranking is a sanity check for model explanations. It is not used to drop features: models
  handle weak features themselves, and univariate rankings miss interactions.

## 6. Limitations

- Two days of 2013 European card data: patterns may differ today or elsewhere.
- Clock hours are assumed, not known.
- Exposure is the amount of labelled frauds, not net losses after recoveries.
- Frauds come in bursts, so even the hour-level intervals may be optimistic. Small groups remain uncertain.
- The exact-1.00 observation is post-hoc.
"""


def run_eda(save: bool = True, df: pd.DataFrame | None = None, figures_dir: Path = config.FIGURES_DIR,
            summary_path: Path = SUMMARY_PATH, findings_path: Path = FINDINGS_PATH) -> tuple[dict, dict]:
    """Compute everything, build all charts and texts in memory, then (optionally) write them.

    Every output is first written to a hidden staging folder. Only when ALL of them were written
    are they moved into place; if staging fails, the staged files are deleted and the existing
    outputs are left untouched. Each move is atomic per file (a failure in the middle of the
    final moves - very unlikely - could still leave some files new and some old). Figures are
    always closed.
    """
    df = load_processed_data() if df is None else df
    tables, summary = compute_eda(df)
    figures = build_figures(df, tables, summary)
    try:
        findings = build_findings(summary)
        summary_text = json.dumps(summary, indent=2, default=_json_default, allow_nan=False)
        if save:
            figures_dir, summary_path, findings_path = Path(figures_dir), Path(summary_path), Path(findings_path)
            figures_dir.mkdir(parents=True, exist_ok=True)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            findings_path.parent.mkdir(parents=True, exist_ok=True)
            staging = figures_dir / ".staging"
            staging.mkdir(exist_ok=True)
            staged: list[tuple[Path, Path]] = []
            try:
                for name, fig in figures.items():
                    staged.append((save_figure(fig, name, folder=staging), figures_dir / f"{name}.png"))
                for text, final in ((summary_text, summary_path), (findings, findings_path)):
                    tmp = staging / final.name
                    tmp.write_text(text, encoding="utf-8")
                    staged.append((tmp, final))
            except Exception:
                for tmp, _ in staged:
                    tmp.unlink(missing_ok=True)
                for leftover in staging.glob("*"):
                    leftover.unlink(missing_ok=True)
                staging.rmdir()
                raise
            for tmp, final in staged:
                os.replace(tmp, final)
            staging.rmdir()
    finally:
        for fig in figures.values():
            plt.close(fig)
    return tables, summary


def main() -> None:
    _, summary = run_eda(save=True)
    k = summary["kpis"]
    print(f"Fraud: {k['fraud_transactions']:,} of {k['transactions']:,} ({k['fraud_rate_pct']:.3f}%), "
          f"value {k['fraud_amount']:,.2f}")
    print(f"Modelling view: {summary['scope']['modelling_rows']:,} rows, {summary['scope']['modelling_frauds']} frauds")
    print("Top features:", [s["feature"] for s in summary["feature_separation"][:5]])
    print(f"Saved figures to {config.FIGURES_DIR}\n      {SUMMARY_PATH}\n      {FINDINGS_PATH}")


if __name__ == "__main__":
    main()
