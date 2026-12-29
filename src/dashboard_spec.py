"""
Phase 7: ONE specification of the Power BI model - columns, relationships, DAX measures and the checks.

Beginner note
-------------
pytest cannot run DAX, so everything Power BI needs is written down in one place, and every DAX measure comes with an
ORACLE: the same calculation in pandas, written to apply the filters its DAX applies and to return None where DAX
returns BLANK (an empty count, a sum over no rows). Text measures (subtitles) have oracles that build the same sentence.
The oracle's filter context keeps ONE key per dimension (part, band, hour...), and .with_(band=...) replaces that whole
key - which is what REMOVEFILTERS ( dim_risk_band ) followed by a filter does. LIMIT: the oracle cannot represent a
label filter whose sort-by column survives a CALCULATE filter argument (Power BI filters both when a visual groups by
the label). The DAX lint rules in the tests cover that case instead.

The oracle values feed a CHECK table: what each visual must show in Power BI, in the exact filter state of that visual.
The tests compare those values with numbers computed independently in earlier phases (EDA summary, model results, risk
results and the SQL queries).

The measures were also run as DAX queries in Power BI Desktop's engine during the build (README, Phase 7). That run
found what the oracles could not: a band click turned 'Alerts per 1000 Scored' into 1000, and empty counts printed gaps
in sentences and BLANK instead of 0 in ratios. The rules below are the fixes; the tests lint the DAX text for each.

DAX rules used throughout (why they matter):
* Prediction logic always filters the risk-band DIMENSION, which has an explicit 'Not scored' member. Filtering a blank
  prediction column instead would count the 171,317 unscored rows as 'not alerted' (in DAX, BLANK = 0 is TRUE).
* A fixed scope first removes EVERY filter on its dimension - REMOVEFILTERS ( dim_risk_band ) / ( dim_part ) - and then
  sets its own value. A filter argument on one column replaces only that column, and a visual that groups by a label
  also filters the label's sort column, which would otherwise survive.
* Look-ups into summary tables use SELECTEDVALUE, which returns BLANK instead of silently adding rows together.
* Filters inside measures use stable code columns; a measure that must ignore a visual filter on a label column removes
  it explicitly (REMOVEFILTERS), because a filter on a code column does not replace a filter on its label column.
* An empty count stays BLANK (empty categories stay hidden). Ratio numerators use COALESCE ( x, 0 ) so a true zero shows
  as 0; sentences never print a BLANK number; charts over hours use the "(0 if none)" measures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# column settings (generated into the guide and the Power Query M code)
# ---------------------------------------------------------------------------
M_TYPES = {"int": "Int64.Type", "number": "type number", "text": "type text"}

# Columns hidden from report view (keys, codes and sort helpers). Everything is "Don't summarize".
HIDDEN = {
    "fact_transactions": {"elapsed_hour", "amount_band_id", "time_split_part", "risk_band", "fraud_burst_id", "time_seconds"},
    "alert_queue_test": {"transaction_id"},
    "risk_exposure": {"part", "action_code", "action_sort", "is_high_band_budget"},
    "risk_queue_replay": {"part", "policy_code", "policy_sort", "is_chosen_policy", "is_primary_capacity"},
    "alert_rate_control": {"part", "risk_band", "elapsed_hour"},
    "model_metrics": {"model_code", "eval_code", "eval_sort", "op_code", "metric_code", "metric_sort", "model_sort"},
    "model_comparison_validation": {"model_code", "rank_sort", "is_chosen", "is_baseline"},
    "confusion_matrix_test": {"op_code", "actual_sort", "predicted_sort", "cell"},
    "curve_points": {"model_code", "eval_code", "eval_sort", "curve_code", "point_order"},
    "dim_hour": set(), "dim_amount_band": {"sort_order"}, "dim_risk_band": {"sort_order"}, "dim_part": {"sort_order"},
    "dim_operating_point": {"sort_order", "op_code"}, "band_mix_metric": {"sort_order", "metric_code"},
    "eda_segments_training": {"segment_sort"},
}

# label column -> the column it must be sorted by (Column tools > Sort by column)
SORT_BY = {
    "dim_hour": {"day_hour_label": "elapsed_hour", "clock_label_assumed": "hour_of_day_assumed", "day_label": "day_number"},
    "dim_amount_band": {"amount_band": "sort_order"},
    "dim_risk_band": {"risk_band": "sort_order"},
    "dim_part": {"time_split_part": "sort_order"},
    "dim_operating_point": {"operating_point": "sort_order"},
    "band_mix_metric": {"metric": "sort_order"},
    "model_metrics": {"evaluation_set": "eval_sort", "metric": "metric_sort", "model_label": "model_sort"},
    "model_comparison_validation": {"model_label": "rank_sort"},
    "confusion_matrix_test": {"actual": "actual_sort", "predicted": "predicted_sort"},
    "curve_points": {"evaluation_set": "eval_sort"},
    "risk_exposure": {"action": "action_sort"},
    "risk_queue_replay": {"policy": "policy_sort"},
    "eda_segments_training": {"segment": "segment_sort"},
}

# explicit format strings (no currency symbol anywhere: the data never states its currency)
FORMATS = {
    ("fact_transactions", "amount"): "#,0.00",
    ("fact_transactions", "risk_score"): "0.000000",
    ("dim_risk_band", "score_lower_bound_validation"): "0.000000",
    ("model_metrics", "value"): "0.000", ("model_metrics", "ci_low_95"): "0.000", ("model_metrics", "ci_high_95"): "0.000",
    ("risk_exposure", "share"): "0.0%", ("risk_exposure", "labelled_fraud_value"): "#,0.00",
    ("risk_exposure", "share_without_largest_fraud"): "0.0%", ("risk_exposure", "share_one_burst_left_out_low"): "0.0%",
    ("risk_exposure", "share_one_burst_left_out_high"): "0.0%", ("risk_exposure", "part_labelled_fraud_value"): "#,0.00",
}

# friendly column titles for table visuals (rename the field in the visual, not in the model)
VISUAL_TITLES = {
    ("fact_transactions", "risk_score"): "Risk score (ranking only, not a probability)",
    ("fact_transactions", "actual_class"): "Historical label (evaluation only - not known when the row was scored)",
    ("fact_transactions", "amount"): "Amount (labelled value, currency not stated)",
}

CONTEXT_GREY, INK, ACCENT = "#7d8aa0", "#efefef", "#00a888"     # used by the colour measures (see dashboard_docs)


@dataclass(frozen=True)
class Relationship:
    many_table: str
    many_column: str
    one_table: str
    one_column: str
    why: str


RELATIONSHIPS = [
    Relationship("fact_transactions", "elapsed_hour", "dim_hour", "elapsed_hour", "hour axis and day slicer"),
    Relationship("fact_transactions", "amount_band_id", "dim_amount_band", "amount_band_id", "amount band axis and slicer"),
    Relationship("fact_transactions", "risk_band", "dim_risk_band", "risk_band", "risk band rows; ALL prediction measures filter here"),
    Relationship("fact_transactions", "time_split_part", "dim_part", "time_split_part", "train / validation / test scope"),
    Relationship("alert_queue_test", "transaction_id", "fact_transactions", "transaction_id",
                 "alert list gets amount, score and historical label from the fact (choose Many to one, Single)"),
    Relationship("risk_exposure", "part", "dim_part", "time_split_part", "page filter on part reaches the exposure table"),
    Relationship("risk_queue_replay", "part", "dim_part", "time_split_part", "page filter on part reaches the queue replay"),
    Relationship("alert_rate_control", "part", "dim_part", "time_split_part", "page filter on part reaches the control chart"),
    Relationship("alert_rate_control", "risk_band", "dim_risk_band", "risk_band", "one control chart per band"),
    Relationship("alert_rate_control", "elapsed_hour", "dim_hour", "elapsed_hour", "hour labels on the control chart"),
    Relationship("model_metrics", "op_code", "dim_operating_point", "op_code", "operating point slicer / rows"),
    Relationship("confusion_matrix_test", "op_code", "dim_operating_point", "op_code", "confusion matrix at one operating point"),
]


def column_kind(series: pd.Series) -> str:
    if pd.api.types.is_integer_dtype(series) or str(series.dtype) == "Int64":
        return "int"
    if pd.api.types.is_numeric_dtype(series):
        return "number"
    return "text"


def column_specs(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every exported column with its Power Query type, visibility, format and sort-by column."""
    rows = []
    for table, frame in tables.items():
        for col in frame.columns:
            kind = column_kind(frame[col])
            rows.append({"table": table, "column": col, "kind": kind, "m_type": M_TYPES[kind],
                         "summarize": "Don't summarize", "hidden": col in HIDDEN.get(table, set()),
                         "format": FORMATS.get((table, col), "#,0" if kind == "int" else ("0.000" if kind == "number" else "")),
                         "sort_by": SORT_BY.get(table, {}).get(col, "")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# the oracle: a small pandas imitation of Power BI filter context
# ---------------------------------------------------------------------------
FILTER_COLUMNS = {  # dimension filter key -> fact column (dimension filters reach the fact through the relationships)
    "part": "time_split_part", "band": "risk_band", "amount_band": "amount_band_id", "dup": "is_exact_duplicate",
    "day": "day_number", "actual": "actual_fraud", "hour_of_day": "hour_of_day_assumed", "hour": "elapsed_hour",
}
DIM_TO_TABLE = {"part": "part", "band": "risk_band", "op": "op_code", "hour": "elapsed_hour"}   # dims that reach summary tables
SCORED_BANDS = ("High", "Medium", "Low")
ALL = "all"


class Ctx:
    """A filter context.

    ``filters``: dimension-level filters {key: allowed values} (slicers, page filters, rows of a band matrix...).
    ``cols``: filters on a summary table's own columns {(table, column): allowed values} (visual filters, axis values).
    ``table(name, remove=..., dims_off=..., **calc)`` imitates CALCULATE(..., REMOVEFILTERS(cols or ALL), filters):
    a filter argument replaces filters on the same column only; filters on other columns stay."""

    def __init__(self, tables: dict, cols: dict | None = None, **filters):
        self.t = tables
        self.filters = {k: v for k, v in filters.items() if v is not None}
        self.cols = dict(cols or {})

    def with_(self, **changes) -> "Ctx":
        merged = dict(self.filters)
        for k, v in changes.items():
            if v is None:
                merged.pop(k, None)
            else:
                merged[k] = v
        return Ctx(self.t, self.cols, **merged)

    def fact(self) -> pd.DataFrame:
        f = self.t["_fact_with_dims"]
        mask = np.ones(len(f), dtype=bool)
        for key, allowed in self.filters.items():
            if key in FILTER_COLUMNS:
                mask &= f[FILTER_COLUMNS[key]].isin(allowed).to_numpy()
        return f[mask]

    def table(self, name: str, remove=(), dims_off=(), **calc) -> pd.DataFrame:
        df = self.t[name]
        mask = np.ones(len(df), dtype=bool)
        for key, col in DIM_TO_TABLE.items():                   # filters arriving from dimension tables
            if key in self.filters and key not in dims_off and col in df.columns:
                mask &= df[col].isin(self.filters[key]).to_numpy()
        for (table, col), allowed in self.cols.items():         # visual filters / axis on this table's own columns
            if table != name or remove == ALL or col in remove or col in calc:
                continue
            mask &= df[col].isin(allowed).to_numpy()
        for col, allowed in calc.items():                       # CALCULATE filter arguments
            mask &= df[col].isin(allowed if isinstance(allowed, (list, tuple, set)) else [allowed]).to_numpy()
        return df[mask]


def prepare(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The tables plus the fact joined to its dimensions (what Power BI's relationships do)."""
    out = dict(tables)
    out["_fact_with_dims"] = tables["fact_transactions"].merge(
        tables["dim_hour"][["elapsed_hour", "day_number", "hour_of_day_assumed"]], on="elapsed_hour", how="left")
    return out


def _div(a, b):
    return None if b in (0, None) or a is None or (isinstance(b, float) and np.isnan(b)) else a / b


def _co(value):
    """COALESCE ( value, 0 )."""
    return 0 if value is None else value


def _fmt_na(value, fmt: str) -> str:
    """A number inside a sentence: 'n/a' when it is undefined (the DAX writes IF ( ISBLANK ( x ), "n/a", FORMAT ( x, f ) ))."""
    return "n/a" if value is None else format_value(value, fmt)


def _selected(frame: pd.DataFrame, column: str):
    """SELECTEDVALUE: the single distinct value, else BLANK (None)."""
    values = frame[column].dropna().unique()
    if len(values) != 1:
        return None
    v = values[0]
    return float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v


def format_value(value, fmt: str) -> str:
    """Python rendering of a Power BI / DAX FORMAT format string (plain digits, en-US grouping)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "(blank)"
    if isinstance(value, str):
        return value
    if fmt.endswith("%"):
        decimals = len(fmt.split(".")[1]) - 1 if "." in fmt else 0
        return f"{100 * value:,.{decimals}f}%"
    if "." in fmt:
        decimals = len(fmt.split(".")[1])
        return f"{value:,.{decimals}f}" if "," in fmt else f"{value:.{decimals}f}"
    return f"{value:,.0f}" if "," in fmt else f"{value:.0f}"


# ---------------------------------------------------------------------------
# measures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Measure:
    name: str
    table: str            # home table in Power BI
    folder: str           # display folder
    dax: str
    fmt: str
    description: str
    oracle: Callable | None = field(default=None, compare=False)
    text: bool = False    # returns text (a subtitle or a colour), not a number
    calc: dict | None = field(default=None, compare=False)    # look-ups: the CALCULATE column filters, for the lint test


F1, F2, F3, F4, F5 = ("1 Actual labels (historical)", "2 Test window - model alerts (fixed scope)",
                      "3 Risk bands - predictions (follow the page's part filter)", "4 Model performance",
                      "5 Risk operations look-ups")


def build_measures(model_code: str) -> list[Measure]:
    """All DAX measures, in a valid paste order. ``model_code`` (the deployed model's name) comes from the results file."""
    T = "fact_transactions"
    m: list[Measure] = []

    def add(name, table, folder, dax, fmt, description, oracle=None, text=False, calc=None):
        m.append(Measure(name, table, folder, dax.strip(), fmt, description, oracle, text, calc))

    # fact helpers - they return what DAX returns, including BLANK (None):
    #   COUNTROWS / CALCULATE ( [Transactions], ... ) / DISTINCTCOUNTNOBLANK of nothing -> BLANK, never 0;
    #   SUM over no rows -> BLANK, but SUM over rows whose amounts are all 0 -> 0 (checked in Power BI's engine).
    # _co ( x ) mirrors COALESCE ( x, 0 ) and is used exactly where the DAX uses it.
    def _blank(k): return None if k == 0 else k
    def _sum(rows): return None if len(rows) == 0 else round(float(rows["amount"].sum()), 2)
    def n(c): return _blank(len(c.fact()))
    def frauds(c): return _blank(int(c.fact()["actual_fraud"].sum()))
    def genuine(c): return _blank(int((c.fact()["actual_fraud"] == 0).sum()))
    def amount(c): return _sum(c.fact())
    def fraud_value(c): return _sum(c.fact().loc[lambda f: f["actual_fraud"] == 1])
    def bursts(c): return _blank(int(c.fact()["fraud_burst_id"].dropna().nunique()))
    def fmt(v, f): return format_value(v, f)
    def rate(c): return _div(_co(frauds(c)), n(c))
    # CALCULATE ( ..., fact_transactions[is_exact_duplicate] = k ): intersects with a copy_status slicer (another column)
    def copies(c, k): return c.fact().loc[lambda f: f["is_exact_duplicate"] == k]

    # ---- 1. actual labels --------------------------------------------------------------------------------------------
    add("Transactions", T, F1, "COUNTROWS ( fact_transactions )", "#,0", "Number of transactions in the current filter context.", n)
    add("Actual Fraud Transactions", T, F1, "CALCULATE ( [Transactions], fact_transactions[actual_fraud] = 1 )", "#,0",
        "Transactions whose HISTORICAL label is fraud (not a prediction).", frauds)
    add("Legitimate Transactions", T, F1, "CALCULATE ( [Transactions], fact_transactions[actual_fraud] = 0 )", "#,0",
        "Transactions whose historical label is legitimate.", genuine)
    # Ratios: an empty count is BLANK in DAX, so the numerator is COALESCE ( x, 0 ) - a context WITH rows but no
    # frauds then shows 0, while a context with no rows (blank denominator) stays BLANK and empty categories stay hidden.
    add("Fraud Rate", T, F1, "DIVIDE ( COALESCE ( [Actual Fraud Transactions], 0 ), [Transactions] )", "0.000%",
        "Share of transactions labelled fraud.", rate)
    add("Total Amount", T, F1, "SUM ( fact_transactions[amount] )", "#,0.00",
        "Sum of amounts (labelled values; currency not stated).", amount)
    add("Labelled Fraud Value", T, F1, "CALCULATE ( [Total Amount], fact_transactions[actual_fraud] = 1 )", "#,0.00",
        "Sum of amounts of transactions labelled fraud - gross, before any recovery; never 'loss'.", fraud_value)
    add("Legitimate Value", T, F1, "CALCULATE ( [Total Amount], fact_transactions[actual_fraud] = 0 )", "#,0.00",
        "Sum of amounts of transactions labelled legitimate.",
        lambda c: _sum(c.fact().loc[lambda f: f["actual_fraud"] == 0]))
    add("Fraud Share of Value", T, F1, "DIVIDE ( COALESCE ( [Labelled Fraud Value], 0 ), [Total Amount] )", "0.00%",
        "Labelled fraud value as a share of all amounts.", lambda c: _div(_co(fraud_value(c)), amount(c)))
    add("Median Amount", T, F1, "MEDIAN ( fact_transactions[amount] )", "#,0.00",
        "Typical (middle) amount in the context - use with the actual label on rows.",
        lambda c: float(c.fact()["amount"].median()) if n(c) else None)
    add("Average Amount", T, F1, "AVERAGE ( fact_transactions[amount] )", "#,0.00",
        "Mean amount in the context - pulled up by a few large amounts.",
        lambda c: float(c.fact()["amount"].mean()) if n(c) else None)
    add("Fraud Bursts", T, F1, "DISTINCTCOUNTNOBLANK ( fact_transactions[fraud_burst_id] )", "#,0",
        "Distinct fraud bursts (labelled frauds at most 10 minutes apart, treated as one attack). Many frauds in an hour "
        "can be a single attack, so read hourly counts together with this. Duplicate copies carry no burst id.", bursts)
    # Chart versions: a line or column chart drops a BLANK point, so an hour WITH transactions but no fraud would be
    # skipped (the line jumps across it). These show 0 there and stay BLANK only where there are no rows at all.
    add("Actual Fraud Transactions (0 if none)", T, F1,
        "IF ( ISBLANK ( [Transactions] ), BLANK (), COALESCE ( [Actual Fraud Transactions], 0 ) )", "#,0",
        "Labelled frauds for charts over hours: 0 (not a gap) for an hour with transactions but no fraud.",
        lambda c: None if n(c) is None else _co(frauds(c)))
    add("Fraud Bursts (0 if none)", T, F1, "IF ( ISBLANK ( [Transactions] ), BLANK (), COALESCE ( [Fraud Bursts], 0 ) )", "#,0",
        "Fraud bursts for charts over hours: 0 (not a gap) for an hour with transactions but no fraud.",
        lambda c: None if n(c) is None else _co(bursts(c)))
    # Share of the scope: the denominator ignores the amount band, so it is never BLANK on an axis category - the guard
    # keeps an amount band with no rows at all hidden instead of drawing it at 0.0%.
    add("Share of Labelled Frauds", T, F1, """
IF (
    ISBLANK ( [Transactions] ),
    BLANK (),
    DIVIDE ( COALESCE ( [Actual Fraud Transactions], 0 ), CALCULATE ( [Actual Fraud Transactions], REMOVEFILTERS ( dim_amount_band ) ) )
)""", "0.0%", "Each amount band's share of the labelled frauds in the current scope.",
        lambda c: None if n(c) is None else _div(_co(frauds(c)), frauds(c.with_(amount_band=None))))
    add("Share of Labelled Fraud Value", T, F1, """
IF (
    ISBLANK ( [Transactions] ),
    BLANK (),
    DIVIDE ( COALESCE ( [Labelled Fraud Value], 0 ), CALCULATE ( [Labelled Fraud Value], REMOVEFILTERS ( dim_amount_band ) ) )
)""", "0.0%", "Each amount band's share of the labelled fraud value in the current scope.",
        lambda c: None if n(c) is None else _div(_co(fraud_value(c)), fraud_value(c.with_(amount_band=None))))
    add("Fraud Lift vs All Amount Bands", T, F1,
        "DIVIDE ( [Fraud Rate], CALCULATE ( [Fraud Rate], REMOVEFILTERS ( dim_amount_band ) ) )", "0.0",
        "Fraud rate of an amount band divided by the rate across all bands in the same scope (1.0 = average).",
        lambda c: _div(rate(c), rate(c.with_(amount_band=None))))
    add("Duplicate Copies", T, F1, "CALCULATE ( [Transactions], fact_transactions[is_exact_duplicate] = 1 )", "#,0",
        "Extra copies of identical records (kept in business totals, left out of modelling).",
        lambda c: _blank(len(copies(c, 1))))
    # Sentences: counts are COALESCE ( x, 0 ) (FORMAT of a BLANK is an empty string, which left gaps such as
    # "Includes  exact duplicate copies"); a sentence with no meaning in the context returns BLANK as a whole.
    add("Duplicate Note", T, F1, """
IF (
    ISBLANK ( [Transactions] ),
    BLANK (),
    "Includes " & FORMAT ( COALESCE ( [Duplicate Copies], 0 ), "#,0" ) & " exact duplicate copies ("
        & FORMAT ( COALESCE ( CALCULATE ( [Actual Fraud Transactions], fact_transactions[is_exact_duplicate] = 1 ), 0 ), "#,0" )
        & " labelled frauds). Without them: "
        & FORMAT ( COALESCE ( CALCULATE ( [Transactions], fact_transactions[is_exact_duplicate] = 0 ), 0 ), "#,0" ) & " transactions, "
        & FORMAT ( COALESCE ( CALCULATE ( [Actual Fraud Transactions], fact_transactions[is_exact_duplicate] = 0 ), 0 ), "#,0" )
        & " labelled frauds, labelled fraud value "
        & FORMAT ( COALESCE ( CALCULATE ( [Labelled Fraud Value], fact_transactions[is_exact_duplicate] = 0 ), 0 ), "#,0.00" )
        & ". The model and every test-window number use rows without copies."
)""", "", "Subtitle text for the whole-file cards.",
        lambda c: None if n(c) is None else (
                  f"Includes {fmt(len(copies(c, 1)), '#,0')} exact duplicate copies ({fmt(int(copies(c, 1)['actual_fraud'].sum()), '#,0')} "
                  f"labelled frauds). Without them: {fmt(len(copies(c, 0)), '#,0')} transactions, "
                  f"{fmt(int(copies(c, 0)['actual_fraud'].sum()), '#,0')} labelled frauds, labelled fraud value "
                  f"{fmt(_co(_sum(copies(c, 0).loc[lambda f: f['actual_fraud'] == 1])), '#,0.00')}. "
                  "The model and every test-window number use rows without copies."),
        text=True)

    # ---- 2. test window, fixed scope -----------------------------------------------------------------------------------
    # Fixed scope = the test window whatever the page's part filter AND whatever band is selected or cross-filtered.
    # A fixed filter first removes EVERY filter on its dimension: a visual that groups by a label (risk_band) also
    # filters that label's sort-by column (sort_order), and a filter argument on the label alone would keep that one.
    test = {"part": ["test"], "band": None}
    test_dax = 'REMOVEFILTERS ( dim_part ), REMOVEFILTERS ( dim_risk_band ), dim_part[time_split_part] = "test"'
    add("Test Transactions", T, F2, f"CALCULATE ( [Transactions], {test_dax} )", "#,0",
        "Transactions in the chronological test window (ignores part and band filters).", lambda c: n(c.with_(**test)))
    add("Test Actual Frauds", T, F2, f"CALCULATE ( [Actual Fraud Transactions], {test_dax} )", "#,0",
        "Labelled frauds in the test window.", lambda c: frauds(c.with_(**test)))
    add("Test Alerts", T, F2,
        f'CALCULATE ( [Transactions], {test_dax}, dim_risk_band[risk_band] = "High" )', "#,0",
        "Model alerts (High band) in the test window - PREDICTIONS sent to review, not confirmed fraud.",
        lambda c: n(c.with_(part=["test"], band=["High"])))
    add("Test Alerts Labelled Fraud", T, F2,
        f'CALCULATE ( [Actual Fraud Transactions], {test_dax}, dim_risk_band[risk_band] = "High" )', "#,0",
        "Test-window alerts whose historical label is fraud.", lambda c: frauds(c.with_(part=["test"], band=["High"])))
    add("Test Genuine Payments Alerted", T, F2,
        f'CALCULATE ( [Legitimate Transactions], {test_dax}, dim_risk_band[risk_band] = "High" )', "#,0",
        "Test-window alerts whose historical label is legitimate (false alarms).",
        lambda c: genuine(c.with_(part=["test"], band=["High"])))
    add("Test Fraud Bursts", T, F2, f"CALCULATE ( [Fraud Bursts], {test_dax} )", "#,0",
        "Fraud bursts (attacks) in the test window - the real sample size behind every test interval.",
        lambda c: bursts(c.with_(**test)))
    add("Test Frauds Alerted Text", T, F2, """
IF (
    ISBLANK ( [Test Actual Frauds] ),
    BLANK (),
    FORMAT ( COALESCE ( [Test Alerts Labelled Fraud], 0 ), "#,0" ) & " of " & FORMAT ( [Test Actual Frauds], "#,0" )
        & " labelled frauds in the test window were alerted ("
        & FORMAT ( DIVIDE ( COALESCE ( [Test Alerts Labelled Fraud], 0 ), [Test Actual Frauds] ), "0%" ) & ")"
)""", "", "Card subtitle with its denominator.",
        lambda c: None if frauds(c.with_(**test)) is None else (
                  f"{fmt(_co(frauds(c.with_(part=['test'], band=['High']))), '#,0')} of {fmt(frauds(c.with_(**test)), '#,0')} "
                  f"labelled frauds in the test window were alerted ("
                  f"{fmt(_div(_co(frauds(c.with_(part=['test'], band=['High']))), frauds(c.with_(**test))), '0%')})"), text=True)

    def part_hours(c, column, how):
        d = c.t["dim_part"]
        return float(getattr(d.loc[d["time_split_part"] == "test", column], how)())
    add("Test Window Text", T, F2, """
"Model scope: test window only - elapsed hours "
    & FORMAT ( CALCULATE ( MIN ( dim_part[first_elapsed_hour] ), REMOVEFILTERS ( dim_part ), dim_part[time_split_part] = "test" ), "0.0" )
    & " to "
    & FORMAT ( CALCULATE ( MAX ( dim_part[last_elapsed_hour] ), REMOVEFILTERS ( dim_part ), dim_part[time_split_part] = "test" ), "0.0" )
    & ", " & FORMAT ( COALESCE ( [Test Transactions], 0 ), "#,0" ) & " transactions, "
    & FORMAT ( COALESCE ( [Test Actual Frauds], 0 ), "#,0" ) & " labelled frauds"
""", "", "Header text of the prediction card group.",
        lambda c: (f"Model scope: test window only - elapsed hours {fmt(part_hours(c, 'first_elapsed_hour', 'min'), '0.0')} to "
                   f"{fmt(part_hours(c, 'last_elapsed_hour', 'max'), '0.0')}, {fmt(_co(n(c.with_(**test))), '#,0')} transactions, "
                   f"{fmt(_co(frauds(c.with_(**test))), '#,0')} labelled frauds"), text=True)

    # ---- 3. risk bands (follow the page filter on part) ---------------------------------------------------------------
    scored = {"band": list(SCORED_BANDS)}

    def tp(c): return frauds(c.with_(band=["High"]))
    def fp(c): return genuine(c.with_(band=["High"]))
    def fn(c): return frauds(c.with_(band=["Medium", "Low"]))
    def tn(c): return genuine(c.with_(band=["Medium", "Low"]))
    def precision(c): return _div(_co(tp(c)), _co(tp(c)) + _co(fp(c)))
    def recall(c): return _div(_co(tp(c)), _co(tp(c)) + _co(fn(c)))
    def f1(c):
        p, r = precision(c), recall(c)
        return None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)
    def value_share_alerted(c):
        return _div(_co(fraud_value(c.with_(band=["High"]))), fraud_value(c.with_(**scored)))

    # These follow the page's part filter but fix the band: REMOVEFILTERS ( dim_risk_band ) first, so clicking a band
    # row (which filters risk_band AND its sort column) never changes a card - it once made Alerts per 1000 = 1000.
    band_off = "REMOVEFILTERS ( dim_risk_band )"
    add("Scored Transactions", T, F3, f"CALCULATE ( [Transactions], {band_off}, dim_risk_band[is_scored] = 1 )", "#,0",
        "Transactions the model scored out-of-sample (validation + test only), whatever band is selected.",
        lambda c: n(c.with_(**scored)))
    add("Alerts (High Band)", T, F3, f'CALCULATE ( [Transactions], {band_off}, dim_risk_band[risk_band] = "High" )', "#,0",
        "Model alerts in the current scope - predictions, not confirmed fraud.", lambda c: n(c.with_(band=["High"])))
    add("Alerted Labelled Frauds (TP)", T, F3,
        f'CALCULATE ( [Actual Fraud Transactions], {band_off}, dim_risk_band[risk_band] = "High" )',
        "#,0", "True positives: alerts whose historical label is fraud.", tp)
    add("Genuine Payments Alerted (FP)", T, F3,
        f'CALCULATE ( [Legitimate Transactions], {band_off}, dim_risk_band[risk_band] = "High" )',
        "#,0", "False positives: alerts whose historical label is legitimate.", fp)
    add("Labelled Frauds Not Alerted (FN)", T, F3,
        f'CALCULATE ( [Actual Fraud Transactions], {band_off}, dim_risk_band[risk_band] IN {{ "Medium", "Low" }} )', "#,0",
        "False negatives: labelled frauds the model scored but did not alert. 'Not scored' rows are never counted.", fn)
    add("Genuine Payments Not Alerted (TN)", T, F3,
        f'CALCULATE ( [Legitimate Transactions], {band_off}, dim_risk_band[risk_band] IN {{ "Medium", "Low" }} )', "#,0",
        "True negatives among scored rows.", tn)
    tp0, fp0, fn0 = ("COALESCE ( [Alerted Labelled Frauds (TP)], 0 )", "COALESCE ( [Genuine Payments Alerted (FP)], 0 )",
                     "COALESCE ( [Labelled Frauds Not Alerted (FN)], 0 )")
    add("Precision (High Band)", T, F3, f"DIVIDE ( {tp0}, {tp0} + {fp0} )", "0.000",
        "Share of alerts that were labelled fraud (0 when alerts exist but none was fraud; BLANK when there are no alerts).",
        precision)
    add("Recall (High Band)", T, F3, f"DIVIDE ( {tp0}, {tp0} + {fn0} )", "0.000",
        "Share of scored labelled frauds that were alerted.", recall)
    add("F1 (High Band)", T, F3,
        "DIVIDE ( 2 * [Precision (High Band)] * [Recall (High Band)], [Precision (High Band)] + [Recall (High Band)] )", "0.000",
        "Harmonic mean of precision and recall.", f1)
    add("Alerts per 1000 Scored", T, F3, "DIVIDE ( COALESCE ( [Alerts (High Band)], 0 ), [Scored Transactions] ) * 1000", "0.00",
        "Alert rate against the budget (the High band was set at the validation budget).",
        lambda c: None if n(c.with_(**scored)) is None else 1000 * _co(n(c.with_(band=["High"]))) / n(c.with_(**scored)))
    # A ROW measure (band on rows): no COALESCE on purpose, so a band with no rows in the scope stays BLANK and hidden.
    add("Band per 1000 Scored", T, F3,
        "DIVIDE ( [Transactions], CALCULATE ( [Transactions], REMOVEFILTERS ( dim_risk_band ), dim_risk_band[is_scored] = 1 ) ) * 1000",
        "0.00", "Rows of a band per 1,000 scored transactions (use with the band on rows).",
        lambda c: None if n(c) is None or n(c.with_(**scored)) is None else 1000 * n(c) / n(c.with_(**scored)))
    add("Labelled Fraud Value Alerted", T, F3,
        f'CALCULATE ( [Labelled Fraud Value], {band_off}, dim_risk_band[risk_band] = "High" )', "#,0.00",
        "Labelled fraud value inside alerted transactions - reachable only if those payments were HELD in real time.",
        lambda c: fraud_value(c.with_(band=["High"])))
    add("Share of Labelled Fraud Value Alerted", T, F3, """
DIVIDE (
    COALESCE ( [Labelled Fraud Value Alerted], 0 ),
    CALCULATE ( [Labelled Fraud Value], REMOVEFILTERS ( dim_risk_band ), dim_risk_band[is_scored] = 1 )
)""", "0.0%", "Share of the scored labelled fraud value that sits in alerted transactions (gross; hold upper bound).",
        value_share_alerted)
    add("Genuine Payments per Alerted Fraud", T, F3,
        f"DIVIDE ( {fp0}, [Alerted Labelled Frauds (TP)] )", "0.00",
        "False alarms an analyst reviews for each labelled fraud found.", lambda c: _div(_co(fp(c)), tp(c)))

    def band_mix(c):
        code = _selected(c.table("band_mix_metric"), "metric_code")
        return {"transactions": n, "frauds": frauds, "fraud_value": fraud_value}.get(code, lambda _: None)(c)
    add("Band Mix Value", T, F3, """
SWITCH (
    SELECTEDVALUE ( band_mix_metric[metric_code] ),
    "transactions", [Transactions],
    "frauds", [Actual Fraud Transactions],
    "fraud_value", [Labelled Fraud Value]
)""", "#,0.00", "Value for the 'what each band holds' 100% bar (metric on the axis, band in the legend).", band_mix)
    add("High Band Takeaway", T, F3, """
IF (
    ISBLANK ( [Scored Transactions] ),
    BLANK (),
    "High band: " & FORMAT ( DIVIDE ( COALESCE ( [Alerts (High Band)], 0 ), [Scored Transactions] ), "0.00%" )
        & " of transactions hold "
        & IF ( ISBLANK ( [Recall (High Band)] ), "n/a", FORMAT ( [Recall (High Band)], "0.0%" ) ) & " of labelled frauds and "
        & IF ( ISBLANK ( [Share of Labelled Fraud Value Alerted] ), "n/a", FORMAT ( [Share of Labelled Fraud Value Alerted], "0.0%" ) )
        & " of labelled fraud value"
)""", "", "Subtitle of the band mix bar (computed, never typed); BLANK where nothing was scored.",
        lambda c: None if n(c.with_(**scored)) is None else (
                  f"High band: {fmt(_div(_co(n(c.with_(band=['High']))), n(c.with_(**scored))), '0.00%')} of transactions hold "
                  f"{_fmt_na(recall(c), '0.0%')} of labelled frauds and {_fmt_na(value_share_alerted(c), '0.0%')} "
                  "of labelled fraud value"),
        text=True)

    # ---- 4. model performance ------------------------------------------------------------------------------------------
    def lookup_calc(metric, op):
        return {"model_code": model_code, "eval_code": "test_time", "op_code": op, "metric_code": metric}

    def lookup(column, metric, op="ranking"):
        return lambda c: _selected(c.table("model_metrics", remove=ALL, dims_off=("op",), **lookup_calc(metric, op)), column)

    def lookup_dax(column, metric, op="ranking"):
        return f"""
CALCULATE (
    SELECTEDVALUE ( model_metrics[{column}] ),
    REMOVEFILTERS ( model_metrics ),
    REMOVEFILTERS ( dim_operating_point ),
    model_metrics[model_code] = "{model_code}",
    model_metrics[eval_code] = "test_time",
    model_metrics[op_code] = "{op}",
    model_metrics[metric_code] = "{metric}"
)"""

    for metric, label in (("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")):
        add(f"Test {label}", "model_metrics", F4, lookup_dax("value", metric), "0.000",
            f"{label} of the chosen model on the chronological test window (ranking metric - no threshold).",
            lookup("value", metric), calc=lookup_calc(metric, "ranking"))
        add(f"Test {label} Low", "model_metrics", F4, lookup_dax("ci_low_95", metric), "0.000",
            "Lower end of the 95% burst-bootstrap interval.", lookup("ci_low_95", metric), calc=lookup_calc(metric, "ranking"))
        add(f"Test {label} High", "model_metrics", F4, lookup_dax("ci_high_95", metric), "0.000",
            "Upper end of the 95% burst-bootstrap interval.", lookup("ci_high_95", metric), calc=lookup_calc(metric, "ranking"))
        add(f"Test {label} Interval Text", "model_metrics", F4, f"""
"95% interval " & FORMAT ( [Test {label} Low], "0.000" ) & " to " & FORMAT ( [Test {label} High], "0.000" )
    & " - approximate, rests on " & FORMAT ( COALESCE ( [Test Fraud Bursts], 0 ), "0" ) & " attack bursts. Ranking metric (no threshold)."
""", "", "Card subtitle.",
            lambda c, mt=metric: (f"95% interval {fmt(lookup('ci_low_95', mt)(c), '0.000')} to {fmt(lookup('ci_high_95', mt)(c), '0.000')}"
                                  f" - approximate, rests on {fmt(_co(bursts(c.with_(**test))), '0')} attack bursts. Ranking metric (no threshold)."),
            text=True)
    band_metric = {"precision": precision, "recall": recall, "f1": f1}
    for metric, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
        add(f"Test {label}", T, F4,
            f'CALCULATE ( [{label} (High Band)], REMOVEFILTERS ( dim_part ), dim_part[time_split_part] = "test" )', "0.000",
            f"{label} at the High band (2 per 1,000) on the test window, computed from the fact table.",
            lambda c, fn_=band_metric[metric]: fn_(c.with_(part=["test"])))
        add(f"Test {label} Interval Text", "model_metrics", F4, f"""
"95% interval " & FORMAT ( {lookup_dax("ci_low_95", metric, "budget_2").strip()}, "0.000" ) & " to "
    & FORMAT ( {lookup_dax("ci_high_95", metric, "budget_2").strip()}, "0.000" ) & " - approximate (attack bursts)"
""", "", "Card subtitle (interval from the Phase 5 burst bootstrap).",
            lambda c, mt=metric: (f"95% interval {fmt(lookup('ci_low_95', mt, 'budget_2')(c), '0.000')} to "
                                  f"{fmt(lookup('ci_high_95', mt, 'budget_2')(c), '0.000')} - approximate (attack bursts)"), text=True)
    add("Test No-Skill PR-AUC", T, F4, "DIVIDE ( COALESCE ( [Test Actual Frauds], 0 ), [Test Transactions] )", "0.0000",
        "PR-AUC of a model with no skill = the test fraud rate; compare the Test PR-AUC with this, not with 0.5.",
        lambda c: _div(_co(frauds(c.with_(**test))), n(c.with_(**test))))
    add("Model Metric", "model_metrics", F4, "SELECTEDVALUE ( model_metrics[value] )", "0.000",
        "Value of one (model, evaluation set, operating point, metric) cell - BLANK if the cell is ambiguous.",
        lambda c: _selected(c.table("model_metrics"), "value"))
    add("Model Metric Low", "model_metrics", F4, "SELECTEDVALUE ( model_metrics[ci_low_95] )", "0.000", "95% interval, lower end.",
        lambda c: _selected(c.table("model_metrics"), "ci_low_95"))
    add("Model Metric High", "model_metrics", F4, "SELECTEDVALUE ( model_metrics[ci_high_95] )", "0.000",
        "95% interval, upper end.", lambda c: _selected(c.table("model_metrics"), "ci_high_95"))
    add("Metric Font Colour", "model_metrics", F4,
        f'IF ( SELECTEDVALUE ( model_metrics[eval_code] ) = "test_random", "{CONTEXT_GREY}", "{INK}" )', "",
        "Font colour rule: the random-split row (optimistic, different rows) in grey.",
        lambda c: CONTEXT_GREY if _selected(c.table("model_metrics"), "eval_code") == "test_random" else INK, text=True)

    def cm_count(c, remove=()):
        if len(c.filters.get("op", [])) != 1:
            return None
        rows = c.table("confusion_matrix_test", remove=remove)
        return None if len(rows) == 0 else int(rows["count"].sum())                   # SUM over no rows is BLANK
    add("CM Count", "confusion_matrix_test", F4,
        "IF ( HASONEVALUE ( dim_operating_point[op_code] ), SUM ( confusion_matrix_test[count] ) )", "#,0",
        "Confusion-matrix count at ONE operating point (BLANK if several are selected).", cm_count)
    add("CM Row Share", "confusion_matrix_test", F4, """
DIVIDE (
    [CM Count],
    CALCULATE ( [CM Count], REMOVEFILTERS ( confusion_matrix_test[predicted], confusion_matrix_test[predicted_sort] ) )
)""", "0.0%", "Share of the actual-label row (e.g. of the labelled frauds, how many were alerted).",
        lambda c: _div(cm_count(c), cm_count(c, remove=("predicted", "predicted_sort"))))
    add("Validation PR-AUC", "model_comparison_validation", F4, "SELECTEDVALUE ( model_comparison_validation[pr_auc] )", "0.000",
        "Validation PR-AUC of one candidate (the comparison that chose the model).",
        lambda c: _selected(c.table("model_comparison_validation"), "pr_auc"))
    add("Validation PR-AUC Low", "model_comparison_validation", F4, "SELECTEDVALUE ( model_comparison_validation[pr_auc_low] )",
        "0.000", "95% interval, lower end.", lambda c: _selected(c.table("model_comparison_validation"), "pr_auc_low"))
    add("Validation PR-AUC High", "model_comparison_validation", F4, "SELECTEDVALUE ( model_comparison_validation[pr_auc_high] )",
        "0.000", "95% interval, upper end.", lambda c: _selected(c.table("model_comparison_validation"), "pr_auc_high"))
    add("Chosen Bar Colour", "model_comparison_validation", F4,
        f'IF ( SELECTEDVALUE ( model_comparison_validation[is_chosen] ) = 1, "{ACCENT}", "{CONTEXT_GREY}" )', "",
        "Colour rule for the comparison bars: the chosen model in the accent colour, every other candidate grey.",
        lambda c: ACCENT if _selected(c.table("model_comparison_validation"), "is_chosen") == 1 else CONTEXT_GREY, text=True)
    add("Curve Y", "curve_points", F4, "MAX ( curve_points[y] )", "0.000",
        "y of a curve point (each x appears once per curve, so MAX never combines two points).",
        lambda c: float(c.table("curve_points")["y"].max()) if len(c.table("curve_points")) else None)

    # ---- 5. risk operations look-ups (follow the page filter on part) --------------------------------------------------
    add("Exposure Share", "risk_exposure", F5, "SELECTEDVALUE ( risk_exposure[share] )", "0.0%",
        "Share of the part's labelled fraud value reachable by one action at one review delay (BLANK if ambiguous).",
        lambda c: _selected(c.table("risk_exposure"), "share"))
    hold_calc = {"action_code": "A", "is_high_band_budget": 1}
    hold_remove = ("review_minutes", "action", "action_sort")
    add("Hold Share (A)", "risk_exposure", F5, """
CALCULATE (
    SELECTEDVALUE ( risk_exposure[share] ),
    REMOVEFILTERS ( risk_exposure[review_minutes], risk_exposure[action], risk_exposure[action_sort] ),
    risk_exposure[action_code] = "A",
    risk_exposure[is_high_band_budget] = 1
)""", "0.0%", "Action A (real-time hold) at the High-band budget, as a flat reference line next to the B curve. It "
        "removes the chart's own filters on the action and the review delay.",
        lambda c: _selected(c.table("risk_exposure", remove=hold_remove, **hold_calc), "share"),
        calc={**hold_calc, "_remove": list(hold_remove)})
    b0_calc = {"action_code": "B", "review_minutes": 0, "is_high_band_budget": 1}
    add("Review Share at 0 Minutes (B)", "risk_exposure", F5, """
CALCULATE (
    SELECTEDVALUE ( risk_exposure[share] ),
    REMOVEFILTERS ( risk_exposure[action], risk_exposure[action_sort] ),
    risk_exposure[action_code] = "B",
    risk_exposure[review_minutes] = 0,
    risk_exposure[is_high_band_budget] = 1
)""", "0.0%", "Action B with an instant review (the most a review after the payment can reach).",
        lambda c: _selected(c.table("risk_exposure", remove=("action", "action_sort"), **b0_calc), "share"),
        calc={**b0_calc, "_remove": ["action", "action_sort"]})

    def b0_range(c, column):
        return _selected(c.table("risk_exposure", remove=("action", "action_sort"), **b0_calc), column)
    for column, suffix, what in (("share_one_burst_left_out_low", "Low", "lowest"), ("share_one_burst_left_out_high", "High", "highest")):
        add(f"Review Share at 0 Minutes (B) {suffix}", "risk_exposure", F5, f"""
CALCULATE (
    SELECTEDVALUE ( risk_exposure[{column}] ),
    REMOVEFILTERS ( risk_exposure[action], risk_exposure[action_sort] ),
    risk_exposure[action_code] = "B",
    risk_exposure[review_minutes] = 0,
    risk_exposure[is_high_band_budget] = 1
)""", "0.0%", f"The {what} B-at-0-minutes share when any one attack burst is left out (how much one attack moves it).",
            lambda c, col_=column: b0_range(c, col_), calc={**b0_calc, "_remove": ["action", "action_sort"]})
    add("Exposure Range Text", "risk_exposure", F5, """
IF (
    ISBLANK ( [Review Share at 0 Minutes (B)] ) || ISBLANK ( [Review Share at 0 Minutes (B) Low] )
        || ISBLANK ( [Review Share at 0 Minutes (B) High] ),
    BLANK (),
    "B at 0 minutes: " & FORMAT ( [Review Share at 0 Minutes (B)], "0%" ) & " (between "
        & FORMAT ( [Review Share at 0 Minutes (B) Low], "0%" ) & " and " & FORMAT ( [Review Share at 0 Minutes (B) High], "0%" )
        & " if any one attack is left out). A and B overlap - never add them."
)""", "", "Subtitle of the exposure chart; BLANK unless exactly one part (page filter) is in scope.",
        lambda c: None if None in (b0_range(c, "share"), b0_range(c, "share_one_burst_left_out_low"),
                                   b0_range(c, "share_one_burst_left_out_high")) else (
                  f"B at 0 minutes: {fmt(b0_range(c, 'share'), '0%')} (between {fmt(b0_range(c, 'share_one_burst_left_out_low'), '0%')}"
                  f" and {fmt(b0_range(c, 'share_one_burst_left_out_high'), '0%')} if any one attack is left out). A and B overlap - "
                  "never add them."), text=True)
    add("Queue Frauds Reviewed in 30 min", "risk_queue_replay", F5,
        "SELECTEDVALUE ( risk_queue_replay[frauds_reviewed_within_30_min] )", "#,0",
        "Fraud reviews finished within 30 minutes of the alert in the time-ordered queue replay (one capacity, one policy).",
        lambda c: _selected(c.table("risk_queue_replay"), "frauds_reviewed_within_30_min"))
    add("Queue Denominator Text", "risk_queue_replay", F5, """
IF (
    ISBLANK ( [Test Actual Frauds] ),
    BLANK (),
    "Out of " & FORMAT ( COALESCE ( [Test Alerts Labelled Fraud], 0 ), "#,0" ) & " alerted labelled frauds ("
        & FORMAT ( [Test Actual Frauds], "#,0" ) & " in the test window; the "
        & FORMAT ( [Test Actual Frauds] - COALESCE ( [Test Alerts Labelled Fraud], 0 ), "#,0" ) & " not alerted never reach the queue)"
)""", "", "Subtitle of the queue chart, so a count is never read without its denominator.",
        lambda c: None if frauds(c.with_(**test)) is None else (
                  f"Out of {fmt(_co(frauds(c.with_(part=['test'], band=['High']))), '#,0')} alerted labelled frauds "
                  f"({fmt(frauds(c.with_(**test)), '#,0')} in the test window; the "
                  f"{fmt(frauds(c.with_(**test)) - _co(frauds(c.with_(part=['test'], band=['High']))), '#,0')} not alerted never "
                  "reach the queue)"), text=True)
    for col, name, what in (("alerts", "Control Rows in Band", "rows of the band in the hour (alerts for High, watch-list rows for Medium)"),
                            ("expected_from_budget", "Control Expected", "rows the budget predicts for the hour"),
                            ("control_low_99", "Control Low 99", "lower 99% Poisson limit"),
                            ("control_high_99", "Control High 99", "upper 99% Poisson limit")):
        add(name, "alert_rate_control", F5, f"SELECTEDVALUE ( alert_rate_control[{col}] )", "0.0",
            f"Control chart line: {what}.", lambda c, col_=col: _selected(c.table("alert_rate_control"), col_))
    return m


# ---------------------------------------------------------------------------
# checks: what each visual must show in Power BI (computed by the oracles), in that visual's exact filter state
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Check:
    page: str
    where: str           # exactly where to read the value in Power BI
    measure: str
    filters: dict        # the same state for the oracle: dimension filters ...
    cols: dict = field(default_factory=dict)   # ... and filters on summary-table columns (visual filters, axis values)
    note: str = ""


P1, P2, P3, P4, P5, PC = ("1 Executive overview", "2 Transaction analysis", "3 Financial risk (test window)",
                          "4 Model performance", "5 Alert operations (test window)", "Checks page")


def checks(tables: dict) -> list[Check]:
    t = {"part": ["test"]}
    mc, cm, ex, rq = "model_metrics", "confusion_matrix_test", "risk_exposure", "risk_queue_replay"
    comp = tables["model_comparison_validation"]
    chosen_label = comp.loc[comp["is_chosen"] == 1, "model_label"].item()
    runner_label = comp.loc[(comp["is_chosen"] == 0) & (comp["is_baseline"] == 0), "model_label"].iloc[0]
    mm = tables["model_metrics"]
    test_labels = dict(zip(mm["eval_code"], mm["evaluation_set"]))
    two_tests = [test_labels["test_time"], test_labels["test_random"]]
    chosen_test_label = mm.loc[(mm["eval_code"] == "test_time") & (mm["family"] != "Baseline"), "model_label"].iloc[0]
    random_label = mm.loc[mm["eval_code"] == "test_random", "model_label"].iloc[0]
    v14_label = mm.loc[mm["model_code"] == "logreg_v14_only", "model_label"].iloc[0]
    pr_label = mm.loc[mm["metric_code"] == "pr_auc", "metric"].iloc[0]
    actions = dict(zip(tables[ex]["action_code"], tables[ex]["action"]))
    high_budget = float(tables["dim_risk_band"].set_index("risk_band").loc["High", "band_budget_per_1000"])
    policies = dict(zip(tables[rq]["policy_code"], tables[rq]["policy"]))
    curve = tables["curve_points"]
    test_pr = curve[(curve["eval_code"] == "test_time") & (curve["curve_code"] == "pr")].sort_values("x")
    x_point = float(test_pr.loc[test_pr["x"] >= 0.75, "x"].iloc[0])
    metric_labels = dict(zip(tables["band_mix_metric"]["metric_code"], tables["band_mix_metric"]["metric"]))
    cmlab = {"fraud": "Fraud (actual label)", "legit": "Legitimate (actual label)", "alert": "Alert (predicted high risk)",
             "none": "No alert"}
    exposure_line = {(ex, "action"): [actions["B"]], (ex, "budget_per_1000"): [high_budget]}
    per_hour = tables["fact_transactions"].groupby("elapsed_hour")["actual_fraud"].agg(["size", "sum"])
    quiet_hour = int(per_hour[(per_hour["size"] > 0) & (per_hour["sum"] == 0)].index.min())   # rows, but no labelled fraud
    out = [
        Check(P1, "Card: Transactions", "Transactions", {}),
        Check(P1, "Card: Actual frauds", "Actual Fraud Transactions", {}),
        Check(P1, "Card: Fraud rate", "Fraud Rate", {}),
        Check(P1, "Card: Labelled fraud value", "Labelled Fraud Value", {}),
        Check(P1, "Card: Alerts - High band (test window)", "Test Alerts", {}),
        Check(P1, "Card: Alerts labelled fraud", "Test Alerts Labelled Fraud", {}),
        Check(P1, "Card: Genuine payments alerted", "Test Genuine Payments Alerted", {}),
        Check(P1, "Card subtitle of 'Alerts' (text)", "Test Frauds Alerted Text", {}),
        Check(P1, "Text card above group B (text)", "Test Window Text", {}),
        Check(P1, f"Bottom line chart, hour {quiet_hour} (transactions but no labelled fraud - the line must touch 0)",
              "Actual Fraud Transactions (0 if none)", {"hour": [quiet_hour]}, note="a gap here means the chart uses the plain count"),
        Check(P1, "Amount table: Fraud row, Median", "Median Amount", {"actual": [1]}),
        Check(P1, "Amount table: Legitimate row, Median", "Median Amount", {"actual": [0]}),
        Check(P1, "Amount table: Fraud row, Average", "Average Amount", {"actual": [1]}),
        Check(P1, "Amount table: Legitimate row, Average", "Average Amount", {"actual": [0]}),
        Check(P2, "Bar chart 1, bar >1,000, 'Share of Labelled Frauds' (all slicers on All)", "Share of Labelled Frauds",
              {"amount_band": [8]}),
        Check(P2, "Bar chart 1, bar >1,000, 'Share of Labelled Fraud Value' (all slicers on All)", "Share of Labelled Fraud Value",
              {"amount_band": [8]}),
        Check(P2, "Column chart 2, first column 0 (zero) (all slicers on All)", "Fraud Rate", {"amount_band": [1]}),
        Check(P2, "Column chart 2, tooltip of >0 to 1 (all slicers on All)", "Fraud Lift vs All Amount Bands", {"amount_band": [2]}),
        Check(P2, "Column chart 3, column 11:00 (all slicers on All)", "Actual Fraud Transactions (0 if none)", {"hour_of_day": [11]}),
        Check(P2, "Column chart 3, column 11:00 (all slicers on All)", "Fraud Bursts (0 if none)", {"hour_of_day": [11]},
              note="many frauds, few attacks"),
        Check(P3, "Band matrix, High row, Transactions", "Transactions", {**t, "band": ["High"]}),
        Check(P3, "Band matrix, High row, Band per 1000 Scored", "Band per 1000 Scored", {**t, "band": ["High"]}),
        Check(P3, "Band matrix, High row, Actual Fraud Transactions", "Actual Fraud Transactions", {**t, "band": ["High"]}),
        Check(P3, "Band matrix, High row, Fraud Bursts", "Fraud Bursts", {**t, "band": ["High"]}),
        Check(P3, "Band matrix, High row, Labelled Fraud Value", "Labelled Fraud Value", {**t, "band": ["High"]}),
        Check(P3, "Band matrix, Medium row, Transactions", "Transactions", {**t, "band": ["Medium"]}),
        Check(P3, "Band matrix, Medium row, Actual Fraud Transactions", "Actual Fraud Transactions", {**t, "band": ["Medium"]}),
        Check(P3, "Band matrix, Low row, Actual Fraud Transactions", "Actual Fraud Transactions", {**t, "band": ["Low"]}),
        Check(P3, "100% bar, 'Labelled frauds' bar, High segment (tooltip)", "Band Mix Value", {**t, "band": ["High"]},
              {("band_mix_metric", "metric"): [metric_labels["frauds"]]}, "the segment is this value's share of the bar"),
        Check(P3, "100% bar subtitle (text)", "High Band Takeaway", t),
        Check(P3, "Card: Share of labelled fraud value alerted", "Share of Labelled Fraud Value Alerted", t),
        Check(P3, "Card: Genuine payments per alerted fraud", "Genuine Payments per Alerted Fraud", t),
        Check(P3, "Card: Alerts per 1000 scored", "Alerts per 1000 Scored", t),
        *[Check(P3, f"Exposure line chart, B point at {m_} min (hover)", "Exposure Share", t,
                {**exposure_line, (ex, "review_minutes"): [m_]}) for m_ in sorted(tables[ex]["review_minutes"].dropna().unique())],
        Check(P3, "Exposure line chart, A line at any point (hover)", "Hold Share (A)", t,
              {**exposure_line, (ex, "review_minutes"): [5]}),
        Check(P3, "Exposure chart subtitle (text)", "Exposure Range Text", t, exposure_line),
        Check(P4, "Card: PR-AUC", "Test PR-AUC", {}),
        Check(P4, "PR-AUC card subtitle (text)", "Test PR-AUC Interval Text", {}),
        Check(P4, "Card: No-skill PR-AUC", "Test No-Skill PR-AUC", {}),
        Check(P4, "Card: ROC-AUC", "Test ROC-AUC", {}),
        Check(P4, "Card: Precision", "Test Precision", {}),
        Check(P4, "Card: Recall", "Test Recall", {}),
        Check(P4, "Card: F1", "Test F1", {}),
        Check(P4, "Recall card subtitle (text)", "Test Recall Interval Text", {}),
        Check(P4, "Confusion matrix, Fraud row x Alert column, CM Count", "CM Count", {"op": ["budget_2"]},
              {(cm, "actual"): [cmlab["fraud"]], (cm, "predicted"): [cmlab["alert"]]}),
        Check(P4, "Confusion matrix, Legitimate row x Alert column, CM Count", "CM Count", {"op": ["budget_2"]},
              {(cm, "actual"): [cmlab["legit"]], (cm, "predicted"): [cmlab["alert"]]}),
        Check(P4, "Confusion matrix, Fraud row x No alert column, CM Count", "CM Count", {"op": ["budget_2"]},
              {(cm, "actual"): [cmlab["fraud"]], (cm, "predicted"): [cmlab["none"]]}),
        Check(P4, "Confusion matrix, Legitimate row x No alert column, CM Count", "CM Count", {"op": ["budget_2"]},
              {(cm, "actual"): [cmlab["legit"]], (cm, "predicted"): [cmlab["none"]]}),
        Check(P4, "Confusion matrix, Fraud row x Alert column, CM Row Share", "CM Row Share", {"op": ["budget_2"]},
              {(cm, "actual"): [cmlab["fraud"]], (cm, "predicted"): [cmlab["alert"]]}),
        Check(P4, "Confusion matrix, Legitimate row x Alert column, CM Row Share", "CM Row Share", {"op": ["budget_2"]},
              {(cm, "actual"): [cmlab["legit"]], (cm, "predicted"): [cmlab["alert"]]}),
        Check(P4, f"Validation bars, bar '{chosen_label}' (accent colour)", "Validation PR-AUC", {},
              {("model_comparison_validation", "model_label"): [chosen_label]}),
        Check(P4, f"Validation bars, bar '{runner_label}' (grey)", "Validation PR-AUC", {},
              {("model_comparison_validation", "model_label"): [runner_label]}),
        *[Check(P4, f"Test matrix, row '{label}', column {pr_label}", "Model Metric", {"op": ["ranking"]},
                {(mc, "model_label"): [label], (mc, "metric"): [pr_label], (mc, "evaluation_set"): two_tests})
          for label in (chosen_test_label, random_label, v14_label)],
        Check(P4, f"PR curve, test line at recall x = {x_point:.6f} (hover)", "Curve Y", {},
              {("curve_points", "curve_code"): ["pr"], ("curve_points", "eval_code"): ["test_time"], ("curve_points", "x"): [x_point]}),
        Check(P5, "Card above the alert list: Test Alerts (= rows in the list)", "Test Alerts", t),
        Check(P5, "High control chart, hour 41, Control Rows in Band", "Control Rows in Band", {**t, "band": ["High"], "hour": [41]}),
        Check(P5, "High control chart, hour 41, Control Expected", "Control Expected", {**t, "band": ["High"], "hour": [41]}),
        Check(P5, "High control chart, hour 41, Control High 99", "Control High 99", {**t, "band": ["High"], "hour": [41]}),
        Check(P5, "Medium control chart, hour 43, Control Rows in Band", "Control Rows in Band",
              {**t, "band": ["Medium"], "hour": [43]}, note="below its lower limit"),
        Check(P5, "Medium control chart, hour 43, Control Low 99", "Control Low 99", {**t, "band": ["Medium"], "hour": [43]}),
        *[Check(P5, f"Queue chart, 15 reviews per hour, line '{policies[p]}'", "Queue Frauds Reviewed in 30 min", t,
                {(rq, "capacity_per_hour"): [15], (rq, "policy"): [policies[p]]}) for p in ("fifo", "score_first", "amount_first")],
        Check(P5, "Queue chart subtitle (text)", "Queue Denominator Text", t),
        Check(PC, "Checks page (no filters): card Fraud Bursts", "Fraud Bursts", {}, note="whole file"),
        Check(PC, "Checks page (no filters): card with visual filter copy_status = Original record", "Actual Fraud Transactions",
              {"dup": [0]}),
        Check(PC, "Checks page (no filters): card Labelled Frauds Not Alerted (FN) - TRAP", "Labelled Frauds Not Alerted (FN)", {},
              note="validation + test misses only; a larger number means 'Not scored' rows leaked in"),
        Check(PC, "Checks page - validation (page filter part = validation): card Alerts (High Band)", "Alerts (High Band)",
              {"part": ["validation"]}),
        Check(PC, "Checks page - validation: card Alerted Labelled Frauds (TP)", "Alerted Labelled Frauds (TP)",
              {"part": ["validation"]}),
        Check(PC, "Checks page - test (page filter part = test): card Hold Share (A)", "Hold Share (A)", t,
              note="same value as the A line on page 3"),
    ]
    return out


def evaluate_checks(tables: dict[str, pd.DataFrame], measures: list[Measure]) -> pd.DataFrame:
    """Expected value of every CHECK row, from the oracles."""
    prepared = prepare(tables)
    by_name = {m.name: m for m in measures}
    rows = []
    for ch in checks(tables):
        m = by_name[ch.measure]
        value = m.oracle(Ctx(prepared, ch.cols, **ch.filters))
        rows.append({"page": ch.page, "where": ch.where, "measure": ch.measure, "expected": value,
                     "expected_display": format_value(value, m.fmt), "format": m.fmt, "is_text": m.text, "note": ch.note})
    return pd.DataFrame(rows)
