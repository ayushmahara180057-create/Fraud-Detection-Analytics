"""Where fraud happens: amounts, time and segments - actual labels only, no model involved."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from src import web_data as wd  # noqa: E402

ui.require_outputs()
fact = ui.fact()
a = wd.amount_facts(fact, ui.eda_summary())

st.title("Where fraud happens")
st.caption("Actual labels only - no model is involved on this page. Count risk (how often) and money risk (how much) "
           "turn out to be different problems.")

c1, c2, c3 = st.columns(3)
c1.metric("Frauds of 1.00 or less", ui.pct(a["small_share_of_frauds"]), border=True,
          help=f"...but only {ui.pct(a['small_share_of_value'], 1)} of the labelled fraud value")
c2.metric("Fraud value in payments above 100", ui.pct(a["over_100_share_of_value"]), border=True)
c3.metric(f"Value in the largest 10% of frauds ({a['top10pct_frauds']})", ui.pct(a["top10pct_share_of_value"]),
          border=True)

st.subheader("Count risk vs money risk, by amount band (whole file)")
st.dataframe(
    wd.amount_band_table(fact, ui.table("dim_amount_band")), hide_index=True,
    column_config={
        "amount_band": "Amount band", "transactions": st.column_config.NumberColumn("Transactions", format="localized"),
        "labelled_frauds": st.column_config.NumberColumn("Labelled frauds", format="localized"),
        "fraud_rate_pct": st.column_config.NumberColumn("Fraud rate (%)", format="%.3f"),
        "labelled_fraud_value": st.column_config.NumberColumn("Labelled fraud value", format="localized"),
        "share_of_fraud_value_pct": st.column_config.NumberColumn("Share of fraud value (%)", format="%.1f"),
    })
ui.figure("03_amount_bands.png", "Fraud rate and fraud value by amount band (actual labels, whole file).")
ui.figure("03_fraud_value_concentration.png", "A few large frauds carry most of the labelled fraud value.")

st.subheader("Time")
ui.figure("03_hourly_patterns.png", "Transactions and labelled frauds per hour over the two days. The clock is "
                                    "assumed: the data only gives seconds since the first transaction.")

st.subheader("Segments worth monitoring (training rows only)")
st.dataframe(
    wd.segment_table(ui.table("eda_segments_training")), hide_index=True,
    column_config={
        "segment": "Segment", "transactions": st.column_config.NumberColumn("Transactions", format="localized"),
        "frauds": "Labelled frauds",
        "fraud_rate_pct": st.column_config.NumberColumn("Fraud rate (%)", format="%.3f"),
        "lift": st.column_config.NumberColumn("Lift", format="%.1fx"),
        "lift_robust_low": st.column_config.NumberColumn("Lift low", format="%.1fx"),
        "lift_robust_high": st.column_config.NumberColumn("Lift high", format="%.1fx"),
        "verdict": "Verdict", "share_of_fraud_value_pct": st.column_config.NumberColumn("Share of fraud value (%)", format="%.1f"),
    })
st.caption("Measured on training rows only, so no validation or test label could influence the model design. Frauds "
           "come in bursts, so the lift intervals are robust (an hour-level bootstrap combined with the Wilson interval).")
ui.figure("03_feature_separation.png", "Which anonymised features separate fraud best (training rows).")
