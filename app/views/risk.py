"""Risk & operations: risk bands, what each action can reach, the review-queue policy and the alert list."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from src import web_data as wd  # noqa: E402

ui.require_outputs()
rr = ui.risk_results()

st.title("Risk & operations")
st.caption("Every cut-off and choice was made on validation rows; this page reports the test window afterwards. "
           "Fraud values are labelled, gross amounts: recoveries are unknown and the currency is not stated. The risk "
           "score is only used for its order - never multiplied by an amount or added up.")

st.subheader("Risk bands (test window)")
st.dataframe(wd.band_table(rr, ui.table("dim_risk_band")), hide_index=True, column_config={
    "Transactions": st.column_config.NumberColumn(format="localized"),
    "Genuine payments": st.column_config.NumberColumn(format="localized"),
    "Labelled fraud value": st.column_config.NumberColumn(format="localized")})
st.caption("Low means 'not alerted', not 'safe'.")
ui.figure("06_risk_bands_test.png", "Share of transactions, labelled frauds and labelled fraud value in each band.")

st.subheader("What each action can reach (test window, 2 alerts per 1,000)")
st.dataframe(wd.exposure_table(rr), hide_index=True)
st.caption("A and B overlap - never add them. B assumes later attempts can be linked to the same attacker. A burst ends "
           "at the first gap over 10 minutes, so a review that ends after the attack is over can stop nothing.")

st.subheader("Review queue at 15 reviews per hour")
st.dataframe(wd.queue_table(ui.table("risk_queue_replay")), hide_index=True)
st.caption("The policy was chosen on validation by a rule fixed in advance. The test window was replayed straight "
           "after validation, so alerts still waiting at the end of validation carried over into it.")
ui.figure("06_queue_replay.png", "Fraud reviews finished within 30 minutes, by policy and review capacity.")

st.subheader("Test-window alert list")
queue = ui.alert_queue()
c1, c2 = st.columns([1, 2])
min_amount = c1.number_input("Show alerts with an amount of at least", min_value=0.0, value=0.0, step=50.0)
show_label = c2.toggle("Show the historical label (for evaluation only - an analyst would not have it)", value=False)
cols = {"arrival_order": "Arrival order", "transaction_id": "Transaction", "elapsed_hour": "Elapsed hour",
        "amount": "Amount", "risk_score": "Risk score", "minutes_to_review_end_score_first_15_per_hour":
        "Minutes to review end (chosen policy)", "top_reasons": "Strongest components (explanation)"}
if show_label:
    cols["actual_fraud_label_historical"] = "Historical label"
view = queue[queue["amount"] >= min_amount]
st.dataframe(view[list(cols)].rename(columns=cols), hide_index=True, column_config={
    "Risk score": st.column_config.NumberColumn(format="%.6f")})
st.caption(f"{len(view)} of {len(queue)} alerts. Explanations name anonymised components (V1-V28), not business "
           "reasons.")
