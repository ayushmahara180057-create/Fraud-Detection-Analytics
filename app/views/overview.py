"""Overview: actual labels for the whole file next to the model's alerts in the test window - never mixed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from src import web_data as wd  # noqa: E402

ui.require_outputs()
k = wd.whole_file_kpis(ui.fact())
t = wd.test_window_kpis(ui.model_results(), ui.table("model_metrics"))

st.title("Fraud Detection & Financial Risk Analytics")
st.markdown(f"An end-to-end analysis of **{ui.num(k['transactions'])} real card transactions**: data quality, "
            "where fraud happens, a SQL database, a fraud model chosen by rules fixed in advance, and a risk layer "
            "that turns its scores into review decisions.")
ui.words_box()

st.subheader("Actual labels - the whole file (historical)")
c1, c2, c3 = st.columns(3)
c1.metric("Transactions", ui.num(k["transactions"]), border=True)
c2.metric("Labelled frauds", ui.num(k["frauds"]), border=True,
          help=f"{ui.pct(k['fraud_rate'], 2)} of all transactions")
c3.metric("Labelled fraud value", ui.num(k["fraud_value"], 2), border=True,
          help=f"{ui.pct(k['fraud_value_share'], 2)} of all transaction value; gross, currency not stated")
st.caption(f"{ui.pct(k['fraud_rate'], 2)} of transactions are labelled fraud. Two days of European card payments in "
           "September 2013; the currency is not stated and recoveries are unknown.")

st.subheader("Model alerts - the test window (scored once)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Alerts sent to review", ui.num(t["alerts"]), border=True,
          help=f"{t['alerts_per_1000']:.1f} per 1,000 transactions (budget: 2 per 1,000)")
c2.metric("Labelled frauds alerted", f"{t['caught']} of {t['frauds']}", border=True,
          help=f"Recall {ui.pct(t['recall'])} (95% interval {ui.pct(t['recall_ci'][0])}-{ui.pct(t['recall_ci'][1])})")
c3.metric("Genuine payments alerted", ui.num(t["genuine_alerted"]), border=True,
          help=f"Precision {ui.pct(t['precision'])}: share of alerts that were labelled fraud")
c4.metric("Labelled frauds not alerted", ui.num(t["missed"]), border=True)
st.caption(f"Test window: elapsed hours {t['first_hour']:.1f}-{t['last_hour']:.1f} ({t['window_hours']:.1f} hours) with "
           f"{t['frauds']} labelled frauds in {t['bursts']} attack bursts. The alert threshold "
           f"({t['threshold']:.4f}) was chosen on validation rows for a review budget of 2 alerts per 1,000; the test "
           "rows were scored once. Intervals resample whole bursts and are approximate.")

ui.screenshot("p1_executive_overview.png", "The Executive overview page of the Power BI dashboard (the main dashboard).")

st.subheader("How the system works")
st.markdown(
    "1. **Clean** - quality checks; duplicates and outliers are flagged, never deleted; chronological "
    "train / validation / test parts.\n"
    "2. **Explore** - where fraud happens by amount and time, using actual labels only.\n"
    "3. **SQL** - a star schema and 29 business queries, each checked against an independent pandas result.\n"
    "4. **Model** - candidates trained on training rows, the model and threshold chosen on validation, test scored "
    "once.\n"
    "5. **Risk** - Low / Medium / High bands, the fraud value each action can reach, a review-queue policy, "
    "monitoring without labels.\n"
    "6. **Dashboard** - a five-page Power BI report; this web app is a supplementary view.")
