"""Score transactions: upload a CSV and the saved model scores every row; the Phase 6 risk bands are added."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from src import predict  # noqa: E402
from src import web_data as wd  # noqa: E402

ui.require_outputs()
ui.require_scoring_files()

st.title("Score transactions")
st.markdown("Upload a CSV with the columns `V1`-`V28` and `Amount` (`transaction_id` and `Time` are optional). The "
            "saved model gives every row a risk score, the alert decision at the saved threshold, and the risk band "
            "chosen on validation. The file is only read in memory; nothing is saved.")
ui.words_box()

bundle = ui.model()
left, right = st.columns(2)
with left:
    uploaded = st.file_uploader("Your CSV file", type="csv")
with right:
    st.markdown("**No file at hand?** Try 8 test-window rows. Half of them are labelled frauds, so this is an "
                "illustration, not a performance figure.")
    sample = wd.sample_input(ui.processed())
    st.download_button("Download the sample as CSV (label removed)", sample.to_csv(index=False),
                       file_name="sample_transactions.csv", mime="text/csv", on_click="ignore")
    clicked = st.button("Score the sample here", type="primary")

# whichever the user chose last wins: a newly uploaded file, or a click on the sample button
if uploaded is not None and st.session_state.get("upload_id") != uploaded.file_id:
    st.session_state["upload_id"], st.session_state["choice"] = uploaded.file_id, "upload"
if clicked:
    st.session_state["choice"] = "sample"
if uploaded is None and st.session_state.get("choice") == "upload":
    st.session_state["choice"], st.session_state["upload_id"] = None, None

if st.session_state.get("choice") == "upload":
    try:
        transactions = pd.read_csv(uploaded)
    except (ValueError, OSError) as e:                   # empty file, bad encoding, malformed CSV
        st.error(f"Could not read this file as CSV: {e}")
        st.stop()
    source = f"`{uploaded.name}`"
elif st.session_state.get("choice") == "sample":
    transactions = predict.demo_rows(ui.processed())     # with Class: shown separately, never used for scoring
    source = "the sample (8 test-window rows)"
else:
    st.stop()

try:
    scored, notes = wd.score_upload(transactions, bundle)
except (KeyError, ValueError, TypeError, OSError) as e:
    st.error(f"Could not score {source}: {e}")
    st.stop()

st.subheader(f"Result for {source}")
bands = scored["risk_band"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows scored", ui.num(len(scored)), border=True)
c2.metric("Alerts (sent to review)", ui.num(int(scored["predicted_fraud"].sum())), border=True)
c3.metric("High / Medium band", f"{int(bands.get('High', 0))} / {int(bands.get('Medium', 0))}", border=True)
c4.metric("Low band", ui.num(int(bands.get("Low", 0))), border=True, help="Not alerted - which is not the same as safe.")
for note in notes:
    st.warning(note)
if source.startswith("the sample"):
    whole = predict.whole_test_window_note(bundle["model_name"])
    if whole:
        st.info(whole)
st.dataframe(scored, hide_index=True, column_config={
    "risk_score": st.column_config.NumberColumn(format="%.6f"),
    "decision_threshold": st.column_config.NumberColumn(format="%.6f")})
st.download_button("Download the scored rows as CSV", scored.to_csv(index=False), file_name="scored_transactions.csv",
                   mime="text/csv", on_click="ignore")
st.caption("An alert is a prediction for manual review, not confirmed fraud. The risk score ranks transactions; it is "
           "not a probability.")
