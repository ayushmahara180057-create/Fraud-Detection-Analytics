"""About & limits: what the data cannot show, and where everything comes from."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402

ui.require_outputs()
scope = ui.model_results()["time_split"]["test"]["scope"]

st.title("About & limits")

st.subheader("Where the numbers come from")
st.markdown(
    "This app only **reads** what the project's pipeline saved: the 16 dashboard tables in `dashboard/exports/`, the "
    "results in `reports/*.json` and `reports/figures/`, and the saved model with its risk cut-offs. It does not "
    "train, choose or change anything, so it shows the same numbers as the reports and the Power BI dashboard.\n\n"
    "To rebuild everything from the dataset, run from the project folder:")
st.code("python -m src.data_cleaning\npython -m src.eda\npython -m src.database all\npython -m src.fraud_detection\n"
        "python -m src.risk_analysis\npython -m src.database all\npython -m src.dashboard_export", language="bash")

st.subheader("What the data cannot show")
st.markdown(
    "- **No customer, card, merchant or location identifiers** - no customer behaviour or geography, and attacks "
    "are approximated as bursts of frauds at most 10 minutes apart.\n"
    f"- **Two days, no dates** - the hour of day is an assumed clock; the chronological test window is "
    f"{scope['last_hour'] - scope['first_hour']:.1f} hours (elapsed hours {scope['first_hour']:.1f}-"
    f"{scope['last_hour']:.1f}) with {scope['night_rows']} rows in the assumed night.\n"
    f"- **A small test** - {scope['frauds']} labelled frauds in {scope['bursts']} bursts give wide intervals that are "
    "still approximate and probably too narrow.\n"
    "- **Anonymised features** - V1-V28 have no business meaning; the publisher's PCA was fitted on all rows.\n"
    "- **Scores are rankings, not probabilities** - no calibration step was done.\n"
    "- **Fraud values are gross labelled amounts** in an unstated currency - no 'money saved' can be claimed.\n"
    "- **2013 data from one European source** - results may not transfer to today's payments.")

st.subheader("More")
st.markdown(
    "- Reports: `reports/model_performance.md`, `reports/risk_analysis.md`, `reports/business_insights.md`, "
    "`reports/testing_report.md`.\n"
    "- The main dashboard: `dashboard/fraud_dashboard.pbip` in Power BI Desktop.\n"
    "- Dataset: Kaggle *Credit Card Fraud Detection* (Machine Learning Group, ULB, with Worldline). Citation: Dal "
    "Pozzolo, Caelen, Johnson and Bontempi, *Calibrating Probability with Undersampling for Unbalanced "
    "Classification*, IEEE CIDM 2015.")
