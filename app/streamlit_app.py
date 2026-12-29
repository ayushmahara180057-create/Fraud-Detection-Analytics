"""
Web app for the Fraud Detection & Financial Risk Analytics project (Streamlit). Power BI stays the main dashboard;
this app is a supplementary, interactive view that also scores new transactions with the saved model.

    streamlit run app/streamlit_app.py        # from the project folder, with the project's environment active

It only READS what the pipeline already saved (dashboard/exports/, reports/, the saved model and risk cut-offs - see
src/web_data.py), so it shows the same numbers as the reports and the Power BI dashboard.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Fraud Detection & Financial Risk Analytics", page_icon="🛡️", layout="wide")

VIEWS = Path(__file__).parent / "views"
PAGES = [
    st.Page(VIEWS / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(VIEWS / "fraud_patterns.py", title="Where fraud happens", icon=":material/query_stats:"),
    st.Page(VIEWS / "model.py", title="Model performance", icon=":material/model_training:"),
    st.Page(VIEWS / "risk.py", title="Risk & operations", icon=":material/shield:"),
    st.Page(VIEWS / "score.py", title="Score transactions", icon=":material/upload_file:"),
    st.Page(VIEWS / "about.py", title="About & limits", icon=":material/info:"),
]
page = st.navigation(PAGES)
st.sidebar.caption("Data: Kaggle Credit Card Fraud Detection (ULB, September 2013). Every number comes from the "
                   "project's saved results, or is computed from them and the saved model (the budget explorer on "
                   "validation rows, the Score page on your own file). Nothing is trained or chosen here. The main "
                   "dashboard is in Power BI.")
page.run()
