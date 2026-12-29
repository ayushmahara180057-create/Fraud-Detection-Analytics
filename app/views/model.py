"""Model performance: test results (scored once), why accuracy misleads, the alert-budget explorer on VALIDATION rows,
and how the model was chosen."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from src import web_data as wd  # noqa: E402

ui.require_outputs()
mr = ui.model_results()
d = wd.deployed_model(mr)
test = mr["time_split"]["test"]

st.title("Model performance")
st.markdown(f"Chosen model: **{d['family']}** (`{d['candidate']}`, saved as `{d['model_name']}`). Alert rule: "
            f"{d['threshold_rule']}.")

test_tab, budget_tab, choice_tab = st.tabs(["Test results", "Alert budget explorer (validation)",
                                            "How the model was chosen"])

with test_tab:
    st.dataframe(wd.test_metrics_table(mr, ui.table("model_metrics")), hide_index=True)
    st.caption(f"Chronological test window, scored once. 95% intervals resample whole attack bursts; with only "
               f"{test['scope']['bursts']} bursts they are approximate and probably too narrow. PR-AUC of a useless "
               f"model = the fraud rate ({test['ranking']['pr_auc_baseline']:.4f}).")
    st.subheader("Why accuracy misleads")
    baselines = wd.baseline_table(mr)
    st.dataframe(baselines, hide_index=True)
    st.caption(f"Same test rows. Never alerting is {baselines.loc[0, 'Accuracy']} 'accurate' - almost the same as the "
               f"model's {baselines.loc[2, 'Accuracy']} - yet it catches no fraud. The amount rule needs far more "
               "alerts and catches fewer frauds.")
    ui.figure("05_confusion_matrix_test.png", "Test window at 2 alerts per 1,000: actual label vs alert.")

with budget_tab:
    st.markdown("A review team can only handle so many alerts. Pick a **review budget** to see what it would mean. "
                "Everything here is computed on the **validation** rows - the rows the threshold was chosen on. "
                "The test window is not used, because choosing anything on it would leak information.")
    budget = st.slider("Alerts per 1,000 transactions (review budget)", min_value=0.5, max_value=20.0, value=2.0,
                       step=0.5)
    r = wd.budget_explorer(ui.fact(), budget)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alerts", ui.num(r["alerts"]), border=True, help=f"{r['alerts_per_1000']:.2f} per 1,000 validation rows")
    c2.metric("Labelled frauds alerted", f"{r['caught']} of {r['frauds']}", border=True,
              help=f"Recall {ui.pct(r['recall'])}")
    c3.metric("Genuine payments alerted", ui.num(r["genuine_alerted"]), border=True,
              help=f"Precision {ui.pct(r['precision'])}")
    c4.metric("Score threshold", f"{r['threshold']:.4f}", border=True,
              help="The score that fills the budget on validation (a ranking cut-off, not a probability).")
    if abs(budget - 2.0) < 1e-9:
        st.success("2 per 1,000 is the budget the project uses: it was fixed before any result as an assumption "
                   "about review capacity, and the threshold above is the saved model's threshold.")
    else:
        st.caption("More alerts catch more fraud, but a growing share of them are genuine payments - each one a "
                   "customer whose payment is checked.")
    ui.figure("05_threshold_tradeoff_validation.png", "Recall and precision against the review budget (validation).")

with choice_tab:
    st.markdown(
        "- **Rules fixed before any result:** fitted parameters from training rows; model and threshold from "
        "validation rows; test scored once. A simpler model family wins if it is shown to be at most 0.05 PR-AUC "
        "behind the best.\n"
        "- **Candidates:** Logistic Regression (class weights or SMOTE), Random Forest, XGBoost (with and without "
        "class weighting), Isolation Forest (unsupervised); yardsticks: always-legitimate, V14 alone, an amount rule.\n"
        "- **Main estimate = chronological split** (train on the past, judge on what came later). The random split is "
        "only an optimistic upper bound.")
    st.dataframe(wd.validation_comparison(ui.table("model_comparison_validation")), hide_index=True)
    ui.figure("05_model_comparison_validation.png", "Validation PR-AUC by candidate, with burst intervals.")
