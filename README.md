# Fraud Detection & Financial Risk Analytics System

> 🚧 **Work in progress.** This README will be completed in Phase 9 with results, screenshots and
> findings. Everything currently listed here has been set up and tested, except the PostgreSQL run of the
> SQL layer: that code is written and tested on SQLite, and its PostgreSQL run is pending (see Phase 4).

## Project status

| Phase | Description | Status |
|---|---|---|
| 1 | Environment setup & dataset collection | ✅ Done |
| 2 | Data understanding & cleaning | ✅ Done |
| 3 | Exploratory data analysis | ✅ Done |
| 4 | SQL database & business queries | 🟡 Verified on SQLite; PostgreSQL run pending |
| 5 | Machine-learning fraud detection | ✅ Done |
| 6 | Financial risk analysis | ✅ Done |
| 7 | Power BI dashboard | ✅ Built in Power BI Desktop (Power BI project `dashboard/fraud_dashboard.pbip`): 16 typed tables, 12 relationships, 80 measures, theme, 5 pages + 3 hidden check pages; CHECK table 76/76 observed in the built report (`dashboard/check_observed.csv`); page images exported from Power BI (`dashboard/screenshots/`) |
| 8 | Testing & debugging | ⬜ |
| 9 | GitHub documentation | ⬜ |
| 10 | Interview preparation | ⬜ |

## Setup (Windows, PowerShell)

Tested with Python 3.14 on Windows 11. Python 3.11 or newer is required.

```powershell
# 1. Create and activate a virtual environment (an isolated set of packages for this project)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
#    requirements.txt      = minimum versions
#    requirements-lock.txt = the exact versions this project was tested with
python -m pip install -r requirements-lock.txt

# 3. Get and verify the dataset (see dataset/README.md for the manual Kaggle option)
python scripts/download_dataset.py --download

# 4. Make the environment available to Jupyter / VS Code notebooks
python -m ipykernel install --user --name fraud-analytics --display-name "Python - fraud-analytics"

# 5. Confirm everything is ready
python scripts/check_environment.py
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**Windows notes**

- **Path length:** keep the project in a reasonably short folder. Windows limits file paths to
  260 characters unless long-path support is enabled, and pip / JupyterLab install files with deep
  paths. In a very long folder, `python -m venv` fails with "No such file or directory".
- **OneDrive / Dropbox folders:** if the project lives in a synced folder, create the virtual
  environment *outside* it so thousands of package files are not uploaded and locked during installs:
  `python -m venv $env:USERPROFILE\.venvs\fraud-analytics`, then activate it with
  `& "$env:USERPROFILE\.venvs\fraud-analytics\Scripts\Activate.ps1"`.
- **Spaces or `&` in the folder name:** always wrap the path in quotes in PowerShell.

## Run the analysis so far

```powershell
# Phase 2: quality checks, duplicate/outlier flags, train/validation/test splits
python -m src.data_cleaning      # writes data/processed/transactions_clean.csv and reports/data_quality_report.md

# Phase 3: exploratory analysis (9 charts, summary JSON, generated findings report)
python -m src.eda                # writes reports/figures/03_*.png and reports/eda_findings.md

# Phase 4: SQL database (SQLite by default; PostgreSQL after running scripts/setup_database.py once)
python -m src.database all       # create schema, load + reconcile data, run 24 queries -> reports/sql_results.md

# Phase 5: train, compare and choose fraud models (about 15-20 minutes on a laptop)
python -m src.fraud_detection    # writes models/fraud_model.pkl, reports/model_performance.md, data/processed/model_predictions.csv
python -m src.model_report       # optional: rebuild the Phase 5 report and charts from saved scores in seconds

# Phase 6: financial risk analysis on the saved model (about 30 seconds), then load predictions into the database
python -m src.risk_analysis      # writes reports/risk_analysis.md, reports/business_insights.md, data/processed/risk_thresholds.csv
python -m src.database all       # reloads everything incl. predictions + risk cut-offs and runs the 5 risk queries too

# Phase 7: Power BI build kit (about 30 seconds)
python -m src.dashboard_export   # writes dashboard/exports/*.csv, the build guide, DAX, Power Query code, theme and mock-ups

# Run all unit tests
python -m pytest -q
```

Notebooks (open in VS Code or JupyterLab and pick the "Python - fraud-analytics" kernel):

| Notebook | What it covers |
|---|---|
| `notebooks/01_data_exploration.ipynb` | Structure, data types, Time / Amount / V-feature behaviour, class balance, limitations |
| `notebooks/02_data_cleaning.ipynb` | Missing values, consistency rules, duplicates, outliers, imbalance, random vs chronological splits, leakage-safe scaling |
| `notebooks/03_exploratory_analysis.ipynb` | Business questions: fraud size and exposure, amounts, loss concentration, time patterns, monitoring segments (robust intervals), feature signal and correlations (training rows only) |
| `notebooks/04_fraud_detection.ipynb` | Why accuracy misleads, one model step by step, SMOTE on training rows only, the alert-budget threshold, how the model family was chosen, the saved model and prediction function |
| `notebooks/05_model_evaluation.ipynb` | Test results (scored once) with burst intervals, confusion matrix, bursts and largest frauds, baselines, random vs chronological split, is the score a probability, feature reliance, Phase 6 hand-off |
| `notebooks/06_risk_analysis.ipynb` | Risk bands and their cut-offs, labelled fraud value per band, holding vs reviewing a payment, the alert-queue replay, alert explanations, label-free monitoring, business insights |

### SQL layer

| File | Contents |
|---|---|
| `sql/schema.sql` | Star schema: `transactions` fact (actual label + quality flags + both splits), `transaction_features` (V1–V28, 1:1), `dim_hour`, `dim_amount_band`, `model_predictions` (out-of-sample model scores), `risk_thresholds` (band and scenario cut-offs chosen on validation), views `v_transactions`, `v_modelling_sample` and `v_risk_scored` (each prediction with its part and risk band) |
| `sql/fraud_analysis.sql` | 16 analysis queries: overview, class balance, bands, hourly profile (LEFT JOIN), window functions, medians, duplicates, split balance, fraud bursts |
| `sql/business_queries.sql` | 8 business queries: dashboard KPIs, exposure deciles (NTILE), monitoring segments (all rows vs training rows), count-vs-money ranking, holdout coverage |
| `sql/risk_queries.sql` | 5 risk queries on the stored model scores (test window only): band summary, alert queue (ROW_NUMBER), bands by amount band, alerts per hour vs budget, scenario budgets (non-equi join) |
| `reports/sql_results.md` | Generated: every query with its question, SQL concepts, SQL and actual result |

How the SQL layer is verified:

- **Every query, every column:** `tests/test_database.py` compares the *complete* result of all 24 queries with an
  independent pandas calculation, which derives hours, days and amount bands itself rather than reusing the loader's
  mapping. Each rounded column may differ only by half of its rounding unit. During development, deliberately broken
  versions of the SQL and the loader (mutation testing) were used to check that these tests really fail.
- **Load safety:** loading is one atomic transaction, so a failed load leaves the previous data intact. Afterwards the
  database is reconciled against the processed CSV:
  - every column gets a checksum weighted by `transaction_id`, so a value moved to another row is noticed;
  - whole-number checks, including amounts in cents, must match exactly;
  - consistency rules between columns must find no violations.

  A reload refuses to delete stored model predictions unless `--force` is given.
- **Databases:** the SQL is written in the subset shared by PostgreSQL and SQLite, and it has been **verified on
  SQLite**. The same tests, including the load-safety tests, run automatically on PostgreSQL once
  `scripts/setup_database.py` has configured it (pending).

There is **no customer-level analysis**: the dataset has no customer, card or merchant identifiers, and inventing them
would fabricate insights.

### Power BI dashboard (Phase 7)

**Status:** built in Power BI Desktop by following the guide, saved as a Power BI project (`dashboard/fraud_dashboard.pbip` with `fraud_dashboard.Report/` and `fraud_dashboard.SemanticModel/`, text files git can diff). The model cache and the older `.pbix` stay local (git-ignored: they embed the full dataset, which this repository never stores). Done and checked:

- Guide steps 1-9: the 16 typed tables (every cell compared with the CSVs from inside Power BI), the 12 relationships, the column settings, the 80 measures, the theme, and the five pages plus three hidden check pages. The pages were written as Power BI project (PBIR) files, checked against Microsoft's published schemas, reviewed against the guide, and opened in Power BI Desktop; a save from Power BI kept every setting.
- Guide step 10: all 76 CHECK rows were observed in the built report and match (`dashboard/check_observed.csv`). Each value comes from the query its visual sends, built from that visual's saved fields, visual filters, page filters and data point; 41 of them were also read on screen.
- Guide step 11: the five pages exported from Power BI Desktop to PDF (`dashboard/screenshots/fraud_dashboard.pdf`) and rendered to PNG; hidden check pages are not exported.

**The pages (exported from Power BI Desktop, not mock-ups):**

| | |
|---|---|
| ![Executive overview](dashboard/screenshots/p1_executive_overview.png) | ![Transaction analysis](dashboard/screenshots/p2_transaction_analysis.png) |
| 1 Executive overview - actual labels for the whole file vs the model's alerts in the test window | 2 Transaction analysis - where the frauds are vs where the money is |
| ![Financial risk](dashboard/screenshots/p3_financial_risk_test_window.png) | ![Model performance](dashboard/screenshots/p4_model_performance.png) |
| 3 Financial risk (test window) - risk bands, exposure by action | 4 Model performance - test metrics with intervals, validation choice |
| ![Alert operations](dashboard/screenshots/p5_alert_operations_test_window.png) | |
| 5 Alert operations (test window) - alert list, alert-rate control, review queue | |

The build kit, generated by `python -m src.dashboard_export` and tested:

| File | Contents |
|---|---|
| `dashboard/exports/*.csv` | 16 tables for import (git-ignored, re-created by the command): a 284,807-row fact table with the ACTUAL label and, for validation/test rows, the model's risk band (a PREDICTION); dimensions for hour, amount band, risk band, data part and operating point; summary tables copied from Phases 3, 5 and 6 (metrics with intervals, confusion matrices, PR/ROC points, exposure, queue replay, control limits, alert list) |
| `dashboard/powerbi_dashboard_guide.md` | Step-by-step build guide: settings, typed import, relationships, column settings, measures, theme, five pages visual by visual, a CHECK table, interview notes, limits |
| `dashboard/dax_measures.md` | Every DAX measure with format, display folder and meaning |
| `dashboard/power_query_m.md` | One typed Power Query (M) query per CSV (no type guessing, en-US culture) |
| `dashboard/check_values.csv` | What each visual must show and exactly where to read it (generated) |
| `dashboard/check_observed.csv` | Guide step 10: every CHECK row observed in the built report, how it was observed, and the date |
| `dashboard/fraud_dark_navy_theme.json` | Dark navy report theme; series colours checked for colour-blind separation, text contrast recomputed by the tests |
| `dashboard/fraud_dashboard.pbip` + `.Report/` + `.SemanticModel/` | The dashboard itself as a Power BI project: report pages and visuals (PBIR) and the model with its 80 measures (TMDL), as text files; the model cache with the data is git-ignored |
| `dashboard/screenshots/` | The five report pages exported from Power BI Desktop (PDF + PNG) |
| `dashboard/mockups/mockup_p*.png` | **Python mock-ups of the planned pages - not Power BI screenshots** (the notice is inside each image) |

How it is checked:

- **Test suite, no Power BI needed** (`src/dashboard_spec.py`, `tests/test_dashboard.py`):
  - Every DAX measure has a pandas twin (an "oracle") written to apply the same filters and to return BLANK (None) where
    DAX does. The twin keeps one filter per dimension, so it models `REMOVEFILTERS` on a whole dimension; it cannot
    represent a label filter whose sort column survives a `CALCULATE` - the lint rules cover that case.
  - The CHECK table gives each visual's expected value in that visual's exact filter state; the tests compare the number
    rows with values computed independently in Phases 3-6 and by the SQL queries.
  - Lint rules read the DAX text: references exist, measures are in a valid paste order, nothing sums the risk score,
    every look-up's filters equal its twin's, every fixed scope removes its whole dimension, the test-window measures
    ignore part and band, and no number is printed or divided while it can be BLANK. Keys, sort orders, the Power Query
    types and the theme are tested too. Deliberately broken versions (mutation testing) were used to check that the
    tests fail.
- **Run in Power BI's engine.** With the model open in Power BI Desktop, the measures were run as DAX queries (through
  the ADOMD client that ships with Power BI) and compared with their twins: every CHECK row, and every measure under a
  grid of filter states - once the way a slicer filters and once the way a chart row filters (the label plus its sort
  column). This found three defect classes that the tests and an earlier review had missed: clicking a band row turned
  *Alerts per 1000 Scored* into 1000.00 (the label's sort column kept its filter), empty counts printed gaps in sentences,
  and ratios showed BLANK instead of 0. A second independent review of the fix confirmed 20 more findings (cross-filter
  interactions on pages 1 and 5, hours without fraud missing from line charts, blind spots in the new tests, stale
  documentation). All were fixed, and each bug class now has a lint rule.
- **Independent review before the build** (Power BI mechanics, analytics integrity, a first-time user following the
  guide): found a measure that would have shown BLANK in Power BI while its twin passed; it and the other confirmed
  findings were fixed.

The CHECK table read from the built report is the acceptance test: 76 of 76 rows matched on 2026-12-29 (`dashboard/check_observed.csv`).

### Machine-learning layer (Phase 5)

| File | Contents |
|---|---|
| `src/feature_engineering.py` | Model inputs (V1–V28 + Amount; raw `Time` excluded) and the scaling recipe, fitted inside each model pipeline |
| `src/fraud_detection.py` | Candidate models, training, the pre-registered selection rule, alert thresholds, test-once evaluation, saving, and the reusable `predict_transactions` function |
| `src/model_evaluation.py` | Precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, money-based measures, threshold rules, and the burst bootstrap |
| `src/model_report.py` | Generates `reports/model_performance.md` and `reports/figures/05_*.png` from the results |

How the models were built and judged:

- **Candidates:** Logistic Regression (class weights or SMOTE), Random Forest (class weights), XGBoost (with and
  without `scale_pos_weight`), and Isolation Forest (unsupervised, never sees a label). Yardsticks: "always legitimate"
  (shows why accuracy misleads), V14 alone, and a simple amount rule. Unweighted controls test whether weighting or
  SMOTE actually helps.
- **No leakage:** scaling, SMOTE and the model are one pipeline fitted on TRAIN rows only; the model and the alert
  threshold are chosen on VALIDATION rows; TEST rows are scored once. Tests change the test rows (labels, number of
  frauds, feature values) and check that nothing chosen changes, and check which rows every model was fitted on.
  Deliberately broken versions of the code (mutation testing) were used to confirm these tests really fail.
- **Main estimate = chronological split** (trained on the past, judged on what came later). The random split is
  reported only as an optimistic upper bound, because most of its test frauds belong to attacks also seen in training.
- **Business framing:** an alert means "send to manual review". The main operating point is a review budget of
  2 alerts per 1,000 transactions; 5 and 10 per 1,000 and the best-F1 point are reported too. A simpler model family is
  preferred only if the data shows it is at most 0.05 PR-AUC worse than the best (rules fixed before any result).
- **Honest uncertainty:** frauds come in bursts (attempts minutes apart), so confidence intervals resample whole bursts
  and every interval says how many bursts it rests on.
- **Outputs:** `models/fraud_model.pkl` (git-ignored; the exact tested model, not refit),
  `models/fraud_model_metadata.json`, and `data/processed/model_predictions.csv` (validation and test rows only,
  with a `part` column so Phase 6 sets bands on validation and reports on test).

```python
from src.fraud_detection import load_model, predict_transactions
bundle = load_model()                              # only load .pkl files you created yourself
alerts = predict_transactions(new_rows, bundle)    # risk_score, decision_threshold, predicted_fraud (= alert)
```

The risk score ranks transactions; no calibration step was done, so it is not used as a probability, and an alert is
a prediction for review, never confirmed fraud. All results, the chosen model and its limits are in the generated
[reports/model_performance.md](reports/model_performance.md).

### Risk analysis layer (Phase 6)

| File | Contents |
|---|---|
| `src/risk_analysis.py` | Risk threshold configuration, Low/Medium/High bands, exposure under two actions, alert-queue replay, explanations, monitoring; `python -m src.risk_analysis` |
| `src/risk_report.py` | Generates `reports/risk_analysis.md`, `reports/business_insights.md` and `reports/figures/06_*.png` |
| `reports/risk_alert_queue_test.csv` | The test-window alert queue with a short explanation per alert (historical label in a separate column) |

- **Bands from validation only:** High = the top 2 per 1,000 transactions (the Phase 5 alert threshold), Medium = the
  next 8 per 1,000 (a descriptive watch list), Low = the rest. Other budgets can be tried with
  `python -m src.risk_analysis --high 3 --medium 12`; such what-if runs go to `reports/custom/` and never change the
  main results or the database.
- **Exposure without inventing money:** fraud values are labelled and gross. Two actions are kept apart - holding an
  alerted payment in real time, and reviewing it afterwards (which can only stop later attempts of the same attack,
  shown for review delays of 0–60 minutes). The risk score is never multiplied by an amount or added up.
- **Suspicious transactions:** a time-ordered replay of the alert queue compares first-come-first-served,
  highest-risk-first and largest-amount-first at several analyst capacities; the policy is chosen on validation by a
  rule fixed in advance, and the test window is replayed straight after validation so a waiting backlog carries over.
- **Explanations:** XGBoost's built-in TreeSHAP contributions, measured against a typical validation transaction so they
  add up exactly to how far an alert's margin (the model's internal log-odds scale, not a probability) sits above it,
  checked against the model's own output. V1–V28 are anonymised, so they name components, not business reasons.
- **Monitoring:** alerts against the budget with 99% control limits, per hour and over the whole window (no labels
  needed), and drift checks next to references for chance and for time of day.
- **SQL:** predictions and cut-offs are loaded into `model_predictions` and `risk_thresholds` in one reconciled
  transaction, and cut-offs left over from another model run are refused (each one is re-counted on the validation
  scores); the view `v_risk_scored` adds each row's part and band. Every risk query is checked against an
  independent pandas calculation, including scores exactly on a cut-off.

Findings and decisions so far: [reports/data_quality_report.md](reports/data_quality_report.md) (Phase 2),
[reports/eda_findings.md](reports/eda_findings.md) (Phase 3),
[reports/sql_results.md](reports/sql_results.md) (Phase 4),
[reports/model_performance.md](reports/model_performance.md) (Phase 5),
[reports/risk_analysis.md](reports/risk_analysis.md) and [reports/business_insights.md](reports/business_insights.md) (Phase 6),
[dashboard/powerbi_dashboard_guide.md](dashboard/powerbi_dashboard_guide.md) (Phase 7).

## Dataset

Kaggle **Credit Card Fraud Detection** (mlg-ulb): 284,807 card transactions from two days in
September 2013, 492 labelled as fraud. See [dataset/README.md](dataset/README.md) for source,
licence, citation and limitations.
