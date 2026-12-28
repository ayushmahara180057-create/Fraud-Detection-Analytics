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
| 6 | Financial risk analysis | ⬜ |
| 7 | Power BI dashboard | ⬜ |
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

### SQL layer

| File | Contents |
|---|---|
| `sql/schema.sql` | Star schema: `transactions` fact (actual label + quality flags + both splits), `transaction_features` (V1–V28, 1:1), `dim_hour`, `dim_amount_band`, `model_predictions` (filled in Phase 5–6), views `v_transactions` and `v_modelling_sample` |
| `sql/fraud_analysis.sql` | 16 analysis queries: overview, class balance, bands, hourly profile (LEFT JOIN), window functions, medians, duplicates, split balance, fraud bursts |
| `sql/business_queries.sql` | 8 business queries: dashboard KPIs, exposure deciles (NTILE), monitoring segments (all rows vs training rows), count-vs-money ranking, holdout coverage |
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

Findings and decisions so far: [reports/data_quality_report.md](reports/data_quality_report.md) (Phase 2),
[reports/eda_findings.md](reports/eda_findings.md) (Phase 3),
[reports/sql_results.md](reports/sql_results.md) (Phase 4) and
[reports/model_performance.md](reports/model_performance.md) (Phase 5).

## Dataset

Kaggle **Credit Card Fraud Detection** (mlg-ulb): 284,807 card transactions from two days in
September 2013, 492 labelled as fraud. See [dataset/README.md](dataset/README.md) for source,
licence, citation and limitations.
