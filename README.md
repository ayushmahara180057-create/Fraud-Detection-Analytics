# Fraud Detection & Financial Risk Analytics System

![Python](https://img.shields.io/badge/Python-3.14%20tested-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.5-337AB7)
![SQL](https://img.shields.io/badge/SQL-SQLite%20verified%20%7C%20PostgreSQL%20pending-003B57?logo=sqlite&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-5--page%20dashboard-F2C811?logo=powerbi&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-6%20notebooks-F37626?logo=jupyter&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-web%20app-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-400%20passed%20%28local%29-2E7D32)
![License](https://img.shields.io/badge/license-MIT-blue)

An end-to-end analytics project on 284,807 real card transactions. It contains:

- data-quality checks and exploratory analysis;
- a SQL database with 29 business queries;
- a fraud model chosen by rules fixed before any result was seen;
- a financial-risk layer: risk bands, money exposure, a review-queue policy and monitoring;
- a five-page Power BI dashboard;
- a Streamlit web app that shows the results and scores new transactions with the saved model.

Everything is rebuilt from one dataset file by a few commands and checked by 400 tests.

> **Headline result** (chronological test window, scored once): sending the top 2 of every 1,000 transactions to manual
> review caught **58 of 74 labelled frauds** (78%, 95% interval 69–85%). **50 genuine payments** were sent to review
> as well. An alert is a prediction for review, not confirmed fraud.

![Executive overview page of the Power BI dashboard](dashboard/screenshots/p1_executive_overview.png)

**Words used throughout:**

| Term | Meaning |
|---|---|
| Actual or labelled fraud | The historical label in the data (`Class = 1`). |
| Alert or predicted fraud | The model sent the transaction to manual review. |
| Risk score | A number from 0 to 1 that **ranks** transactions. It is not a probability. |

These three are never mixed.

## Contents

[Business problem](#business-problem) · [Objectives](#objectives) · [Technology stack](#technology-stack) ·
[Dataset](#dataset) · [System architecture](#system-architecture) · [Project structure](#project-structure) ·
[Installation](#installation) · [How to run](#how-to-run) · [SQL analysis](#sql-analysis) ·
[Machine learning methodology](#machine-learning-methodology) · [Model evaluation](#model-evaluation) ·
[Financial risk analysis](#financial-risk-analysis) · [Power BI dashboard](#power-bi-dashboard) · [Web app](#web-app) ·
[Key findings](#key-findings) · [Business recommendations](#business-recommendations) ·
[Testing and quality](#testing-and-quality) · [Limitations](#limitations) · [Future improvements](#future-improvements) ·
[Project status](#project-status) · [Author and licence](#author-and-licence)

## Business problem

A card issuer has to decide, payment by payment, which transactions its small fraud team should check.

- **Fraud is rare:** 492 of 284,807 transactions (0.17%).
- **It arrives in bursts:** attacks are attempts made minutes apart.
- **The team is small:** it can review only a limited number of alerts per hour.

Too few alerts let fraud through, and too many bury the team in genuine payments. Accuracy cannot measure this: a
system that never raises an alert is 99.87% accurate on the test window and catches no fraud at all.

The questions this project answers:

1. Where does fraud occur?
2. How well can it be ranked?
3. How many alerts should be raised?
4. In what order should they be reviewed?
5. How much fraud value can each action reach?
6. How do we know the system still works next week?

## Objectives

1. **Data:** check data quality, and describe where fraud occurs (by amount, time and feature) using actual labels only.
2. **SQL:** store the data in a relational database and answer business questions with SQL.
3. **Model:** build a model that ranks transactions by fraud risk. It must be chosen and tuned without touching the test
   data.
4. **Decisions:** turn the ranking into decisions:
   - a review budget;
   - Low, Medium and High risk bands;
   - exposure under a real-time hold versus a review after payment;
   - a queue policy for the review team;
   - monitoring that needs no labels.
5. **Dashboard:** present the results in an interactive Power BI dashboard whose numbers are checked against the Python
   results, plus a small web app for live demos and scoring.
6. **Honesty:** keep actual labels, predictions and risk scores apart, and state clearly what the data cannot show.

## Technology stack

| Area | Tools | Used for |
|---|---|---|
| Language | Python 3.14 (3.12 or newer required) | Everything below except the dashboard |
| Data | pandas, NumPy | Cleaning, features, statistics, bootstrap intervals |
| Charts | Matplotlib, Seaborn | Report figures (`reports/figures/`) |
| Database | SQL through SQLAlchemy: SQLite (verified), PostgreSQL (written for, not yet run) | Star schema, reconciled loading, 29 queries |
| Machine learning | scikit-learn, XGBoost, imbalanced-learn (SMOTE) | Candidate models, pipelines, evaluation |
| Dashboard | Power BI Desktop: Power Query (M), DAX, Power BI project format (`.pbip`) | Five report pages, 80 measures |
| Web app | Streamlit (optional extra) | Six pages: results, an alert-budget explorer, scoring an uploaded CSV |
| Notebooks | Jupyter | Six walkthrough notebooks, from first look to risk analysis |
| Quality | pytest, pytest-cov, ruff | 400 tests, 82% line coverage of `src/` and `scripts/`, lint |
| Version control | Git, GitHub | One commit per phase |

## Dataset

**Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**, published by the
Machine Learning Group of Université Libre de Bruxelles (ULB) with Worldline:

- 284,807 transactions by European cardholders over two days in September 2013, 492 of them labelled fraud;
- `Time`: seconds since the first transaction;
- `V1`–`V28`: anonymised PCA components;
- `Amount`: the payment amount (the currency is not stated);
- `Class`: the label, 1 = fraud.

The licences listed on Kaggle are the Open Database License (database) and the Database Contents License (contents).

The 151 MB file is **not stored in this repository**. To get it:

- run `python scripts/download_dataset.py --download`, which downloads a public copy and checks its MD5 checksum and
  content;
- or download it from Kaggle by hand.

[dataset/README.md](dataset/README.md) covers the source, licence, citation and what the data cannot tell us.

## System architecture

```mermaid
flowchart LR
    A[("creditcard.csv<br/>284,807 rows")] --> B["download_dataset.py<br/>verify checksum and content"]
    B --> C["data_cleaning<br/>quality checks, flags,<br/>train / validation / test"]
    C --> D[("transactions_clean.csv")]
    D --> E["eda<br/>findings and charts"]
    D --> F["database<br/>star schema + 29 SQL queries"]
    D --> G["fraud_detection<br/>candidate models, rules fixed in advance"]
    G --> H[("saved model +<br/>out-of-sample scores")]
    H --> I["risk_analysis<br/>bands, exposure, queue, monitoring"]
    I --> J[("risk cut-offs +<br/>business insights")]
    H --> F
    J --> F
    D --> K["dashboard_export<br/>16 tables"]
    H --> K
    J --> K
    K --> L["Power BI dashboard<br/>80 DAX measures, 5 pages"]
    H --> M["predict<br/>score a new CSV"]
    J --> M
    E --> I
    E --> K
    K --> N["Streamlit web app<br/>read-only views + CSV scoring"]
    H --> N
    J --> N
```

How the pieces fit:

- **One module per phase.** Each phase is one module in `src/`, run with `python -m src.<module>`. Each writes files
  that the next one reads, so every result can be traced back to the dataset.
- **Train, validation, test.**
  - Anything fitted (scaling, SMOTE, the model) learns from **training** rows only.
  - Choices (the model, the thresholds, the risk bands, the queue policy) are made on **validation** rows.
  - **Test** rows are scored once and only reported.
- **One set of numbers.** The SQL database, the reports and the dashboard all read the same saved predictions and
  cut-offs, and each is checked against the Python results.

## Project structure

```text
Fraud-Detection-Analytics/
├── dataset/              # creditcard.csv goes here (not in git); README: source, licence, limits
├── data/processed/       # cleaned data, model scores, SQLite database (generated, not in git)
├── src/                  # the Python package: one module per phase
│   ├── data_loader.py, data_cleaning.py          # load, validate, flag, split
│   ├── eda.py                                    # exploratory analysis and findings
│   ├── database.py                               # schema, reconciled loading, query runner
│   ├── feature_engineering.py, fraud_detection.py, model_evaluation.py, model_report.py
│   ├── risk_analysis.py, risk_report.py          # risk bands, exposure, queue, monitoring
│   ├── dashboard_export.py, dashboard_spec.py, dashboard_docs.py, dashboard_preview.py
│   └── predict.py                                # score a CSV from the command line
├── sql/                  # schema.sql + fraud_analysis.sql (16), business_queries.sql (8), risk_queries.sql (5)
├── notebooks/            # 01-06: walkthrough notebooks, from first look to risk analysis
├── models/               # fraud_model.pkl (not in git) + fraud_model_metadata.json
├── reports/              # generated reports (.md / .json) and figures/
├── dashboard/            # Power BI project (.pbip), build guide, DAX, check tables, screenshots/
├── docs/                 # interview_preparation.md: the Phase 10 interview guide
├── app/                  # Streamlit web app: streamlit_app.py, views/ (6 pages), screenshots/,
│                         #   .streamlit/config.toml (only this computer can open it)
├── scripts/              # dataset download, environment check, PostgreSQL setup, powerbi/ tools
├── tests/                # 400 tests
├── requirements.txt      # minimum versions        requirements-lock.txt: exact tested versions
└── requirements-dev.txt  # test tools only (coverage, lint, schema check)
```

## Installation

Tested on Windows 11 with Python 3.14. **Python 3.12 or newer is required**: the locked NumPy, SciPy, scikit-learn
and XGBoost builds need it. Other versions and systems were not tested.

**Before you start:** you need Python 3.12+ and Git. After step 0, run every command from the project folder.

The steps:

0. **Get the code.**

   ```powershell
   git clone https://github.com/ayushmahara180057-create/Fraud-Detection-Analytics.git
   cd Fraud-Detection-Analytics
   ```

1. **Create the virtual environment.** It is an isolated set of packages for this project. Create it once.

   ```powershell
   python -m venv .venv
   ```

2. **Activate it.** Do this in every new terminal. Use the line that matches your terminal.

   - PowerShell:

     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```

   - Command Prompt (cmd):

     ```bat
     .venv\Scripts\activate.bat
     ```

   The prompt should now start with `(.venv)`.

3. **Install the exact package versions this project was tested with.**

   ```powershell
   python -m pip install -r requirements-lock.txt
   ```

4. **Download and verify the dataset.**

   ```powershell
   python scripts/download_dataset.py --download
   ```

5. **Let Jupyter and VS Code use this environment.**

   ```powershell
   python -m ipykernel install --user --name fraud-analytics --display-name "Python - fraud-analytics"
   ```

6. **Check that everything is ready.**

   ```powershell
   python scripts/check_environment.py
   ```

7. **Optional, for the web app:** install Streamlit.

   ```powershell
   python -m pip install -r requirements-optional.txt
   ```

Tips:

- **"running scripts is disabled" in PowerShell:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
  Command Prompt does not need this.
- **OneDrive or Dropbox folders:** create the environment **outside** the synced folder. Otherwise thousands of
  package files get uploaded, and they can be locked during installs. Use these instead of steps 1 and 2:

  | Terminal | Create (once) | Activate |
  |---|---|---|
  | PowerShell | `python -m venv $env:USERPROFILE\.venvs\fraud-analytics` | `& "$env:USERPROFILE\.venvs\fraud-analytics\Scripts\Activate.ps1"` |
  | Command Prompt | `python -m venv %USERPROFILE%\.venvs\fraud-analytics` | `"%USERPROFILE%\.venvs\fraud-analytics\Scripts\activate.bat"` |

  The prompt then starts with `(fraud-analytics)`.
- **Long or unusual paths:** keep the project in a short folder. Windows limits paths to 260 characters, and a very
  long folder makes `python -m venv` fail. Folder names with spaces or `&` need quotes in the shell.
- **PostgreSQL (optional, not yet tested):** `scripts/setup_database.py` is written for this and is run once. It asks
  for the `postgres` password in a hidden prompt, creates the database and writes the connection to a git-ignored
  `.env` file. It has not been run yet. Without it, everything runs on SQLite, which is verified.

## How to run

Run these from the project folder with the environment active. The times are from a run on 2026-12-29 on a laptop.

| Phase | Command | What it produces | Time |
|---|---|---|---|
| 2 Cleaning | `python -m src.data_cleaning` | `data/processed/transactions_clean.csv`, [data quality report](reports/data_quality_report.md) | 30 s |
| 3 EDA | `python -m src.eda` | [EDA findings](reports/eda_findings.md), `reports/figures/03_*.png` | 1 min |
| 4 SQL | `python -m src.database all` | database + [24 data queries with results](reports/sql_results.md); the 5 risk queries join after Phase 6 | 45 s |
| 5 Model | `python -m src.fraud_detection` | `models/fraud_model.pkl`, predictions, [model report](reports/model_performance.md) | 13–17 min |
| 6 Risk | `python -m src.risk_analysis` then `python -m src.database all` | [risk analysis](reports/risk_analysis.md), [business insights](reports/business_insights.md), predictions and cut-offs loaded into SQL, all 29 queries | 1.5 min |
| 7 Dashboard | `python -m src.dashboard_export` | 16 CSV tables for Power BI, build guide, DAX, theme | 20 s |
| 8 Tests | `python -m pytest -q` | 400 tests | 6–8 min |

`python -m src.model_report` rebuilds the Phase 5 report and charts in seconds from the saved scores.

**Score new transactions** with the saved model and the risk bands:

```powershell
python -m src.predict --input new_transactions.csv --output scored.csv
```

- The input needs the columns `V1`–`V28` and `Amount`.
- Each row gets `risk_score`, `predicted_fraud` (the alert) and `risk_band`.
- `--threshold` moves the alerts only. The bands stay where validation put them.

To see 8 test-window rows next to their historical label, run the demo. Half of the rows are frauds, so it is an
illustration, not a performance figure.

```powershell
python -m src.predict --demo
```

**Open the dashboard:**

1. Run `python -m src.dashboard_export` so the 16 tables exist.
2. Open `dashboard/fraud_dashboard.pbip` in Power BI Desktop.
3. In **Transform data > Edit parameters**, set `ExportFolder` to the full path of this project's `dashboard\exports\`
   folder, with the final backslash.
4. Click **Refresh**.

The step-by-step build is in the [dashboard guide](dashboard/powerbi_dashboard_guide.md).

**Open the web app** (after the pipeline has run, and with Streamlit installed in step 7):

```powershell
streamlit run app/streamlit_app.py
```

It opens at <http://localhost:8501> in your browser. Only this computer can reach it. Stop it with `Ctrl+C` in the
terminal.

**Notebooks** (pick the "Python - fraud-analytics" kernel):

| Notebook | Walks through |
|---|---|
| `01_data_exploration` | Structure, types, `Time`, `Amount`, V-features, class balance, limits |
| `02_data_cleaning` | Missing values, rules, duplicates, outliers, random vs chronological splits, leakage-safe scaling |
| `03_exploratory_analysis` | Fraud size and exposure, amounts, value concentration, time patterns, monitoring segments, feature signal |
| `04_fraud_detection` | Why accuracy misleads, one model step by step, SMOTE on training rows only, the budget threshold, the chosen model |
| `05_model_evaluation` | Test results with burst intervals, baselines, random vs chronological, calibration, feature reliance |
| `06_risk_analysis` | Risk bands, fraud value per band, hold vs review, the alert-queue replay, explanations, monitoring |

## SQL analysis

**Schema:** a star schema in [`sql/schema.sql`](sql/schema.sql).

- `transactions`: the fact table. It holds the actual label, data-quality flags and both splits.
- `transaction_features`: V1–V28, one row per transaction.
- Dimension tables: `dim_hour` and `dim_amount_band`.
- Model output: `model_predictions` (out-of-sample scores) and `risk_thresholds` (cut-offs chosen on validation).
- View `v_risk_scored`: every scored transaction with its data part and risk band.

**29 queries**, each with its business question and the SQL concepts it uses:

| File | Queries | Examples |
|---|---|---|
| [`fraud_analysis.sql`](sql/fraud_analysis.sql) | 16 | Fraud by amount band (JOIN), hourly profile (LEFT JOIN), running totals (window functions), medians, duplicates, fraud bursts |
| [`business_queries.sql`](sql/business_queries.sql) | 8 | KPI summary, exposure by fraud-value decile (NTILE), monitoring segments, count risk vs money risk |
| [`risk_queries.sql`](sql/risk_queries.sql) | 5 | Risk-band summary, the alert queue (ROW_NUMBER), alerts per hour vs budget, scenario budgets (non-equi join) |

Example: how the test window splits across the risk bands (`r01_risk_band_summary_test`, abridged).

```sql
SELECT risk_band,
       COUNT(*)                                                         AS transactions,
       SUM(actual_fraud)                                                AS labelled_frauds,
       ROUND(CAST(100.0 * SUM(actual_fraud) / NULLIF(SUM(SUM(actual_fraud)) OVER (), 0) AS NUMERIC), 1)
                                                                        AS share_of_test_frauds_pct,
       ROUND(CAST(SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END) AS NUMERIC), 2)
                                                                        AS labelled_fraud_value,
       COUNT(*) - SUM(actual_fraud)                                     AS genuine_payments
FROM v_risk_scored
WHERE split_column = 'split_time' AND part = 'test'
GROUP BY risk_band;
```

| risk_band | transactions | labelled_frauds | share_of_test_frauds_pct | labelled_fraud_value | genuine_payments |
|---|---|---|---|---|---|
| High | 108 | 58 | 78.4 | 5,328.88 | 50 |
| Medium | 362 | 5 | 6.8 | 673 | 357 |
| Low | 56,275 | 11 | 14.9 | 1,725.79 | 56,264 |

**How the SQL is checked:**

- Every column of every query is compared with an independent pandas calculation, including scores that sit exactly
  on a cut-off.
- Loading is one transaction, and it is reconciled with the source file through 95 checks: weighted checksums, exact
  counts and amounts in cents.
- Predictions left over from another model run are refused.

The SQL uses the subset shared by SQLite and PostgreSQL and is **verified on SQLite**. The PostgreSQL run is pending.
The data has no customer, card or merchant identifiers, so there is **no customer-level analysis**: inventing one would
fabricate insights.

## Machine learning methodology

**Two splits:**

- **Main estimate: chronological.** The model trains on the past and is judged on what came later.

  | Part | Rows | Frauds |
  |---|---|---|
  | Train | 170,236 | 342 |
  | Validation | 56,745 | 57 |
  | Test | 56,745 | 74 |

- **Random split:** reported only as an optimistic upper bound. 90 of its 95 test frauds belong to an attack that also
  has frauds in its training rows.

**No leakage:**

- Scaling, SMOTE and the model form one pipeline, fitted on training rows only.
- Raw `Time` and the label are never features.
- Model choice and thresholds come from validation, and test is scored once.
- Tests change the test rows (labels, fraud counts, feature values) and check that nothing chosen moves.

**Candidates:**

- Logistic Regression, with class weights or with SMOTE;
- Random Forest, with class weights;
- XGBoost, with and without `scale_pos_weight`;
- Isolation Forest, an unsupervised model that never sees a label.

**Yardsticks:** "always legitimate", V14 alone (the strongest single feature), and a simple amount rule.

**Rules fixed before any result:**

- Main operating point: a review budget of 2 alerts per 1,000 transactions.
- A simpler model family wins if the data shows it is at most 0.05 PR-AUC behind the best.
- The rules are stored with a fingerprint in the [model report](reports/model_performance.md).

**Chosen model: XGBoost** (`xgb_weighted_depth5`, saved as `xgboost_time_v1`).

- It had the best validation PR-AUC.
- No simpler family was shown to be within 0.05 of it.
- At the review budget, the family winners alerted 44–46 of 57 validation frauds, so the budget sets the threshold and
  PR-AUC was the tie-breaker.

**Honest uncertainty:** frauds come in bursts (attempts at most 10 minutes apart), so every confidence interval
resamples whole bursts. The test window has 74 frauds in only 14 bursts, so its intervals are approximate and probably
too narrow.

## Model evaluation

Chronological test window: 56,745 transactions with 74 labelled frauds in 14 bursts, scored once with the threshold
chosen on validation.

| Measure (at 2 alerts per 1,000) | Result | 95% interval |
|---|---|---|
| Alerts raised | 108 (1.9 per 1,000) | |
| Labelled frauds alerted (recall) | **58 of 74 (78%)** | 69%–85% |
| Alerts that were fraud (precision) | 54% (50 alerts were genuine payments) | 38%–66% |
| Fraud bursts with at least one alert | 13 of 14 | |
| Labelled fraud value in alerted payments | 69% of 7,727.67 | |
| PR-AUC (ranking quality; a useless model scores 0.0013) | 0.79 | 0.69–0.86 |
| ROC-AUC | 0.975 | |

**Against simpler approaches** (same test rows):

- **Never alert:** 99.87% accurate, 0 frauds caught.
- **Amount rule:** it alerts on 135 per 1,000 transactions and catches 27 of 74 frauds. With the same number of alerts,
  the model catches 68.
- **V14 alone:** PR-AUC 0.639, against 0.793 for the model. That gap is what the other 28 features add.
- **Random split:** PR-AUC 0.86 and recall 84%. This is optimistic, for the reason given above.

![Recall and precision against the number of alerts, on validation](reports/figures/05_threshold_tradeoff_validation.png)

More alerts catch more fraud, but a growing share of them are false. That is why the threshold comes from review
capacity rather than from 0.5. The model was not calibrated, so its score is used as a ranking only. Everything else is
in the [model report](reports/model_performance.md), including per-burst results, calibration, feature reliance and the
rebalancing comparison.

## Financial risk analysis

All cut-offs and choices were made on validation; the test window only reports what happened afterwards. Fraud values
are labelled and gross: recoveries are unknown, and the currency is not stated.

- **Risk bands:** each band has a validation cut-off and an action.

  | Band | Validation cut-off | Action |
  |---|---|---|
  | High | top 2 per 1,000, score ≥ 0.0274 | manual review (the alert) |
  | Medium | next 8 per 1,000, score ≥ 0.0016 | watch list |
  | Low | the rest | no action, which is **not** the same as safe |

  On test, the High band held 0.2% of transactions and 78% of labelled frauds (lift 412×).
- **Exposure by action.** Two actions are kept apart and never added:
  - **Holding** an alerted payment in real time reaches 69% of the labelled fraud value, but holds 50 genuine payments
    too.
  - **Reviewing after payment** can only stop later attempts of the same attack. With an instant review that is 54% of
    the labelled value; after 15 minutes, 9%. This assumes an attack can be linked to one attacker. 79% of the drop
    between 5 and 15 minutes comes from a single burst. A review after 60 minutes reaches 0% by construction: a burst
    ends at the first gap over 10 minutes, and the longest test burst lasted 39 minutes.
- **Review queue:** at 15 reviews per hour, **highest risk score first** was chosen on validation.
  - On validation it finished 44 fraud reviews within 30 minutes, against 13 for first-come-first-served.
  - On test it finished 54, against 0. The test window was replayed straight after validation, so 17 validation alerts
    were still waiting when it opened. That backlog is a large part of first-come-first-served's 0.
  - The cost: the longest wait rose to 457 minutes, against 139.
- **Explanations:** each alert is explained with XGBoost's built-in TreeSHAP contributions, checked against the model's
  own output. V1–V28 are anonymised, so an explanation names components, not business reasons.
- **Monitoring without labels:** alert counts are compared with the budget using 99% control limits. On test, 108 alerts
  were raised against 113 expected (range 87–142), and 0 of 8 hours left their range. Score drift is tracked as well.

![Share of transactions, labelled frauds and labelled fraud value in each risk band on the test window](reports/figures/06_risk_bands_test.png)

## Power BI dashboard

The dashboard was built in Power BI Desktop and saved as a Power BI project: `dashboard/fraud_dashboard.pbip`, with the
report in `.Report/` and the model in `.SemanticModel/`. These are text files that git can compare.

- **Model:** 16 typed tables, 12 relationships and 80 DAX measures.
- **Pages:** 5 report pages, plus 3 hidden check pages.
- **Not in git:** the data cache and an older `.pbix` copy stay local, because they embed the full dataset.

The pages, exported from Power BI Desktop (not mock-ups):

| | |
|---|---|
| ![Executive overview](dashboard/screenshots/p1_executive_overview.png) | ![Transaction analysis](dashboard/screenshots/p2_transaction_analysis.png) |
| **1 Executive overview:** actual labels for the whole file vs the model's alerts in the test window | **2 Transaction analysis:** where the frauds are vs where the money is |
| ![Financial risk](dashboard/screenshots/p3_financial_risk_test_window.png) | ![Model performance](dashboard/screenshots/p4_model_performance.png) |
| **3 Financial risk (test window):** risk bands, exposure by action | **4 Model performance:** test metrics with intervals, the validation choice |
| ![Alert operations](dashboard/screenshots/p5_alert_operations_test_window.png) | |
| **5 Alert operations (test window):** alert list, alert-rate control, review queue | |

**How the dashboard's numbers are checked:**

- **CHECK table.** A generated table states what each visual must show. All 76 rows were read from the built report
  through the queries its visuals send, and all match (`dashboard/check_observed.csv`). 41 of them were also read on
  screen. The CHECK rows cover 39 of the 59 visuals: every KPI card and chart with numbers except the hourly line chart.
- **Every measure against pandas.** Every measure was run in Power BI's engine and compared with a pandas twin, in 27
  filter states and for every row of the look-up tables. All 5,888 comparisons match.
- **Tools and guide.** The build and check tools are in [scripts/powerbi/](scripts/powerbi/README.md), and the full
  build is in the [dashboard guide](dashboard/powerbi_dashboard_guide.md).

## Web app

A small Streamlit app gives a live, clickable view of the project, useful for demos. Power BI stays the main
dashboard. The app only **reads** what the pipeline saved: the same 16 tables the dashboard imports, the report results
and the saved model. So it shows the same numbers and never trains or chooses anything.

| Page | What it shows |
|---|---|
| Overview | Actual labels for the whole file next to the model's alerts in the test window, kept apart |
| Where fraud happens | Count risk vs money risk by amount band, time patterns, monitoring segments (training rows only) |
| Model performance | Test results with intervals, why accuracy misleads, how the model was chosen, and an **alert-budget explorer**: move a slider and see alerts, frauds caught and the threshold, computed on validation rows only |
| Risk & operations | Risk bands, what each action can reach, the review-queue policy, and a filterable alert list (the historical label is hidden unless you switch it on) |
| Score transactions | Upload a CSV (or use the built-in sample) and the saved model scores every row and adds its risk band; a `Class` column is shown separately and never used |
| About & limits | Where the numbers come from and what the data cannot show |

| | |
|---|---|
| ![Web app overview](app/screenshots/web_overview.jpg) | ![Alert budget explorer](app/screenshots/web_budget_explorer.jpg) |
| **Overview** | **Alert-budget explorer:** at 2 per 1,000 it gives the saved threshold |
| ![Scoring the sample](app/screenshots/web_score_transactions.jpg) | |
| **Score transactions:** the label is kept apart, next to the real whole-window figure | |

Run it with `streamlit run app/streamlit_app.py` (see [How to run](#how-to-run)). `tests/test_web_app.py` checks that
the app's numbers equal the reports', that the explorer reproduces the saved thresholds without reading test rows, that
scoring never uses the label, and that every page runs without an error.

## Key findings

All of these come from the generated reports. "Fraud" means the actual label.

1. **Accuracy is the wrong measure.** With 0.17% fraud, a system that never alerts is 99.87% accurate on the test window.
   This project uses recall, precision, PR-AUC and fraud value at a fixed review budget instead.
2. **Count risk and money risk are different problems.**
   - 37% of frauds are for 1.00 or less, but they carry only 0.2% of fraud value.
   - Payments above 100 carry 88% of fraud value.
   - The largest 10% of frauds carry 62%.
3. **Fraud arrives in bursts.** The test window's 74 frauds form 14 bursts, and catching or missing one burst moves
   recall by many points. This is why the intervals resample whole bursts.
4. **A small review budget reaches most labelled fraud.** At 2 alerts per 1,000 transactions, the High band held 58 of
   74 labelled frauds, 412 times the average fraud rate. It also held 50 genuine payments.
5. **The Low band is not safe.** It held 11 labelled frauds on test; the largest was 1,096.99.
6. **The order of reviews matters as much as the threshold.**
   - At 15 reviews per hour, highest-risk-first finished 44 fraud reviews within 30 minutes on validation, against 13
     for first-come-first-served.
   - On test it finished 54 against 0. The test window started with 17 validation alerts still waiting.
   - The cost was a longer longest wait: 457 minutes against 139.
7. **Speed decides what a review can stop.** With an instant review, 54% of the labelled value arrives after the first
   alert; after 15 minutes, 9%. Most of that fall comes from one burst, so the exact numbers describe one attack's
   timing.
8. **One feature carries much of the signal.** V14 separates fraud best (KS 0.85), but the other features raise test
   PR-AUC from 0.64 to 0.79.
9. **Cleaning is about decisions, not deletions.**
   - The file has no missing or invalid values.
   - Removing IQR outliers would have deleted 477 of the 492 frauds, so the outliers are kept and flagged.
   - The 1,081 exact duplicate copies are flagged, not deleted.

## Business recommendations

Each recommendation comes from the [business insights report](reports/business_insights.md), which gives the evidence
and limits for every point.

1. **Set the alert threshold by review capacity, not at 0.5.** Here the budget is 2 per 1,000 transactions. Raising it
   on validation added at most 3 frauds per step, so the data gives no reason to move it.
2. **Review highest-risk alerts first when a backlog builds,** and staff for speed: minutes after the first alert decide
   how much of an attack can still be stopped.
3. **Do not treat the Low band as safe.** A separate high-amount review rule could catch large low-score frauds, but it
   must be evaluated on validation before use.
4. **Do not act on the Medium band without costing it.** On validation it held 450 genuine payments for 4 labelled
   frauds. On test afterwards it was 357 for 5.
5. **Monitor daily without waiting for labels:**
   - alerts against the budget, per hour and per day, with control limits;
   - the review backlog;
   - score and input drift.

   When labels arrive, track recall by count **and** by value, and false alarms per alerted fraud.
6. **Never report accuracy alone,** and never call an alert "fraud" or a held payment "money saved".
7. **To cut false alarms further, add data:** customer history, device, merchant and allow-lists. These are the levers
   that usually cut false alarms most, and this dataset has none of them.

## Testing and quality

- **Tests:** 400 tests pass. Line coverage is 82% for `src/` and `scripts/`, and 92% for the web app in `app/`.
  - 27 of them guard against data leakage.
  - Every SQL query is compared with an independent pandas result.
  - 5 check the [interview guide](docs/interview_preparation.md): its numbers to learn match the saved results, and
    every file, module and query it points to exists.
  - The dashboard's pandas twins are tested here. The DAX measures themselves were compared with them in Power BI's
    engine by `scripts/powerbi/check_measures.py`, which needs Power BI Desktop and runs outside pytest: 5,888 of 5,888
    comparisons match.
- **Reproducible:** in a fresh clone, every pipeline command and all 6 notebooks ran without error. The compared data
  files came out byte-identical to the originals.
- **Reviewed:** two independent review rounds by AI review agents found 31 issues. 28 were fixed, and the other 3
  needed no change. None of the fixes changed a reported number.
- **Not tested:** the PostgreSQL run and a fresh package install. Both are stated in the testing report.

Details are in the [testing report](reports/testing_report.md).

```powershell
python -m pytest -q                                      # all tests
python -m pip install -r requirements-dev.txt            # once, for the two checks below
ruff check --select F,E9 src scripts tests notebooks     # lint for real errors
python -m pytest --cov=src --cov=scripts                 # coverage
```

## Limitations

- **No identifiers.** The data has no customer, card, merchant or location identifiers, so there is no customer
  behaviour, geography or attacker linking. Attacks are approximated as bursts of frauds at most 10 minutes apart.
- **Two days, no dates.** Hour of day is only approximate (an assumed clock). The chronological test window is 7.7
  evening hours with no night rows, so night-time behaviour is untested there.
- **Small test.** 74 test frauds in only 14 bursts give wide intervals, and even these are approximate and probably too
  narrow (fewer than 20 independent bursts).
- **Anonymised features.** V1–V28 have no business meaning. The publisher's PCA was fitted on all rows, test rows
  included; it used no labels, but it is shared information.
- **Uncalibrated scores.** Scores are rankings, not probabilities.
- **Fraud values.** Values are gross labelled amounts in an unstated currency, with recoveries unknown. No "money
  saved" can be claimed.
- **Old, regional data.** The data is from 2013 and from one European source, so results may not transfer to today's
  payments.
- **Not yet verified on PostgreSQL.** The SQL is verified on SQLite.
- **Tested on one machine.** Everything was tested on one Windows machine with Python 3.14.

## Future improvements

- Run the SQL layer and its tests on PostgreSQL. `scripts/setup_database.py` is written for this but has not been run
  yet.
- Evaluate on more days, including nights and weekdays, and re-check the time-of-day and exactly-1.00 amount patterns
  found in the EDA.
- Calibrate the scores if a probability is needed, for example for expected-cost decisions, and choose the budget from
  measured review costs.
- Use data with card or customer identifiers, to build behaviour features and link attempts to one attacker.
- Add continuous integration (tests on every push, using synthetic data) and scheduled drift monitoring.
- Evaluate a high-amount review rule for the Low band on validation.
- Put the web app online (for example on Streamlit Community Cloud). The dataset, the model and the exported tables
  are not in the repository, so a deployment needs its own copy of them.

## Project status

| Phase | Description | Status |
|---|---|---|
| 1 | Environment setup & dataset collection | ✅ Done |
| 2 | Data understanding & cleaning | ✅ Done |
| 3 | Exploratory data analysis | ✅ Done |
| 4 | SQL database & business queries | 🟡 Verified on SQLite; PostgreSQL run pending |
| 5 | Machine-learning fraud detection | ✅ Done |
| 6 | Financial risk analysis | ✅ Done |
| 7 | Power BI dashboard | ✅ Built in Power BI Desktop as a Power BI project; CHECK table 76/76 observed in the built report; page images exported from Power BI |
| 8 | Testing & debugging | ✅ Done: 400 tests (82% coverage), fresh-clone reproducibility, two review rounds; see the [testing report](reports/testing_report.md) |
| 9 | GitHub documentation | ✅ This README and the MIT licence; plus an optional Streamlit [web app](#web-app) |
| 10 | Interview preparation | ✅ [Interview guide](docs/interview_preparation.md): a 60-second introduction, a 3-minute technical explanation, the architecture, 115 questions with answers (30 technical, 20 SQL, 20 Python/Pandas, 15 ML, 15 business, 15 difficult) and how to state impact without exaggerating |

**Reports:**

- Phase 2: [data quality](reports/data_quality_report.md)
- Phase 3: [EDA findings](reports/eda_findings.md)
- Phase 4: [SQL results](reports/sql_results.md)
- Phase 5: [model performance](reports/model_performance.md)
- Phase 6: [risk analysis](reports/risk_analysis.md) and [business insights](reports/business_insights.md)
- Phase 7: [dashboard guide](dashboard/powerbi_dashboard_guide.md)
- Phase 8: [testing](reports/testing_report.md)
- Phase 10: [interview preparation](docs/interview_preparation.md)

## Author and licence

**AYUSH MAHARA**, on GitHub as [ayushmahara180057-create](https://github.com/ayushmahara180057-create).

- **Code:** released under the [MIT License](LICENSE).
- **Dataset:** not included. Kaggle lists it under the Open Database License (database) and the Database Contents
  License (contents). Please cite: Andrea Dal
  Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, *Calibrating Probability with Undersampling for
  Unbalanced Classification*, IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
