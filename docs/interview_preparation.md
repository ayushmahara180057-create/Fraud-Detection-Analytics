# Interview preparation (Phase 10)

This guide prepares you to explain this project in interviews. It covers the ten items of the project brief:

- a 60-second introduction;
- a 3-minute technical explanation;
- the architecture;
- 115 questions with answers: 30 technical, 20 SQL, 20 Python and Pandas, 15 machine learning, 15 business
  analytics and 15 difficult ones;
- how to state business impact without exaggerating.

Every number comes from the project's generated reports, and every answer says where in the project to check it. The
guide was drafted with an AI assistant, and each part was then fact-checked against the repository.
`tests/test_interview_guide.py` re-checks the numbers to learn and every file the guide points to each time the tests
run. If a re-run of the pipeline ever changes a result, that test fails until this guide is updated.

**Three words that are never mixed:**

| Term | Meaning |
|---|---|
| Labelled (actual) fraud | The historical label in the data (`Class = 1`). |
| Alert (predicted fraud) | The model sent the transaction to manual review. It is not confirmed fraud. |
| Risk score | A number from 0 to 1 that only **ranks** transactions. It is not a probability. |

## How to use this guide

1. **Learn the table below first.** Every answer leans on these numbers. Each one belongs to one scope: the whole file,
   validation (used to choose) or test (scored once, only reported).
2. **Say the 60-second introduction aloud with a timer.** Then say it in your own words. Interviewers notice a
   memorised script.
3. **Practise the questions with the answer covered.** Answer aloud, then compare. Open the file under "Where in the
   project" and check that you could show it on screen.
4. **Spend the most time on parts 9 and 10.** Honest answers to hard questions build more trust than any number.
5. **Keep every sentence true for you.** The answers say "I" because it is your project. If someone asks who wrote
   the code, answer as in [D14](#d14-how-much-of-this-did-you-build-yourself-and-how-much-did-the-ai-assistant-do).
   Change anything that is not exactly true for you, and never claim a step you cannot explain.

**Contents:** [Numbers to know by heart](#numbers-to-know-by-heart) ·
[1. 60-second introduction](#1-60-second-project-introduction) ·
[2. 3-minute technical explanation](#2-3-minute-technical-explanation) ·
[3. Architecture](#3-project-architecture) · [4. Technical](#4-technical-questions-30) ·
[5. SQL](#5-sql-questions-20) · [6. Python and Pandas](#6-python-and-pandas-questions-20) ·
[7. Machine learning](#7-machine-learning-questions-15) · [8. Business analytics](#8-business-analytics-questions-15) ·
[9. Difficult questions](#9-difficult-questions-about-this-project) ·
[10. Impact without exaggerating](#10-explaining-business-impact-without-exaggerating)

## Numbers to know by heart

| What | Number | Scope | Source |
|---|---|---|---|
| Transactions in the dataset | 284,807 | whole file | `reports/eda_summary.json` |
| Labelled (actual) frauds | 492 (0.173%) | whole file | `reports/eda_summary.json` |
| Labelled fraud value | 60,127.97 | whole file; gross, currency not stated | `reports/eda_summary.json` |
| Test window | 56,745 transactions, 74 labelled frauds in 14 bursts | test: the last 7.7 hours, no night rows | `reports/model_results.json` |
| Alert budget and threshold | 2 per 1,000 → risk score ≥ 0.0274 | chosen on validation | `reports/model_results.json` |
| Validation at that budget | 113 alerts, 45 of 57 labelled frauds | validation | `reports/model_results.json` |
| Test alerts | 108 = 58 labelled frauds + 50 genuine payments | test, scored once | `reports/model_results.json` |
| Recall (test) | 78% (69–85%) | test; 95% interval from resampling whole bursts | `reports/model_results.json` |
| Precision (test) | 54% (38–66%) | test | `reports/model_results.json` |
| PR-AUC (test) | 0.793 (0.687–0.855) | test; a model with no skill scores 0.0013 | `reports/model_results.json` |
| ROC-AUC (test) | 0.975 | test | `reports/model_results.json` |
| Accuracy of never alerting (test) | 99.87% | test; this is why accuracy is not used | `reports/model_results.json` |
| Low band (test) | 11 labelled frauds, the largest 1,096.99 | test; "not alerted" is not "safe" | `reports/risk_results.json` |

## 1. 60-second project introduction

> Hi, I'm [your name]. This is my Fraud Detection and Financial Risk Analytics project.
>
> The problem: fraud is rare, and a bank's fraud team can check only a few payments.
>
> I used the public Kaggle dataset of 284,807 card transactions from two days in September 2013. 492 carry the
> historical fraud label, about 0.17%.
>
> I built it end to end, phase by phase, with an AI coding assistant, and ran and checked each phase: data cleaning,
> exploratory analysis, a SQL database, a machine-learning model, a risk layer with review bands, a Power BI dashboard, a web app
> and 400 tests.
>
> The headline: on a later stretch of time that I kept aside and scored only once, sending the top 2 of every 1,000
> transactions to review caught 58 of 74 labelled frauds, or 78%. 50 genuine payments were sent to review too. An
> alert is a prediction for review, not confirmed fraud.
>
> It shows how I work: I fix rules before seeing test results, and I state what the data cannot show.

### Delivery tips

- Say "58 of 74 labelled frauds" and "50 genuine payments" in the same breath. Never give the catch rate without the
  false alarms.
- Pause after "an alert is a prediction for review". It shows the interviewer that you keep the historical label and
  the model's alert apart.
- Say "with an AI coding assistant" plainly, without apology. Then be ready to explain any decision in your own words,
  because that is what the follow-up questions will test.

## 2. 3-minute technical explanation

> **Step 1: Data and cleaning.** The 284,807 rows have Time, Amount, the label, and V1 to V28, anonymised mixes
> of the original fields. Nothing was missing, so cleaning meant decisions. Deleting outliers would have removed
> 477 of the 492 frauds, so I flagged them instead, and 1,081 duplicate copies too. The main split is by
> time: the first 60% trains, the next 20% validates, and the last 20% is the test window.
>
> **Step 2: Exploratory analysis.** Count risk and money risk differ. 37% of frauds are for 1.00 or less but carry
> 0.2% of fraud value, while frauds above 100 carry 88%. Fraud comes in bursts, labelled frauds at most 10
> minutes apart, so my confidence intervals resample whole hours or bursts.
>
> **Step 3: SQL.** I built a star schema in SQLite, one fact table with lookup tables around it, and wrote 29 queries
> using joins, CTEs, which are named sub-queries, and window functions, which calculate across related rows. 95 checks
> reconcile the load with the source, and every query is checked against pandas. PostgreSQL is pending.
>
> **Step 4: Model without leakage.** Leakage means evaluation data sneaking into training or choices. So I fixed the
> rules first: training rows fit, validation chooses, and the test window is scored once. I compared Logistic
> Regression, Random Forest and XGBoost on PR-AUC, which rewards ranking frauds at the very top of the list. A
> simpler family would win if shown within 0.05. None was, so XGBoost won, with validation PR-AUC 0.793.
> Accuracy misleads: on test, never alerting is 99.87% accurate. So the threshold comes from an alert budget of 2 per
> 1,000, set on validation. On test, 108 alerts caught 58 of 74 labelled frauds. Recall, the share of labelled
> frauds alerted, is 78%, with a 95% interval of 69–85%.
>
> **Step 5: Risk layer.** The risk score, from 0 to 1, only ranks; it is not a probability. On validation I cut it
> into bands: High is the alert, Medium a watch list, and Low is not safe. It held 11 labelled test frauds. Holding
> alerted payments could reach 69% of labelled test fraud value, but also holds 50 genuine payments. A review after
> payment can only stop later attempts: 54% if instant, 9% after 15 minutes. At 15 reviews per hour, highest score
> first finished 44 fraud reviews within 30 minutes on validation, against 13 for first come, first served.
>
> **Step 6: Dashboard and web app.** My five-page Power BI dashboard has 80 DAX measures, Power BI's formulas, and all
> 5,888 comparisons with pandas match. A local Streamlit web app reads the same tables and scores uploaded
> files.
>
> **Step 7: Testing.** 400 tests pass, and 27 guard against leakage. In a fresh clone, 19 data files came out
> byte-identical.
>
> The limits are two days of 2013 data, no card ids, only 14 test bursts, uncalibrated scores, and SQL verified on
> SQLite only.

### What to show on screen while you talk

- **Step 1:** `notebooks/02_data_cleaning.ipynb` (duplicates, outliers, the two splits) and the chart
  `reports/figures/02_outlier_removal_impact.png`.
- **Step 2:** Power BI page **Transaction analysis** (the chart "Where the frauds are vs where the money is"), or
  `notebooks/03_exploratory_analysis.ipynb`, or the web-app page **Where fraud happens**.
- **Step 3:** `sql/schema.sql`, then one query from `sql/fraud_analysis.sql` (for example `q15_fraud_burst_summary`)
  and its result in `reports/sql_results.md`.
- **Step 4:** Power BI page **Model performance**, `notebooks/04_fraud_detection.ipynb` (why accuracy misleads, the
  budget threshold) and `notebooks/05_model_evaluation.ipynb` (test results with burst intervals). In the web app, open
  **Model performance** and its tab **Alert budget explorer (validation)**: at 2 per 1,000 it gives the saved
  threshold.
- **Step 5:** Power BI pages **Financial risk (test window)** and **Alert operations (test window)**,
  `notebooks/06_risk_analysis.ipynb`, or the web-app page **Risk & operations**.
- **Step 6:** Power BI page **Executive overview** (whole-file labels and test-window alerts in separate boxes), then
  the web-app page **Score transactions** with its built-in sample.
- **Step 7:** `reports/testing_report.md` and `dashboard/check_observed.csv` (76 of 76 CHECK rows match).
- Keep **About & limits** (web app) ready in case the interviewer asks what the data cannot show.

## 3. Project architecture

### (a) Data flow

Each phase is one module in `src/`, run with `python -m src.<module>`. Each one writes files that the next one reads.

```text
dataset/creditcard.csv   (284,807 rows; python scripts/download_dataset.py --download checks size, MD5 and content)
   |
   v
python -m src.data_cleaning          (loads through src/data_loader.py)
   -> data/processed/transactions_clean.csv      every row + quality flags + split + time_split
   -> reports/data_quality_summary.json, reports/data_quality_report.md
   |
   +--> python -m src.eda
   |      -> reports/eda_summary.json, reports/eda_findings.md, reports/figures/03_*.png
   |
   +--> python -m src.database all   (first run: data only)
   |      -> data/processed/fraud_analytics.db   (SQLite: 6 tables, 3 views)
   |      -> reports/sql_results.md + reports/sql_results/*.csv   (the 24 data queries)
   |
   +--> python -m src.fraud_detection   (uses feature_engineering, model_evaluation, model_report)
          -> models/fraud_model.pkl, models/fraud_model_metadata.json
          -> data/processed/model_predictions.csv   (validation + test scores only)
          -> data/processed/model_scores.npz        (every candidate's scores)
          -> reports/model_results.json, reports/model_performance.md, reports/figures/05_*.png
             |
             v
          python -m src.risk_analysis   (uses risk_report; reads the cleaned data, the saved model,
                                         model_predictions.csv, model_results.json and, for its
                                         report, eda_summary.json)
          -> data/processed/risk_thresholds.csv     (band cut-offs chosen on validation)
          -> reports/risk_results.json, reports/risk_analysis.md, reports/business_insights.md
          -> reports/risk_alert_queue_test.csv, reports/figures/06_*.png
             |
             +--> python -m src.database all   (second run: predictions + cut-offs loaded, all 29 queries)
             |
             v
          python -m src.dashboard_export   (uses dashboard_spec, dashboard_docs, dashboard_preview)
          -> dashboard/exports/*.csv   (16 tables)
          -> dashboard/powerbi_dashboard_guide.md, dax_measures.md, power_query_m.md,
             check_values.csv, fraud_dark_navy_theme.json, mockups/
             |
     +-------+------------------------------------+
     v                                            v
  Power BI Desktop                            streamlit run app/streamlit_app.py
  dashboard/fraud_dashboard.pbip              6 pages; reads the 16 tables, reports/*.json,
  5 report pages + 3 hidden check pages       the saved model and cut-offs; localhost only

Side routes:
  python -m src.predict --input new.csv --output scored.csv
      reads models/fraud_model.pkl + data/processed/risk_thresholds.csv
      -> risk_score, predicted_fraud (the alert), risk_band
  notebooks/01–06   walkthroughs; 01 and 02 also save reports/figures/01_class_balance.png
                    and 02_outlier_removal_impact.png
  python -m pytest -q   400 tests re-check every stage
```

### (b) Layers

| Layer | Code | Reads | Writes | Why it exists |
|---|---|---|---|---|
| Data | `scripts/download_dataset.py`, `src/data_loader.py`, `src/config.py` | the public copy of the Kaggle file | `dataset/creditcard.csv` (151 MB, not in git) | Gets the one source file and checks its size, MD5 checksum and content. The loader checks columns, types and labels before anyone uses the data. |
| Cleaning | `src/data_cleaning.py` | `dataset/creditcard.csv` | `data/processed/transactions_clean.csv`, `reports/data_quality_summary.json`, `reports/data_quality_report.md` | Runs quality checks, flags duplicates and outliers instead of deleting them, and builds the random and chronological splits. |
| EDA | `src/eda.py` | the cleaned data | `reports/eda_summary.json`, `reports/eda_findings.md`, `03_` charts in `reports/figures/` | Shows where labelled fraud happens. Anything that could steer the model uses only the 101,852 training rows. |
| SQL | `src/database.py`, `sql/schema.sql`, `sql/fraud_analysis.sql`, `sql/business_queries.sql`, `sql/risk_queries.sql` | the cleaned data; after Phase 6 also the predictions and cut-offs | SQLite database in `data/processed/`, `reports/sql_results.md`, one CSV per query in `reports/sql_results/` | A star schema, a reconciled load and 29 business queries. It is a second, independent route to the same numbers. |
| Model | `src/fraud_detection.py` with `src/feature_engineering.py`, `src/model_evaluation.py`, `src/model_report.py` | the cleaned data | `models/fraud_model.pkl`, `models/fraud_model_metadata.json`, `data/processed/model_predictions.csv`, `data/processed/model_scores.npz`, `reports/model_results.json`, `reports/model_performance.md`, `05_` charts | Trains the candidates on training rows, chooses on validation by rules fixed in advance, and scores the test window once. |
| Risk | `src/risk_analysis.py` with `src/risk_report.py` | the saved model, its predictions, the model results, the cleaned data | `data/processed/risk_thresholds.csv`, `reports/risk_results.json`, `reports/risk_analysis.md`, `reports/business_insights.md`, `reports/risk_alert_queue_test.csv`, `06_` charts | Turns the ranking into decisions: risk bands, hold vs review exposure, the queue policy, alert explanations and monitoring without labels. |
| Dashboard export | `src/dashboard_export.py` with `src/dashboard_spec.py`, `src/dashboard_docs.py`, `src/dashboard_preview.py` | the cleaned data, predictions, cut-offs, the alert queue, saved scores and the EDA, model and risk results | 16 CSV tables in `dashboard/exports/`, `dashboard/powerbi_dashboard_guide.md`, `dashboard/dax_measures.md`, `dashboard/power_query_m.md`, `dashboard/check_values.csv`, the theme, mock-ups | Gives Power BI plain, typed tables. It refuses to export if its inputs come from different runs, and it writes down what every visual must show. |
| Power BI | `dashboard/fraud_dashboard.pbip`, built in Power BI Desktop by following the guide; check tools in `scripts/powerbi/` | the 16 CSV tables | 5 report pages and 3 hidden check pages; `dashboard/check_observed.csv`; screenshots | The business-facing view. Its 80 DAX measures were compared with pandas twins: 5,888 of 5,888 comparisons match. |
| Web app | `app/streamlit_app.py`, `app/views/`, `app/ui.py`, `src/web_data.py` | the 16 tables, the JSON results, the saved model and cut-offs | no project files (a scored CSV only as a browser download) | A live, clickable demo on localhost: an alert-budget explorer on validation rows, and scoring of an uploaded CSV. It never trains or chooses anything. |
| Prediction CLI | `src/predict.py` | an input CSV with `V1`–`V28` and `Amount`, the saved model, `data/processed/risk_thresholds.csv` | an output CSV with `risk_score`, `predicted_fraud` and `risk_band` | Scores new rows from the command line. A `Class` column, if present, is never used for scoring. |
| Tests | `tests/`, run with `python -m pytest -q` | the code and the generated outputs | a pass or fail result | 400 tests: numbers against the reports, 27 leakage guards, every SQL query against pandas, the dashboard's pandas twins and the web app. |

### (c) Design principles

- **One source dataset.** Every data output and generated report is rebuilt from `dataset/creditcard.csv` by a few
  commands. Each phase writes files that the next phase reads, so every result can be traced back to the data.
- **Reports are generated, not typed.** The data quality, EDA, SQL, model, risk and business-insight reports are
  written by code from the computed numbers. If a re-run changes a number, the report changes with it.
- **Training fits, validation chooses, test only reports.** Scaling, SMOTE and the model learn from training rows.
  The model, threshold, risk bands and queue policy are chosen on validation. The test window is scored once. Tests
  such as `test_test_rows_influence_nothing` change the test rows and check that nothing chosen moves.
- **Label, alert and score are kept apart.** The risk score is used only for its order. It is never multiplied by an
  amount or added up as money or as an expected fraud count, and no DAX measure sums it. An alert is a prediction for
  review, never "fraud".
- **One set of numbers everywhere.** The SQL database, reports, dashboard and web app read the same saved predictions
  and cut-offs. The database refuses stale predictions, and the dashboard export refuses inputs from different runs.
- **Outputs are re-checked.** 400 tests pass. Every SQL query is compared with pandas, every DAX measure with a
  pandas twin, and all 76 dashboard CHECK rows match.
- **Reproducible.** Exact package versions are in `requirements-lock.txt` (113 packages), and the random seed is fixed
  (`RANDOM_STATE = 42` in `src/config.py`). In a fresh clone of the Phase 7 commit, 19 data files came out
  byte-identical, and the SQLite tables were identical row by row. (The database file's bytes differ, because SQLite
  lays out pages differently. The prediction script, the Power BI tools and the web app were added later and were not
  part of that clone.)

### (d) Explaining it on a whiteboard

Draw five boxes from left to right, with an arrow between each pair.

1. **Data:** "One file, 284,807 rows, 492 labelled frauds. I flag problems instead of deleting rows, and I split by
   time into train, validation and test."
2. **Analysis (EDA + SQL):** "Count risk is not money risk, and fraud comes in bursts. A star schema with 29 queries,
   each checked against pandas."
3. **Model:** "XGBoost ranks transactions. I chose it on validation by a rule fixed in advance, with a budget of 2
   alerts per 1,000."
4. **Risk decisions:** "Bands and the highest-score-first queue are chosen on validation. Hold vs review exposure and
   label-free monitoring are measured, not chosen. The test window only reports."
5. **Outputs and checks:** "A Power BI dashboard, a web app on localhost and a scoring command, all reading the same
   saved results, with 400 tests on top."

### (e) What I would change for a real production system

None of these is built. They are what a real bank system would need on top of this portfolio project.

- **A database server.** Run PostgreSQL with user accounts instead of a local SQLite file. The setup script
  `scripts/setup_database.py` is written but has not been run.
- **A scoring service.** Score each payment as it arrives through an API, with a time limit per request. Today scoring
  is a batch command (`python -m src.predict`) and a web app that only this computer can open.
- **Scheduled monitoring and retraining.** Run the alert-rate and drift checks every day as jobs, and retrain on new
  labelled data under the same "validation chooses, test reports" rules. Today these checks run once, inside the
  Phase 6 report.
- **Access control and an audit trail.** Decide who may see labels and scores, and log every review decision. This
  data has no customer details, but real data would.
- **Continuous integration.** Run the tests on every push, using synthetic data, because the real file is not in git.
  Today the tests run on one Windows machine.
- **Calibrated scores and real costs.** If the bank needs a probability, add a calibration step, and choose the alert
  budget from measured review costs instead of an assumed capacity.

## 4. Technical questions (30)

### T1. How is your project repository organised?

**Answer:** I organised it so that each folder has one job. `src/` is the Python package, with one module (one Python file) per phase: cleaning, EDA, database, model, risk analysis and the dashboard export. `sql/` holds the schema and 29 queries, and `notebooks/` holds six walkthrough notebooks. `reports/` keeps the generated Markdown and JSON results, `dashboard/` the Power BI project and its build guide, and `app/` a small web app built with Streamlit (a Python library for web apps). `scripts/` has helpers such as the dataset download and the Power BI check tools, and `tests/` has 400 automated tests. Large or generated files, such as the dataset of about 151 MB and the trained model, stay out of Git, my version-control tool, because the code rebuilds them.

**Where in the project:** `README.md`, section "Project structure"; `src/config.py` (the main folder paths are defined once here)

### T2. Walk me through the pipeline from the raw CSV to the dashboard.

**Answer:** A pipeline is a chain of steps where each step reads the files the previous step saved. Mine is one main command per phase. `python -m src.data_cleaning` checks the raw file, adds quality flags and two split columns, and saves the cleaned table. `src.eda` writes the findings. `src.database` loads a SQLite star schema, meaning one central fact table joined to small lookup tables, and runs the queries. `src.fraud_detection` trains and compares candidate models, then saves the chosen one and its scores for rows it never trained on. `src.risk_analysis` sets the risk bands (High, Medium and Low score groups) on validation rows, and `src.dashboard_export` writes 16 CSV tables for Power BI. Because each step only reads saved files, every number can be traced back to the dataset.

**Where in the project:** `README.md`, sections "System architecture" and "How to run"

**Follow-up:** *Where do the dashboard, the prediction command and the web app fit in?* They sit at the end and only read. Power BI imports the 16 exported tables, `src/predict.py` uses the saved model and the risk cut-offs, and the web app reads the same tables and reports. None of them trains a model or chooses anything.

### T3. How long does the pipeline take to run, and where does the time go?

**Answer:** The README times from my laptop are about 30 seconds for cleaning, 1 minute for EDA, 45 seconds for the database, 13–17 minutes for the model step, 1.5 minutes for risk analysis plus the database reload, and 20 seconds for the dashboard export. In the fresh-clone run (a new copy of the code, rebuilt from scratch), ten commands and six notebooks took about 25 minutes, and two thirds of that was model training. The chosen XGBoost model alone fits in 14.7 seconds. The step is slow because it trains and compares 18 configurations, including two random forests that take 53.8 and 59.1 seconds, and runs many resampling checks. To avoid re-training just to change a report, `python -m src.model_report` rebuilds it from saved scores in seconds.

**Where in the project:** `README.md`, section "How to run"; `reports/testing_report.md`, section 4; `src/model_report.py`

### T4. Why did you put the virtual environment outside OneDrive, and which Python version is needed?

**Answer:** A virtual environment is a private set of Python packages for one project. My project folder sits inside OneDrive, which uploads the files in its folder. An environment holds thousands of package files, so syncing it is slow and files can be locked during an install. So I created it in a `.venvs` folder in my user profile, and the README gives this as a tip for OneDrive or Dropbox users. Python 3.12 or newer is required, because the locked NumPy, SciPy, scikit-learn and XGBoost builds need it, and so does one f-string (a Python text template) in `src/risk_report.py`. I ran everything with Python 3.14.7 on one Windows 11 machine, so other versions and systems are untested.

**Where in the project:** `README.md`, section "Installation" (Tips); `scripts/check_environment.py` (`MIN_PYTHON`); `reports/testing_report.md`, section 12

### T5. Why do you have four requirements files?

**Answer:** Each one has a different job. `requirements.txt` lists minimum versions, so it says what the project needs. `requirements-lock.txt` pins the exact versions of all 113 packages I tested with, so someone can rebuild the same environment. `requirements-dev.txt` adds tools that check the code but are not needed for the analysis: pytest-cov for coverage (which lines the tests run), ruff for lint (automatic checks for code mistakes) and jsonschema for the Power BI file check. `requirements-optional.txt` holds optional extras, such as Streamlit for the web app (tested with version 1.69.0); they are not in the lock file. I compared the lock file with my installed packages and 113 of 113 matched, but I have not tested a fresh install into a new environment.

**Where in the project:** `requirements-lock.txt`; `requirements-dev.txt`; `reports/testing_report.md`, sections 5 and 12

### T6. How did you use Git and GitHub, and what did you keep out of the repository?

**Answer:** Git is a version-control tool that records every change. The history has one commit (a saved snapshot) per phase, so it reads Phase 1 to Phase 9 and shows how the project grew. The `.gitignore` file keeps four main kinds of file out. The dataset is about 151 MB, over GitHub's 100 MB limit, and belongs to its publishers, so a script downloads it. Processed data, dashboard exports and the trained model are rebuilt by the pipeline. The `.pbix` file embeds the full dataset, so I keep the dashboard as a Power BI project (`.pbip`), which is plain text that Git can compare. Secrets, such as the `.env` file, are never committed. `.gitattributes` makes Git store text with one line-ending style, so comparisons stay clean on every system.

**Where in the project:** `.gitignore`; `.gitattributes`; `dashboard/fraud_dashboard.pbip`

**Follow-up:** *If the model file is not in Git, how does someone get it, and is it safe to load?* They run `python -m src.fraud_detection`, which retrains and saves it, and `models/fraud_model_metadata.json`, which describes the model, is committed. The model is saved as a pickle (Python's format for saving objects), which can run code when loaded, so `load_model` should only open files you created yourself. It also checks the bundle's keys and warns if library versions changed since it was saved.

### T7. How did you check that the raw dataset was correct before using it?

**Answer:** I never used the file without checking it. `scripts/download_dataset.py` verifies that the header is exactly Time, V1–V28, Amount, Class, that every row has 31 finite numbers, that Class is only 0 or 1, and that there are 284,807 rows with 492 labelled frauds, the counts Kaggle publishes. It also compares the size and the MD5 checksum (a fingerprint of the file's bytes), but only as information, because a manual download can differ in line endings and still be valid. It uses only Python's standard library, so it works before pandas is installed. Then `load_raw_data` reads the CSV with explicit data types, and `validate_schema` raises an error if a column is missing or not numeric.

**Where in the project:** `scripts/download_dataset.py`; `src/data_loader.py` (`load_raw_data`, `validate_schema`); `tests/test_download_dataset.py`

### T8. Did the data have missing values? So what did "cleaning" mean in your project?

**Answer:** There were no missing values, and all seven consistency checks passed: no negative amounts or times, rows in time order, Class only 0 or 1, no infinite values, no missing values and a unique transaction id. So cleaning was about decisions, not deletions. I kept all 284,807 rows and added flag columns, which are True/False columns that describe a row without changing it: `is_exact_duplicate`, `is_amount_outlier` and `is_zero_amount`, plus a `feature_group_id` that links rows with identical features. My rule was "flag, don't silently delete". That way the dashboard totals still match the published dataset, and each later step can decide which rows to leave out.

**Where in the project:** `src/data_cleaning.py` (`consistency_checks`, `flag_duplicates`, `flag_amount_outliers`); `reports/data_quality_report.md`, section 2

### T9. What are your six notebooks for, when the pipeline already runs from `src/`?

**Answer:** The modules in `src/` do the work, and the notebooks explain it. A notebook is an interactive document that mixes code, charts and text. Mine walk through the project step by step, from a first look at the data to the risk analysis. They import the pipeline's own functions, for example `from src import data_cleaning as dc`, so the main calculations are not a second copy of the code. The slow model search stays out of them: `04_fraud_detection` walks through one model and then reads the saved results, and `05_model_evaluation` reads `reports/model_results.json`. In the fresh-clone run, all six ran through `jupyter nbconvert --execute` and exited with code 0. Ruff, my lint tool (automatic checks for code mistakes), also checks them; it found unused imports in 5 notebooks, which were fixed.

**Where in the project:** `notebooks/` (01–06); `README.md`, section "How to run" (the notebook table); `reports/testing_report.md`, sections 4 and 6

### T10. Your reports quote hundreds of numbers. Did you type them in?

**Answer:** No. The data quality, EDA, SQL, model, risk and business-insight reports are written by code from the computed results, and each one opens by saying how it was generated. Even verdict words such as "no clear difference" are computed, not typed. The cleaning, EDA, model and risk phases each save two forms: JSON for programs, which the dashboard export, the web app and the tests read, and Markdown for people. If a re-run changes a number, the report changes with it. Rebuilding is cheap: `python -m src.model_report` rewrites the model report and its charts from saved results in seconds, without retraining. The one exception is the testing report: it describes the test runs, it is written by hand, and it says so at the top.

**Where in the project:** `src/model_report.py` (module docstring and `main`); the opening lines of `reports/model_performance.md`, `reports/risk_analysis.md` and `reports/testing_report.md`

### T11. The dataset has no ID column. How did you identify transactions?

**Answer:** I add `transaction_id` when loading the file. It is the row's position in the original file, from 1 to 284,807. SQL joins, Power BI relationships, the alert list and the question "which transaction was flagged?" all need a stable key. It is an identifier only and is never given to a model as a feature, because a row number means nothing for a new transaction, and in this file it simply follows Time. It also makes results independent of row order: among duplicates, the copy with the lowest id stays unflagged, and the chronological split breaks ties in Time by the id. But it is not a card or customer id. The data has none, so I cannot link payments from one card.

**Where in the project:** `src/data_loader.py` (`load_raw_data` and the module docstring); `src/data_cleaning.py` (`_row_order`, `time_split`)

### T12. Explain your two split columns.

**Answer:** A split divides rows into train (to fit the model), validation (to make choices) and test (to report once). I saved two. `split` is random, stratified and grouped, 60/20/20 with seed 42 (a fixed starting point for the random generator). Stratified means each part keeps the same fraud share, 0.167%. Grouped means rows with identical features stay together, so a look-alike row never sits in two parts: 0 groups are shared. `time_split` is chronological: after sorting by Time, the first 60% is train, the next 20% validation and the last 20% test. Its test window covers elapsed hours 40.3–48.0, with 56,745 rows and 74 labelled frauds. Both splits label the 1,081 duplicate copies `excluded_duplicate`.

**Where in the project:** `src/data_cleaning.py` (`split_data`, `time_split`); `reports/data_quality_report.md`, section 6

### T13. Why did you save the splits as columns instead of splitting inside each script?

**Answer:** If every script made its own split, any small difference in code or settings could give the phases different rows. Then the EDA, the model, the SQL and the dashboard could quietly describe different test sets. So the split is computed once, in Phase 2, and saved as two columns of the cleaned file. `load_processed_data` documents that later phases must reuse them, never recompute them, and it checks that they hold only the four allowed values. The same labels travel everywhere: the database stores `split_random` and `split_time`, and Power BI has a `dim_part` table. Tests also pin the real counts, for example 56,745 rows and 74 labelled frauds in the chronological test part, so any change fails loudly.

**Where in the project:** `src/data_loader.py` (`load_processed_data`); `tests/test_data_cleaning.py` (`test_real_data_time_split_is_pinned`)

### T14. How do you stop one phase from mixing in outputs from an older run?

**Answer:** Each phase reads files that earlier phases saved, so an old file left on disk could silently mix two runs. The code refuses that at the main hand-overs. The risk phase stops if `model_results.json` and the saved model describe different models. Before the risk queries run, the database is reconciled with the current prediction and cut-off files, so it never reports risk from stale predictions. The dashboard export runs `check_sources`. It refuses results computed on different processed data, which it detects by comparing MD5 checksums (fingerprints of the file's bytes), risk results for another model or from a what-if run, and a High-band cut-off that is not the model's alert threshold. The prediction command also refuses band cut-offs from another run.

**Where in the project:** `src/risk_analysis.py` (`load_inputs`); `src/database.py` (`reconcile_predictions`); `src/dashboard_export.py` (`check_sources`, `ExportMismatch`); `src/predict.py` (`load_band_cut_offs`)

**Follow-up:** *How do you know those refusals work?* `test_check_sources_refuses_inputs_from_different_runs` breaks a consistent set of inputs in seven ways, and each must raise `ExportMismatch`. `test_cut_offs_from_another_run_are_refused` raises the High-band cut-off by 1% and checks that the prediction command refuses it.

### T15. What is data leakage, and how did you prevent it?

**Answer:** Data leakage means information the model could not have at prediction time reaches training or a choice, so results look better than they will be in real use. My rule was written down before any result: training rows fit things, validation rows choose things, and test rows are scored once and only reported. Scaling, SMOTE (which creates synthetic fraud examples to balance the classes) and the model sit in one pipeline from scikit-learn and imbalanced-learn, a chain of steps fitted together on training rows only. Raw Time, the label and the quality flags are never features. EDA that could guide modelling used only the 101,852 rows that are training rows in both splits. The risk bands and the review-queue policy were also chosen on validation, not test.

**Where in the project:** `src/fraud_detection.py` (module docstring, rule 1); `src/feature_engineering.py` (`build_preprocessor`); `src/eda.py` (`modelling_sample`)

### T16. How did you test for leakage?

**Answer:** The project has 27 test functions aimed at leakage. The strongest kind changes the test rows and checks that nothing chosen moves. `test_test_rows_influence_nothing` scrambles the test labels and re-runs the Phase 5 code on a small artificial dataset: the chosen model, the thresholds and the validation numbers must stay identical. `test_test_rows_change_nothing_that_is_chosen` does the same for Phase 6, covering the risk bands and the queue policy. Other tests are direct. A scaler (which puts features on one scale) fitted on training rows must have the training mean, even when the test rows are shifted far away. Time and the label must not be in the feature list. And SMOTE, the synthetic oversampling step, must run only while fitting.

**Where in the project:** `tests/test_fraud_detection.py`; `tests/test_risk_analysis.py`; `reports/testing_report.md`, section 8

**Follow-up:** *How do you know such a test can actually fail?* The test also asserts that the scramble did change the test PR-AUC, a score of how well frauds are ranked. So the change really reached the test results; if test rows had leaked into a choice, that choice would very likely have moved too.

### T17. Is there any leakage you could not remove?

**Answer:** Yes, and I disclosed it. First, the publisher computed the PCA behind V1–V28 on all 284,807 rows, test rows included. PCA is a method that turns the original columns into new combined columns, called components. It used no labels, so the effect should be small, but I cannot undo it. Second, the data has no card or customer ids, so two payments from the same card can fall into different parts. Third, in the chronological split I deliberately did not force look-alike rows together: 648 test rows, none of them labelled fraud, have the same features as a training row. Identical repeat payments happen in real use, so that is realistic, but I counted and reported it.

**Where in the project:** `reports/data_quality_report.md`, sections 6b and 7; `reports/testing_report.md`, section 8

### T18. How did you make the results reproducible?

**Answer:** Reproducible means the same inputs give the same outputs every time. I relied on three things. First, one fixed random seed (the starting point for random numbers), 42, set once as `RANDOM_STATE` in `src/config.py`; the random split, the bootstrap resampling and the demo sample use it or a number derived from it. Second, exact package versions in `requirements-lock.txt`, and the saved model records the library versions it was built with. Third, results do not depend on row order: feature groups are numbered by their values, and ties are broken by transaction id. The cleaning step also builds every output in memory before writing any file, so an error while building them cannot leave a mix of new and old files.

**Where in the project:** `src/config.py` (`RANDOM_STATE`); `src/data_cleaning.py` (`run_cleaning_pipeline`, `_row_order`)

### T19. How did you prove the project is reproducible?

**Answer:** The project was checked with a fresh-clone test: a new copy of the repository, rebuilt from scratch. Commit `ab6ee81`, the Phase 7 commit pushed to GitHub, was cloned into an empty folder, the dataset was copied in, and the ten pipeline commands and all six notebooks were run. Every one exited with code 0, in about 25 minutes. Then the outputs were compared. 19 data files were byte-identical: the cleaned data, the model predictions, the risk cut-offs and all 16 dashboard tables. The SQLite file's bytes differed, because SQLite lays out its pages differently each time, but all 6 tables matched row by row. Two random-forest candidates that were not chosen differed by at most 4.4e-16, which is floating-point rounding noise. The chosen model's scores were identical.

**Where in the project:** `reports/testing_report.md`, sections 4 and 5

**Follow-up:** *What did that run not cover?* The prediction command, the Power BI scripts and the web app were added after that commit, so they ran in the project folder, not in the clone. The package install was not repeated either: the clone used my existing environment.

### T20. What is your testing strategy?

**Answer:** I use pytest, a Python testing framework, and 400 tests pass in about 7.5 minutes. There are four kinds. Fast unit tests (tests of one small piece of code) run on clearly artificial tables built in `tests/conftest.py`, where I can plant problems such as duplicates or negative amounts. "Real data" tests pin the real results, such as the split counts, and are skipped rather than failed on a machine without the dataset. Independent checks compare a result with a second calculation, for example every SQL query against pandas. And 27 tests target leakage. 22 of the tests cover the web app, and 5 check this interview guide. Power BI cannot run inside pytest, so its engine checks are separate scripts that need Power BI Desktop open.

**Where in the project:** `tests/conftest.py` (`make_transactions`); `reports/testing_report.md`, sections 7, 14 and 16

### T21. What do you mean by an "independent oracle" in your tests?

**Answer:** An oracle is a second, independent way to get the expected answer, so a test does not just repeat the code it checks. My metric functions are compared with scikit-learn's. The threshold curve is compared with a brute-force calculation. Every column of every SQL query is compared with a pandas calculation, and each Power BI measure has a pandas twin. Even the alert explanations are checked against the model itself. Their feature contributions add back up to the model's own internal score, its margin, to within 4.4e-04, and they rebuild each alert's stored risk score to within 3.8e-07. So a mistake in one calculation cannot hide behind the same mistake in its check.

**Where in the project:** `tests/test_model_evaluation.py` (`test_threshold_metrics_matches_sklearn_on_random_data`); `src/dashboard_spec.py`; `src/risk_analysis.py` (`raw_contributions`, `explain`); `reports/risk_analysis.md`, section 8

### T22. Your test coverage is 82%. Is that enough?

**Answer:** Coverage is the share of code lines that run during the tests. Mine is 82% of `src/` and `scripts/` (6,081 statements) and 92% of the web app. I look at which files are low and why. `src/dashboard_preview.py` (9%) and `src/dashboard_docs.py` (18%) write mock-up images and documents; the tests check what they produce, and the fresh-clone run executed them in full. `scripts/setup_database.py` (26%) sets up PostgreSQL with a typed password and has not been run yet. `scripts/check_environment.py` (0%) was run, not unit-tested. Most importantly, coverage is not correctness: a line can run and still give a wrong answer. The real evidence of correct results is the independent comparisons.

**Where in the project:** `reports/testing_report.md`, sections 11 and 12

### T23. What did linting and the code reviews find?

**Answer:** Lint is an automatic check for code mistakes. The project uses `ruff check --select F,E9`, which looks for undefined or unused names and syntax errors. It found 27 issues, all unused imports, unused variables or empty f-strings, and all of them were fixed. There were no undefined names, broken imports or syntax errors. For review, separate Claude AI review agents read the code and the evidence, and another agent tried to refute each finding. Two rounds found 31 issues: 28 were fixed and 3 needed no change. One example: a demo test could never fail, because it counted words in a banner; it now counts the label column. None of the fixes changed a reported number.

**Where in the project:** `reports/testing_report.md`, sections 6 and 13

### T24. How does your prediction script work, and how does it check its input?

**Answer:** `src/predict.py` scores a CSV from the command line with the saved model and the risk bands chosen on validation. The input needs V1–V28 and Amount. Each row gets a `risk_score`, a 0–1 number that only ranks transactions and is not a probability; `predicted_fraud`, where 1 means an alert for manual review, not confirmed fraud; and a `risk_band`. Before scoring, it refuses missing columns, text in number columns, missing or infinite values, negative amounts and a threshold outside 0–1. It also refuses to overwrite its own input, even through a hard link (a second name for the same file), and refuses band cut-offs from another model run. File and input errors print one "Error:" line and exit with code 1.

**Where in the project:** `src/predict.py` (`score`, `score_file`, `load_band_cut_offs`); `src/fraud_detection.py` (`predict_transactions`); `tests/test_predict.py`

**Follow-up:** *What does the `--threshold` option change?* Only the alerts. The bands stay where validation put them, and a test tries thresholds of 0 and 0.5 to prove that.

### T25. How do you make sure the prediction code never uses the actual label?

**Answer:** The model's feature list is saved with it, V1–V28 and Amount, and scoring selects only those columns, so a `Class` column is simply ignored. I test this directly: `test_the_actual_label_is_never_used` flips every label and checks that the output is exactly the same. In the demo, the historical label appears in a separate column, `actual_label_evaluation_only`, only for comparison. The demo picks 8 test-window rows, 4 labelled frauds and 4 legitimate, with seed 42. Two of the labelled frauds were placed in the High band (alerted), two in Medium, and the 4 legitimate rows in Low. Frauds are heavily over-represented, so I call it an illustration, not a performance figure.

**Where in the project:** `src/predict.py` (`demo_rows`, `main`); `tests/test_predict.py`

### T26. Describe your Power BI data model.

**Answer:** It is a star schema: one large fact table, `fact_transactions`, with 284,807 rows, surrounded by small dimension tables that describe it, such as hour, amount band, risk band and split part. Summary tables, like the risk exposure and the queue replay, connect to the same dimensions. In total there are 16 tables, loaded from static CSV exports through one folder parameter, and 12 relationships, all many-to-one (many rows point to one row of another table) with single-direction filtering. That was deliberate. For the alert list Power BI can suggest one-to-one, but that is always two-way, so clicking one alert would filter every chart. Auto-detected relationships are turned off, and numeric columns are set to "Don't summarize", so ids and scores are never added up.

**Where in the project:** `dashboard/powerbi_dashboard_guide.md`, Steps 1–6; `src/dashboard_spec.py`

### T27. What are BLANK traps in DAX, and how did you avoid them?

**Answer:** DAX is Power BI's formula language, and BLANK is its empty value. The trap is that in DAX, BLANK = 0 counts as TRUE. In my fact table, 171,317 rows have no score: the training-period rows and the duplicate copies. A measure that tested a blank prediction column would count them as "not alerted". A hidden check card for labelled frauds that were not alerted must show 28: 12 validation and 16 test misses. The wrong measure would show 389, adding 342 labelled frauds from the training period and 19 from duplicate copies. So every prediction measure filters the risk-band dimension, which has an explicit "Not scored" member. Ratios also wrap the numerator in COALESCE, which turns BLANK into 0, so a true zero shows as 0.

**Where in the project:** `dashboard/dax_measures.md` (the rules at the top and `Labelled Frauds Not Alerted (FN)`); `src/dashboard_spec.py` (module docstring); `dashboard/powerbi_dashboard_guide.md`, Step 10

**Follow-up:** *Why do some measures end in "(0 if none)"?* A chart skips a BLANK point, so an hour with transactions but no labelled fraud would show a gap instead of touching zero. The CHECK table tests exactly this at hour 29.

### T28. How did you verify that the dashboard shows the right numbers?

**Answer:** In layers. First, a generated CHECK table states what each visual must show. All 76 rows were read from the built report through the queries its visuals send, and 76 of 76 match; 41 were also checked on screen. Second, `scripts/powerbi/check_measures.py` runs all 80 DAX measures in Power BI's own engine and compares each with its pandas twin (the same calculation written in pandas), across 27 filter states and every row of the look-up tables: 5,888 of 5,888 comparisons match. Third, the 68 page and visual files pass Microsoft's published schemas. The engine run found real bugs; for example, clicking a band row turned "Alerts per 1000 Scored" into 1,000. They were fixed and now have regression tests, which stop a fixed bug from coming back.

**Where in the project:** `scripts/powerbi/check_report.py`; `scripts/powerbi/check_measures.py`; `dashboard/check_observed.csv`

### T29. How did you design the Streamlit web app?

**Answer:** Streamlit is a Python library for building small web apps. My app has 6 pages and only reads what the pipeline saved: the same 16 tables as Power BI, the report JSON files and the saved model. All data code sits in `src/web_data.py` as plain pandas, which the tests check against the reports, so the app is not a second source of truth. The pages run from an overview, where whole-file labels and test-window alerts are kept apart, to an alert-budget explorer that works on validation rows only, and a page that scores an uploaded CSV without using its `Class` column. A config file sets the address to localhost, so only my computer can open it. It is not deployed online.

**Where in the project:** `src/web_data.py`; `app/streamlit_app.py` and `app/views/`; `app/.streamlit/config.toml`

**Follow-up:** *How did you test it without a browser?* With Streamlit's AppTest, which runs each page in Python. `tests/test_web_app.py` has 22 tests: every page runs without an error, the numbers equal the reports', and scoring never uses the label. One test flips every test-window label and checks that the alert-budget explorer gives the same answer, because it must work on validation rows only.

### T30. Explain one DAX measure from your dashboard.

**Answer:** DAX is Power BI's formula language, and CALCULATE is its key function: it evaluates a measure under filters I set. Take `Test Alerts`. It starts from `[Transactions]`, which simply counts the rows of the fact table. REMOVEFILTERS first clears any filter on the split part and the risk band, for example from a band row someone clicked. Then the measure adds its own scope: the test part and the High band. So a clicked band or part row cannot change the card's 108 test-window alerts. Building each measure from smaller ones keeps it short, and each one has a pandas twin. For ratios I use DIVIDE instead of the / sign, because DIVIDE returns BLANK, Power BI's empty value, instead of an error when the denominator is zero.

From `dashboard/dax_measures.md` (`Test Alerts`):

```dax
Test Alerts =
CALCULATE ( [Transactions], REMOVEFILTERS ( dim_part ), REMOVEFILTERS ( dim_risk_band ), dim_part[time_split_part] = "test", dim_risk_band[risk_band] = "High" )
```

**Where in the project:** `dashboard/dax_measures.md` (the rules at the top, `Transactions`, `Test Alerts`, `Fraud Rate`); `dashboard/powerbi_dashboard_guide.md`, "Page 1 - Executive overview"; `src/dashboard_spec.py`

## 5. SQL questions (20)

### S1. Walk me through your database design. Why did you choose a star schema?

**Answer:** A star schema has one central fact table of events and small dimension tables (lookup tables that describe those events). My main fact table is `transactions`: one row for each of the 284,807 transactions, with the amount, the historical label `actual_fraud`, quality flags and both split columns (which rows were train, validation or test). Around it sit `dim_hour` (48 elapsed hours) and `dim_amount_band` (8 amount bands). The 28 anonymised features live in `transaction_features`, one row per transaction. They are wide, not business-readable, and only two queries need them (q12 and q14). Most business questions are "group the facts by hour or band", which a star schema makes simple.

**Where in the project:** `sql/schema.sql` (design comment at the top, `CREATE TABLE transactions`, `CREATE TABLE transaction_features`); `README.md` section "SQL analysis"

**Follow-up:** *Why is there no customer or merchant table?* The dataset has no customer, card, merchant or location identifiers, so such a table would be invented data. `feature_group_id` only groups rows with identical features for duplicate and leakage checks; it is not a customer.

### S2. Which keys and constraints did you define, and how do you know they work?

**Answer:** A primary key identifies each row uniquely. A foreign key must point to an existing row in another table. `transaction_id` is the primary key of `transactions`, and `elapsed_hour` and `amount_band_id` are foreign keys to the two dimensions. In `transaction_features`, `transaction_id` is both primary and foreign key, so a transaction can have at most one feature row; the load check confirms every transaction has one. `model_predictions` has a composite key (several columns together): model, split column and transaction. I also added CHECK constraints (rules every row must pass), such as `actual_fraud IN (0, 1)` and `elapsed_hour = time_seconds / 3600`. SQLite ignores foreign keys by default, so my connection code switches them on. A test sends 13 invalid statements, and each must be rejected.

**Where in the project:** `sql/schema.sql`; `src/database.py` → `get_engine` (`PRAGMA foreign_keys = ON`); `tests/test_database.py` → `test_schema_rejects_invalid_rows`

### S3. What is the difference between COUNT(*) and COUNT(column), and how did you handle NULLs?

**Answer:** NULL means "no value". `COUNT(*)` counts rows; `COUNT(column)` counts only non-NULL values. Aggregates such as `AVG` also skip NULLs. I used that on purpose in `b01_kpi_dashboard`: `AVG(CASE WHEN actual_fraud = 1 THEN amount END)` has no ELSE, so legitimate rows become NULL and the average covers labelled frauds only, giving 122.21. With `ELSE 0` it would wrongly average over all 284,807 rows. In `q06_hourly_profile`, a LEFT JOIN (a join that keeps unmatched rows) gives NULL for hours without fraud, so `COALESCE(..., 0)` turns that into 0. In several denominators I use `NULLIF(x, 0)`, so a zero total gives NULL instead of a division error. Because the label is 0 or 1, `SUM(actual_fraud)` counts labelled frauds.

**Where in the project:** `sql/business_queries.sql` → `b01_kpi_dashboard`; `sql/fraud_analysis.sql` → `q06_hourly_profile`, `q01_overview`

### S4. What is the integer-division trap when you compute a fraud rate in SQL?

**Answer:** In SQL, an integer divided by an integer drops the decimals, so 3 / 4 gives 0. `SUM(actual_fraud) / COUNT(*)` would be 492 / 284,807, which is 0, and every fraud rate would show zero. So I write `100.0 * SUM(actual_fraud) / COUNT(*)`. The 100.0 comes first and makes the calculation decimal, which gives 0.1727%. Order matters: a `* 100.0` at the end comes too late. Sometimes I want integer division on purpose: `time_seconds / 3600` gives the whole elapsed hour, and the median query uses it to find the middle position. I also write `ROUND(CAST(x AS NUMERIC), n)`, because PostgreSQL only rounds NUMERIC (exact decimal) values to a set number of decimals.

**Where in the project:** `sql/fraud_analysis.sql` → header "Conventions" and `q01_overview`; `sql/schema.sql` → `CHECK (elapsed_hour = time_seconds / 3600)`

### S5. What is the difference between WHERE and HAVING? Give an example from your project.

**Answer:** WHERE filters single rows before grouping. HAVING filters whole groups after GROUP BY has computed the totals. My example is `q05_bands_above_overall_rate`, the only query that uses HAVING. It groups transactions by amount band and keeps the bands whose labelled fraud rate is above the overall 0.1727%. The overall rate comes from a scalar subquery (a query that returns one value). 5 of the 8 bands pass; the zero-amount band is highest at about 1.48%. WHERE cannot do this, because a band's rate does not exist until the rows are grouped.

```sql
GROUP BY b.band_id, b.band_label
HAVING 1.0 * SUM(t.actual_fraud) / COUNT(*) > (SELECT 1.0 * SUM(actual_fraud) / COUNT(*) FROM transactions)
```

**Where in the project:** `sql/fraud_analysis.sql` → `q05_bands_above_overall_rate`; result table in `reports/sql_results.md`

### S6. How did you use CASE WHEN?

**Answer:** CASE WHEN is SQL's if-then-else: it returns the value of the first true condition. 23 of my 29 queries use it. First, conditional aggregation (adding only rows that meet a condition): `SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END)` gives the labelled fraud value, 60,127.97. Second, banding: the view `v_risk_scored` (a saved query) turns each risk score (a 0–1 number that only ranks transactions) into High, Medium or Low, using cut-offs chosen on validation rows. High must be tested first, because the first true branch wins.

```sql
       CASE WHEN p.risk_score >= c.high_cut   THEN 'High'
            WHEN p.risk_score >= c.medium_cut THEN 'Medium'
            ELSE 'Low' END AS risk_band,
```

**Where in the project:** `sql/schema.sql` → view `v_risk_scored`; `sql/fraud_analysis.sql` → `q01_overview`

### S7. Which JOIN types did you use, and when does the choice matter?

**Answer:** A JOIN combines rows from two tables on a matching key. An INNER JOIN keeps only rows that match on both sides; `q04_fraud_by_amount_band` uses it to attach band labels. A LEFT JOIN keeps every row of the left table, even without a match. In `q06_hourly_profile` I start from `dim_hour` and LEFT JOIN the hourly counts. In the real data, elapsed hours 29 and 31 have no labelled fraud, yet they still appear with 0, so all 48 hours are shown. An INNER JOIN would silently drop them. I also use a CROSS JOIN (every row paired with every row) in `b03_monitoring_segments_all_rows` to attach the one-row overall rate to each segment and compute lift (segment fraud rate ÷ overall fraud rate).

**Where in the project:** `sql/fraud_analysis.sql` → `q04_fraud_by_amount_band`, `q06_hourly_profile`; `sql/business_queries.sql` → `b03_monitoring_segments_all_rows`; `tests/test_database.py` → `test_left_join_keeps_hours_without_fraud`

**Follow-up:** *How do you stop someone from "simplifying" q06 to an INNER JOIN later?* A test first makes sure its synthetic data has at least one hour without fraud, then checks that q06 still returns 48 rows, with 0 frauds in those hours. Changing the join would make that test fail.

### S8. When do you use a CTE, and when a subquery?

**Answer:** A CTE (common table expression) is a named temporary result written with WITH. A subquery is a query nested inside another. I use CTEs, in 12 of 29 queries, when the logic has steps. In `q09_top_hours_by_fraud_rate`, the first CTE computes hourly rates, the second ranks them with a window function (a calculation across related rows), and the outer query keeps the top 3. That split is needed because WHERE runs before window functions. A scalar subquery returns a single value: in `q11_frauds_above_average_legit_amount`, 164 labelled frauds are larger than the average legitimate amount of 88.29, and they carry 93.94% of labelled fraud value.

**Where in the project:** `sql/fraud_analysis.sql` → `q09_top_hours_by_fraud_rate`, `q11_frauds_above_average_legit_amount`, `q05_bands_above_overall_rate` (subquery inside HAVING)

### S9. How did you compute a running total?

**Answer:** A window function calculates across related rows but, unlike GROUP BY, keeps every row. In `q08_hourly_running_totals` a CTE first groups transactions by hour, then a running SUM adds labelled fraud value hour by hour. The frame (the rows the sum looks at) is written explicitly: from the first row to the current one. With ORDER BY, the default frame is RANGE, which treats tied values as one block, so being explicit avoids surprises. The last row shows 60,127.97, exactly the labelled fraud value from `q01_overview`, which is a quick cross-check.

```sql
       ROUND(CAST(SUM(fraud_amount) OVER (ORDER BY elapsed_hour
                  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS NUMERIC), 2) AS cumulative_fraud_amount,
```

**Where in the project:** `sql/fraud_analysis.sql` → `q08_hourly_running_totals`; result table in `reports/sql_results.md`

### S10. Did you use LAG or LEAD? What for?

**Answer:** LAG reads a value from the previous row; LEAD reads from the next. I used LAG and never needed LEAD. In `q15_fraud_burst_summary`, LAG gives the gap to the previous labelled fraud. A gap over 600 seconds, or none (NULL), starts a new burst (a chain of labelled frauds at most 10 minutes apart), and a running SUM numbers the bursts. Result: 78 bursts, the largest with 45 frauds, and 407 of 492 labelled frauds (82.7%) in bursts of 5 or more. A burst is my assumption, because the data has no card ids.

```sql
           SUM(CASE WHEN gap_seconds IS NULL OR gap_seconds > 600 THEN 1 ELSE 0 END)
               OVER (ORDER BY time_seconds, transaction_id
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)                AS burst_id
```

**Where in the project:** `sql/fraud_analysis.sql` → `q15_fraud_burst_summary`, `q16_largest_fraud_bursts`, `q08_hourly_running_totals` (LAG vs the previous hour)

**Follow-up:** *Why order by `time_seconds` and then `transaction_id`?* Two labelled frauds can share the same second, for example duplicate copies. Without a tie-breaker, the database may return tied rows in any order. The `transaction_id` tie-breaker makes the order fixed, the same on every run and on both databases.

### S11. Explain ROW_NUMBER, RANK and DENSE_RANK with your own queries.

**Answer:** All three number rows in a chosen order. ROW_NUMBER gives unique numbers, even to ties. RANK gives ties the same number, then skips (1, 1, 3). DENSE_RANK gives ties the same number without gaps (1, 1, 2). In `b05_count_risk_vs_money_risk` I RANK amount bands twice: by labelled fraud rate and by labelled fraud value. The zero-amount band ranks 1st by rate but 8th by value, while ">100 to 500" ranks 5th by rate but 1st by value (21,913.81). `q09` uses DENSE_RANK, so tied hours share a rank and none is cut from the top 3. `r02_alert_queue_test` uses ROW_NUMBER with `transaction_id` as tie-breaker, and a test plants three tied scores to check the order.

**Where in the project:** `sql/business_queries.sql` → `b05_count_risk_vs_money_risk`; `sql/risk_queries.sql` → `r02_alert_queue_test`; `tests/test_risk_sql.py` → `test_tied_scores_are_ranked_by_transaction_id`

**Follow-up:** *Did you use NTILE?* Yes, in `b02_exposure_by_fraud_decile`. NTILE(10) splits the 492 labelled frauds, largest first, into 10 groups whose sizes differ by at most one. The top group, 50 frauds of 346.94 or more, carries 62.01% of labelled fraud value, the same 62% that the EDA found in pandas.

### S12. How do you calculate a median in SQL?

**Answer:** The median is the middle value after sorting, so a few huge amounts cannot pull it up the way they pull up the mean. A built-in percentile function was not part of the SQL subset I could rely on in both SQLite and PostgreSQL. So `q10_median_amount_by_class` uses two window functions (calculations across rows that keep every row): ROW_NUMBER numbers each class's rows, COUNT(*) OVER counts the class. It keeps the middle position, or the two middle ones, using integer division. AVG of those rows is the median. The median labelled fraud amount is 9.25 against 22.00 for legitimate rows, while the means point the other way: 122.21 against 88.29.

```sql
WHERE position IN ((class_size + 1) / 2, (class_size + 2) / 2)  -- middle value(s); integer division
```

**Where in the project:** `sql/fraud_analysis.sql` → `q10_median_amount_by_class`; `tests/test_database.py` → `expected_results` (pandas median)

### S13. Did you add indexes? Why those?

**Answer:** An index is a sorted lookup structure that lets the database find rows without reading the whole table. I created 4 indexes on `transactions`: on `elapsed_hour`, `amount_band_id` and `actual_fraud`, plus one on the pair `split_random, split_time`. These are the columns my queries join, group or filter on most. Primary keys get an index automatically. The trade-off: each index slows inserts and takes space, and I load 284,807 rows. An index on a 0/1 column can only help for the rare side, the 492 labelled frauds. I did not time queries with and without indexes, so I claim no speed-up. My next step would be EXPLAIN, which shows how the database plans a query.

**Where in the project:** `sql/schema.sql` → `idx_transactions_hour`, `idx_transactions_band`, `idx_transactions_fraud`, `idx_transactions_splits`

### S14. How are model predictions stored, and how does a query know whether a row is validation or test?

**Answer:** Predictions live in `model_predictions`, separate from the historical label in `transactions`, so the label is never overwritten. Each row holds the risk score (0–1; it only ranks, it is not a probability) and `predicted_fraud`, the alert flag; a CHECK forces the flag to equal "score ≥ threshold". There is deliberately no part column. The view `v_risk_scored` (a saved query) joins `transactions` and takes the part from `split_time` for the chronological model, so the part has one source of truth. Two models are stored and score some of the same transactions, so every risk query filters `split_column = 'split_time' AND part = 'test'`.

```sql
       CASE p.split_column WHEN 'split_time' THEN t.split_time ELSE t.split_random END AS part,
```

**Where in the project:** `sql/schema.sql` → `model_predictions`, view `v_risk_scored`; `tests/test_risk_sql.py` → `test_every_risk_query_reports_test_rows_of_the_saved_model_only`

**Follow-up:** *What if the prediction file gives a row the wrong part?* The load reconciles each model, split and part through the view: row counts, alert counts and an id-weighted checksum (one summary number) of the scores. A test swaps the part of one validation row and one test row; the counts still agree, but the checksum does not, so the load is refused and rolled back.

### S15. What is a non-equi join, and where did you use one?

**Answer:** A non-equi join matches rows on a condition other than equality, such as ≥. In `r05_scenario_budgets_test` I join each scenario cut-off (the score at which a transaction becomes an alert) to every test row whose risk score is at or above it. The score only ranks; it is not a probability. All cut-offs were chosen earlier on validation scores; the table even has a CHECK that `chosen_on = 'validation'`. Test rows are only reported. At the 2-per-1,000 budget, the test window had 108 alerts containing 58 labelled frauds. At the 20-per-1,000 budget, alerts rose to 909 but labelled frauds alerted only to 65.

```sql
FROM risk_thresholds AS s
INNER JOIN v_risk_scored AS r
        ON r.model_name   = s.model_name
       AND r.split_column = s.split_column
       AND r.risk_score  >= s.cut_off
```

**Where in the project:** `sql/risk_queries.sql` → `r05_scenario_budgets_test`; `sql/schema.sql` → `risk_thresholds`

### S16. How did you protect against SQL injection?

**Answer:** SQL injection is when outside text is pasted into a query and changes what it does. The fix is parameterised queries: the SQL has placeholders, and the driver sends the values separately or escapes them safely, so they are never run as SQL. When I replace stored predictions, the DELETE uses `:m` and `:s` placeholders. The PostgreSQL setup script (written, not yet run) uses `%s` parameters, and for role and database names, which cannot be parameters, it quotes them with `sql.Identifier`. Some reconciliation SQL is built with f-strings (Python text templates), but only from fixed column names in my own code, never from user input. The 29 queries in my three `.sql` files take no inputs at all.

**Where in the project:** `src/database.py` → `_load_predictions` (placeholders), `_actual_checks` (f-strings from fixed names); `scripts/setup_database.py` → `main`

### S17. How did you use database transactions when loading data?

**Answer:** A transaction groups statements so they all succeed or all fail; on failure the database rolls back, meaning it returns to where it started. My whole load is one transaction: recreating the schema, inserting every table and reconciling against the source. If any step fails, the previous data stays untouched. One subtle problem: Python's sqlite3 driver would commit CREATE and DROP statements immediately, so I followed SQLAlchemy's documented recipe and let SQLAlchemy send BEGIN (the command that starts a transaction) itself. Two tests simulate a failure half-way through a load and a failed reconciliation; afterwards the old data still reconciles. A reload is also refused if it would delete stored predictions, unless I pass `--force`.

**Where in the project:** `src/database.py` → `load_dataframe`, `get_engine`; `tests/test_database.py` → `test_failed_reload_keeps_the_previous_data`, `test_failed_reconciliation_rolls_the_load_back`

### S18. How do you know the database holds exactly the data you loaded?

**Answer:** After loading I reconcile, meaning I compare the database with the source file, through 95 checks. Counts and totals are not enough: if a fraud label moves to another row, the fraud count and the amount total stay the same. So every column also gets a checksum (one summary number) weighted by `transaction_id`, which changes when a value moves. Whole-number checks, including amounts in cents, must match exactly; the 28 features get a tiny tolerance because they are floating-point (stored approximately). Rules such as "no row outside its amount band" must find 0 rows. A test injects 12 realistic errors, 4 of them swaps between two rows, and each is caught.

**Where in the project:** `src/database.py` → `reconcile`, `_expected_checks`, `_actual_checks`; `tests/test_database.py` → `test_reconciliation_catches_realistic_load_errors`

**Follow-up:** *Where do the 95 checks come from?* 17 base checks, 6 for the three true/false flags, 16 for the two split columns and 56 for the 28 features (two each). The expected values are computed straight from the processed data, not through the function that builds the tables, so a mistake in that mapping cannot hide itself.

### S19. How did you test that your SQL queries return correct results?

**Answer:** I used a test oracle: an independent pandas calculation of the same answer, written with its own logic. For every one of the 29 queries, every row and column of the SQL result must equal the pandas result; a rounded column may differ by at most half its rounding unit. The test data is synthetic (artificial), about 6,000 rows, with planted traps: zero and exactly-1.00 amounts, amounts exactly on band edges, two labelled frauds exactly 600 seconds apart, and duplicate copies. For risk queries, I planted scores exactly on each band cut-off and one tiny step below. Another test fails if any query lacks a pandas check. On the real data, the SQL duplicate check agrees with Phase 2: 1,081 copies, 0 flagged by only one side.

**Where in the project:** `tests/test_database.py` → `expected_results`, `test_every_query_matches_an_independent_pandas_result`, `test_every_query_has_an_independent_check`; `tests/test_risk_sql.py` → `oracle`, `test_risk_query_matches_pandas`

### S20. Your SQL is written for SQLite and PostgreSQL. What did you do for portability, and what is still pending?

**Answer:** Portability means the same SQL runs unchanged on both databases. The queries use only the subset they share: `ROUND(CAST(x AS NUMERIC), n)`, a median without a percentile function, and views dropped before tables, because PostgreSQL refuses to drop a table a view still uses. On PostgreSQL the loader uses COPY, its bulk-load command; on SQLite it uses batched INSERTs. It also turns PostgreSQL's Decimal results into normal numbers. The database tests run on SQLite, and also on PostgreSQL once a connection is configured. Honestly, only SQLite is verified. The PostgreSQL run is pending: `scripts/setup_database.py` is written but has not been run, so I do not claim it works there.

**Where in the project:** `sql/schema.sql` (comment above the DROP statements); `src/database.py` → `insert_frame`, `_copy_into_postgres`, `_numeric_from_decimal`; `reports/testing_report.md` §12 "Not tested and limitations"

**Follow-up:** *What would you do first on PostgreSQL?* Run the setup script, then `python -m src.database all`, then the test suite, which adds PostgreSQL as a second backend in a throw-away schema. I would watch the COPY loader most, because it has never run, and the Decimal handling, which was only tested by simulating it on SQLite.

## 6. Python and Pandas questions (20)

### P1. How did you load the CSV with pandas, and why did you pass explicit data types?

**Answer:** I read `dataset/creditcard.csv` with `pd.read_csv` and passed an explicit `dtype` dictionary. A dtype is the data type pandas uses to store a column. I fixed `float64` for `Time`, `V1`–`V28` and `Amount`, and `int64` for `Class`. That way, a text value in a number column fails at once instead of quietly turning the column into text. Then my `validate_schema` function checks three things: all 31 expected columns exist, they are numeric, and `Class` holds only 0 and 1. If not, it raises my own `SchemaError`. The real file passed: 284,807 rows, 30 float64 and 1 int64 columns, and zero missing values. I also add a `transaction_id` (the row's position in the file) as a stable key. It is never a model feature.

From `src/data_loader.py` (`load_raw_data`):

```python
    df = pd.read_csv(path, dtype=RAW_DTYPES)
    validate_schema(df)

    if add_transaction_id:
        df.insert(0, "transaction_id", pd.RangeIndex(1, len(df) + 1))
    return df
```

**Where in the project:** `src/data_loader.py` (`RAW_DTYPES`, `validate_schema`, `load_raw_data`); `tests/test_data_loader.py` (`test_text_in_numeric_column_is_rejected`, `test_integer_formatted_numbers_still_load_as_float`).

### P2. What is a boolean mask, and how did you use masks with `.loc`?

**Answer:** A boolean mask is a column of True/False values, one per row, made by a comparison such as "Class equals 1". `.loc` then picks rows by that mask and columns by name in one step. In my `kpis` function I build the fraud mask once and reuse it. `df.loc[fraud, "Amount"].sum()` gives the labelled fraud value, 60,127.97. `~fraud` (the tilde means "not") selects the legitimate rows. I combine conditions with `&` (and) and `|` (or), and I put each condition in parentheses, because Python applies `&` before comparisons like `>`. Masks like these showed that 181 of the 492 labelled frauds (37%) had an amount of 1.00 or less.

**Where in the project:** `src/eda.py` (`kpis`, `segment_masks`); `src/web_data.py` (`amount_facts`).

### P3. How would you check the class balance in pandas, and what did you find?

**Answer:** The quick general way is `df["Class"].value_counts(normalize=True)`. `value_counts` counts each distinct value, and `normalize=True` turns the counts into shares that add up to 1. In parts of my code I use an equivalent trick: the mean of a True/False column is the share of True values, so `fraud.mean()` is the fraud rate. My `class_balance` function reports 284,315 legitimate rows and 492 labelled frauds. That is a fraud rate of 0.1727%, or about 578 legitimate rows per fraud. It also computes the accuracy of a "model" that always says legitimate: 99.83%. That number is why I never judged a model on accuracy alone.

**Where in the project:** `src/data_cleaning.py` (`class_balance`, `run_cleaning_pipeline`); `src/web_data.py` (`whole_file_kpis`); `reports/data_quality_report.md` (section 5, Class imbalance).

**Follow-up:** *Where did you actually use `value_counts`?* In `run_cleaning_pipeline` I count the column types with `.dtypes.astype(str).value_counts()`, which gave 30 float64 and 1 int64 columns. The prediction command prints `out['risk_band'].value_counts().to_dict()`, so the user sees how many scored rows landed in each risk band.

### P4. How did you find duplicate rows, and why did you not simply drop them?

**Answer:** `DataFrame.duplicated` marks a row True if an identical row appeared earlier. In `flag_duplicates` I first put the rows in `transaction_id` order and then call `duplicated` with `keep="first"`. So the earliest copy stays unflagged, and the result never depends on how the rows happened to be sorted. With `keep=False`, every member of a duplicate group is marked instead, which I used for counting. The file has 1,081 extra copies, in groups covering 1,854 rows, and 19 of those extra copies are labelled fraud. I could not prove whether a copy was a capture error or a real repeat. So I added an `is_exact_duplicate` flag instead of deleting. Business totals keep every row; modelling leaves the copies out.

From `src/data_cleaning.py` (`flag_duplicates`):

```python
    order = _row_order(out)
    dup_in_order = out.iloc[order].duplicated(subset=CONTENT_COLUMNS, keep="first").to_numpy()
    is_dup = np.empty(len(out), dtype=bool)
    is_dup[order] = dup_in_order
    out["is_exact_duplicate"] = is_dup
```

**Where in the project:** `src/data_cleaning.py` (`flag_duplicates`, `duplicate_summary`); `tests/test_data_cleaning.py` (`test_duplicate_flags_do_not_depend_on_row_order`).

### P5. How did you detect outliers with quantiles and the IQR rule, and what did you decide?

**Answer:** A quantile is the value below which a given share of the data falls: Q1 is the 25% point and Q3 the 75% point. The IQR (interquartile range) is Q3 − Q1. Tukey's rule calls a value an outlier if it lies more than 1.5 × IQR below Q1 or above Q3. My `iqr_bounds` function does this with `.quantile(0.25)` and `.quantile(0.75)`. For `Amount`, the upper fence is 184.51, so 31,904 rows (11.2%) are outliers, including 91 labelled frauds (18.5% of all frauds). Deleting every row that is an outlier in any of the 29 model features would remove 477 of 492 frauds (97.0%). So I kept every row, added a flag, and used log(1 + Amount) in the models.

From `src/data_cleaning.py`:

```python
def iqr_bounds(values: pd.Series | pd.DataFrame, k: float = 1.5):
    """Tukey's rule: a value is an outlier if it is below Q1 - k*IQR or above Q3 + k*IQR."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr
```

**Where in the project:** `src/data_cleaning.py` (`iqr_bounds`, `flag_amount_outliers`, `outlier_impact`); `reports/data_quality_report.md` (section 4, Outliers).

**Follow-up:** *Why is the outlier flag not a model feature?* Its fences were computed on all rows, test rows included. Feeding it to the model would be data leakage, meaning information from the evaluation rows sneaking into the model. So `is_amount_outlier` is used only for EDA and the dashboard.

### P6. The `Time` column counts seconds. How did you turn it into an hour of the day?

**Answer:** `Time` is the number of seconds since the first transaction in the file, not a clock time. In `elapsed_hour` I use floor division, `// SECONDS_PER_HOUR` (3,600 seconds). It drops the remainder and gives hours 0–47 over the two days. Then `% 24`, the remainder after dividing by 24, gives an hour of day from 0 to 23. `np.where` sets day 2 for rows at or after 86,400 seconds. This rests on an assumption the publisher does not state: that the file starts at midnight. That is why the column is called `hour_of_day_assumed`. One limit I report: the chronological validation and test windows contain 0 night rows, so they cannot test a time-of-day effect.

**Where in the project:** `src/eda.py` (`elapsed_hour`, `add_time_columns`); `src/feature_engineering.py` (`add_time_of_day`); `tests/test_eda.py` (`test_time_columns`).

**Follow-up:** *How would you give a model the hour without making 23:00 and 00:00 look far apart?* In `add_time_of_day` I turn the whole hour into an angle and store its sine and cosine, so 23:00 and 00:00 sit next to each other on a circle. It stayed an experiment on training-period rows only (fit on day 1, checked on day 2): PR-AUC (a ranking measure focused on the fraud class) changed by +0.005, with an interval from −0.003 to +0.014. That is no clear difference, so the hour is not in the saved model.

### P7. How did you create amount bands? Would you use `pd.cut` or `pd.qcut`?

**Answer:** `pd.cut` puts values into bins whose edges I choose. `pd.qcut` picks the edges from quantiles, so each bin holds about the same number of rows. I used `pd.cut` with fixed round edges at 0, 1, 10, 50, 100, 500 and 1,000, plus open ends below and above, set in advance and not tuned to the data. With `right=True`, a band like ">1 to 10" includes 10 but not 1. That gives 8 bands, returned as an ordered categorical, so tables print in band order, not alphabetical order. Fixed edges are easy to explain and stay the same on new data; `qcut` edges would move whenever the data changes. The zero band had the highest fraud rate, 1.48%, a lift of 8.6x (lift = band fraud rate ÷ overall fraud rate).

**Where in the project:** `src/eda.py` (`AMOUNT_BAND_EDGES`, `amount_band`); `tests/test_eda.py` (`test_amount_band_boundaries`, `test_amount_band_table_keeps_band_order_and_shares`).

### P8. Explain `groupby` with `agg`, using an example from your project.

**Answer:** `groupby` splits rows into groups by a key, `agg` computes a summary for each group, and pandas combines the results into one table. In `rate_table` I use named aggregation: I name each output column and say which input column and function produce it. Rows per group use `"size"`, and frauds and labelled fraud value use `"sum"` (summing True/False values counts the Trues). I pass `observed=False`, so an amount band with no rows still appears instead of silently vanishing. Then I add the fraud rate, a confidence interval (a range showing how uncertain the rate is) and the lift. The same function builds the amount-band table and the 48-hour profile. There, an empty hour gets an unknown rate (NaN), never a fake 0%.

From `src/eda.py` (`rate_table`):

```python
    t = work.groupby("group", observed=False, sort=True).agg(
        transactions=("fraud", "size"), frauds=("fraud", "sum"), fraud_amount=("fraud_amount", "sum"))
```

**Where in the project:** `src/eda.py` (`rate_table`, `hourly_table`); `src/data_cleaning.py` (`split_summary`); `tests/test_eda.py` (`test_hourly_table_has_every_hour_and_unknown_rate_for_empty_hours`).

### P9. How did you join the model's predictions to the transactions, and how did you protect that join?

**Answer:** The dashboard's fact table has one row per transaction. I built it with `merge` on `transaction_id` and `how="left"`, so all 284,807 transactions stay in, although only the 113,490 validation and test rows have a risk score. I also passed `validate="one_to_one"`: pandas then raises an error if a key repeats on either side. Without it, a duplicated id would silently copy rows and inflate every count. After the merge I check two more things: each score's part matches the transaction's chronological split, and exactly the validation and test rows carry a score. Rows without a score get the explicit band "Not scored", so the dashboard cannot mistake them for "not alerted".

From `src/dashboard_export.py` (`fact_transactions`):

```python
    mine = predictions[(predictions["model_name"] == model) & (predictions["split_column"] == "split_time")]
    fact = fact.merge(mine[["transaction_id", "part", "risk_score", "predicted_fraud"]], on="transaction_id", how="left",
                      validate="one_to_one")
```

**Where in the project:** `src/dashboard_export.py` (`fact_transactions`); `src/risk_analysis.py` (`scored_rows`, the same `validate="one_to_one"` merge); `tests/test_dashboard.py` (`test_fact_refuses_inconsistent_inputs`).

**Follow-up:** *How do you know those checks really fire?* `test_fact_refuses_inconsistent_inputs` is parametrized over four broken inputs, for example a prediction whose part does not match, or a training row that was scored. Each one must raise `ExportMismatch`, so a broken join stops the export instead of producing wrong numbers. These cases cover my own checks after the merge; a repeated key is caught by pandas' `validate` itself, which raises a `MergeError`.

### P10. How did you choose data types, and how did you keep memory use down?

**Answer:** The dtype decides how pandas stores a column and how much memory it takes. All 31 original columns are numeric (30 float64, 1 int64), fixed when loading. The web app reads only what it needs: it loads the 284,807-row fact table with `usecols=FACT_COLUMNS`, which reads 9 of its 14 columns. I also matched each type to its meaning: quality flags as `bool`, amount bands as an ordered categorical, and pandas' nullable `Int64` for burst ids and ranks. With `Int64`, a missing value stays `<NA>` instead of turning the whole column into floats. The Power BI exports store flags as 0/1 integers and never include the anonymised V1–V28 features.

**Where in the project:** `src/data_loader.py` (`RAW_DTYPES`, `PROCESSED_DTYPES`); `src/web_data.py` (`load_fact`, `FACT_COLUMNS`); `src/dashboard_export.py` (`fact_transactions`).

### P11. What is the difference between a copy and a view in pandas, and how did you avoid SettingWithCopy problems?

**Answer:** A view shares data with the original DataFrame; a copy is independent. The classic trap is filtering rows and then adding a column to the result. In older pandas you could not be sure whether the original changed, and you got a `SettingWithCopyWarning`. My rule was that a function never changes its input. `add_time_columns`, `flag_duplicates` and `flag_amount_outliers` all start with `out = df.copy()`. In the web-app helpers I call `.copy()` right after filtering, before adding a column. `add_time_of_day` uses `df.assign`, which returns a new DataFrame. pandas 3, which this project uses (3.1.2), makes Copy-on-Write the default, so that warning is gone. Explicit copies still show my intent clearly.

**Where in the project:** `src/data_cleaning.py` (`flag_duplicates`, `flag_amount_outliers`); `src/eda.py` (`add_time_columns`); `src/web_data.py` (`test_metrics_table`, `queue_table`).

### P12. When did you switch from pandas to NumPy arrays, and why?

**Answer:** A NumPy array is a plain block of values with no index, so position-based work is simpler and faster. I convert with `.to_numpy()` when positions matter. In `time_split`, `np.lexsort` orders the rows by `Time`, with `transaction_id` breaking ties. After leaving out the 1,081 duplicate copies, the first 60% become train, the next 20% validation and the last 20% test: 170,236, 56,745 and 56,745 rows. In `assign_bands`, two nested `np.where` calls label each risk score High, Medium or Low, using cut-offs chosen on validation rows. The trade-off is that arrays lose the index, so I must keep rows aligned myself. That is why `predict_transactions` returns a DataFrame with the same index as its input.

From `src/risk_analysis.py`:

```python
def assign_bands(scores, high_cut: float, medium_cut: float) -> np.ndarray:
    """High = score >= high cut-off; Medium = medium cut-off <= score < high cut-off; Low = the rest."""
    s = np.asarray(scores, dtype=float)
    if not medium_cut < high_cut:
        raise ValueError("The medium cut-off must be below the high cut-off.")
    return np.where(s >= high_cut, "High", np.where(s >= medium_cut, "Medium", "Low"))
```

**Where in the project:** `src/data_cleaning.py` (`time_split`); `src/risk_analysis.py` (`assign_bands`); `src/fraud_detection.py` (`predict_transactions`).

### P13. How did you use sorting, ranking and cumulative sums?

**Answer:** A cumulative sum (`cumsum`) is a running total: each position holds the sum of everything up to it. In `fraud_value_concentration` I sort the labelled fraud amounts from largest to smallest, take the cumulative sum and divide by the total. That curve showed that the largest 10% of frauds, 50 transactions, carry 62% of the labelled fraud value. For ranking, `feature_separation` sorts features by their KS statistic, a 0–1 measure of how differently a feature is spread in fraud and legitimate rows. It also ranks a second measure with `.rank(ascending=False, method="min")`, which gives tied values the same rank. In the dashboard export, I sort scored rows by risk score and use `order.groupby("time_split_part").cumcount()` to number each row's rank inside its part.

**Where in the project:** `src/eda.py` (`fraud_value_concentration`, `feature_separation`); `src/dashboard_export.py` (`fact_transactions`, column `risk_rank_in_part`).

**Follow-up:** *Why do you care about how ties are sorted?* A stable sort (`kind="stable"`) keeps tied rows in their current order, so equal scores or times always come out the same way. In the dashboard export I also add `transaction_id` as the last sort key. So the rank of two rows with the same score never depends on the order the rows arrived in, and every run writes the same file.

### P14. What does vectorisation mean, and where did it make a real difference?

**Answer:** Vectorisation means running one operation on a whole array at once instead of looping over rows in Python. The work then happens in fast compiled code. First example: `threshold_curve` gets precision (share of alerts that are labelled fraud) and recall (share of labelled frauds alerted) at every possible threshold in one pass. It sorts the scores once, and a `cumsum` of the labels gives the labelled frauds alerted at each cut-off. A loop would re-scan every row for every threshold. Second: my hour-level bootstrap, which resamples whole hours to measure uncertainty, draws all 2,000 resamples as one index array and sums them in one step. Vectorised code is harder to read, so a test checks `threshold_curve` against a slow, simple loop.

From `src/model_evaluation.py` (`threshold_curve`):

```python
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    distinct, first = np.unique(-s_sorted, return_index=True)       # distinct scores, high -> low
    last = np.r_[first[1:], s_sorted.size] - 1                      # last row of each tie block
    tp = np.cumsum(y_sorted)[last]
    alerts = last + 1
    fp = alerts - tp
```

**Where in the project:** `src/model_evaluation.py` (`threshold_curve`); `src/eda.py` (`lift_interval_hour_bootstrap`); `tests/test_model_evaluation.py` (`test_threshold_curve_matches_brute_force_with_ties`).

### P15. How did you find fraud bursts in Python?

**Answer:** A burst is my working definition of one attack: labelled frauds at most 10 minutes, 600 seconds, apart. `fraud_bursts` sorts the fraud times with a stable sort, and `np.diff` gives the gap from each fraud to the one before. A gap over 600 seconds starts a new burst, and so does the first fraud, which gives a True/False array. `np.cumsum` turns that into burst numbers, because each True adds one. `global_burst_ids` runs it once on all frauds of the file except the duplicate copies, not inside each split, so a holdout never cuts a real attack in two. That gives 78 bursts. `kish_effective_n` turns the burst sizes into an effective sample size, how many independent cases they are worth: about 8 for the test window's 74 frauds.

From `src/eda.py` (`fraud_bursts`):

```python
    times = np.asarray(times, dtype=float)
    order = np.argsort(times, kind="stable")
    new_burst = np.r_[True, np.diff(times[order]) > gap_seconds]
    ids = np.empty(len(times), dtype=int)
    ids[order] = np.cumsum(new_burst) - 1
    return ids
```

**Where in the project:** `src/eda.py` (`fraud_bursts`); `src/model_evaluation.py` (`global_burst_ids`, `kish_effective_n`); `tests/test_model_evaluation.py` (`test_global_burst_ids_span_the_whole_file_and_skip_duplicates`); `tests/test_database.py` (`expected_results`, where this function is the pandas answer for the SQL burst query `q15_fraud_burst_summary`).

**Follow-up:** *What happens at exactly 600 seconds?* The rule is "greater than 600", so a gap of exactly 600 seconds stays in the same burst and 601 starts a new one. A test plants both cases. The SQL query uses the same rule, `gap_seconds > 600`, so both routes give the same bursts.

### P16. How did you organise test data with pytest fixtures?

**Answer:** A fixture is a helper that prepares something a test needs; pytest passes it in when the test names it as an argument. In `tests/conftest.py`, `make_transactions` is a factory fixture. It returns a function that builds a small, random, clearly artificial table with the same 31 columns as the real data. Each test picks the size and seed and can plant problems, such as a negative amount. So unit tests run in milliseconds and do not need the 151 MB dataset. I also used pytest's built-in `tmp_path` fixture for temporary files, and `scope="module"` for expensive fixtures, such as loading the saved model once per test file. The full suite has 400 passing tests.

**Where in the project:** `tests/conftest.py` (`make_transactions`); `tests/test_predict.py` (fixtures `bundle` and `rows`); `tests/test_data_loader.py` (fixture `processed_csv`).

### P17. How did you use `pytest.mark.parametrize` and `pandas.testing.assert_frame_equal`?

**Answer:** `parametrize` runs one test function several times with different inputs, and pytest reports each case separately. In `test_consistency_checks_catch_planted_problems` I plant seven different problems, such as a negative amount, an infinite value or a repeated id. The test checks that the matching rule fails each time. `assert_frame_equal` compares two DataFrames value by value, including column names, index and dtypes, and shows exactly where they differ. I used it in a leakage test, which checks that scoring never uses information it must not use. `test_the_actual_label_is_never_used` scores the same rows twice: once as they are, once with every `Class` label flipped. The two outputs must be identical.

**Where in the project:** `tests/test_data_cleaning.py` (`test_consistency_checks_catch_planted_problems`); `tests/test_predict.py` (`test_the_actual_label_is_never_used`); `tests/test_web_app.py` (`test_scoring_an_upload_never_uses_the_label_and_refuses_bad_input`).

**Follow-up:** *Why not compare the two DataFrames with `==`?* `==` returns a whole table of True/False values, not one answer, and missing values (NaN) never count as equal. `assert_frame_equal` gives one clear pass or fail, also checks the index and dtypes, and by default allows a tiny tolerance for floating-point numbers. For single numbers I used `pytest.approx`.

### P18. Why did you use dataclasses and type hints?

**Answer:** A dataclass is a class mainly for holding data; Python writes the constructor and the equality check for me. Type hints, such as `str | Path` or `tuple[float, float]`, document what a function takes and returns. Each of the 18 model configurations is a frozen `Candidate` dataclass with a name, family, role, imbalance method and parameters. Frozen means it cannot be changed after it is created, so no step can quietly edit a configuration. `RiskConfig` holds the band budgets (High = top 2 per 1,000, High plus Medium = top 10 per 1,000) and checks them in `__post_init__`, which runs right after creation. Because dataclasses compare by value, `is_default` is just `self == RiskConfig()`. A what-if run is then written to its own folder instead of overwriting the main results.

**Where in the project:** `src/fraud_detection.py` (`Candidate`, `candidate_list`); `src/risk_analysis.py` (`RiskConfig`, `run_risk_analysis`).

### P19. How did you compute the PSI drift measure with NumPy?

**Answer:** PSI, the population stability index, measures how far a distribution has moved between two periods. My `psi` function counts the values in each bin with `np.histogram`, for the reference period and the current one, and turns the counts into shares. An empty bin would make the logarithm infinite, so `np.maximum` puts a small floor, 0.0001, under every share. Then it sums (current − reference) × ln(current ÷ reference) over the bins. The bin edges are frozen on validation scores: deciles (the cut points that split the scores into ten equal groups) below the loosest scenario cut-off, plus every scenario cut-off itself, so the alert region gets bins of its own. For scale, random samples drawn from validation alone reach 0.0009, against 0.0119 from validation to test.

From `src/risk_analysis.py` (`psi`):

```python
def psi(reference: np.ndarray, current: np.ndarray, edges: np.ndarray) -> float:
    """Population Stability Index of `current` against `reference` on fixed bin edges (epsilon-smoothed)."""
    r = np.histogram(reference, bins=edges)[0] / max(len(reference), 1)
    c = np.histogram(current, bins=edges)[0] / max(len(current), 1)
    r, c = np.maximum(r, PSI_EPS), np.maximum(c, PSI_EPS)
    return float(np.sum((c - r) * np.log(c / r)))
```

**Where in the project:** `src/risk_analysis.py` (`psi`, `score_bin_edges`, `drift_checks`, constant `PSI_EPS`); `tests/test_risk_analysis.py` (`test_psi_and_frozen_bins`); `reports/risk_analysis.md`, section 9 "Monitoring".

**Follow-up:** *How do you know the function is right?* `test_psi_and_frozen_bins` checks that a sample compared with itself gives 0, that a clearly changed sample gives more than 0.1, and that every scenario cut-off becomes a bin edge.

### P20. How did you use caching in the Streamlit app without showing stale numbers?

**Answer:** Streamlit reruns the whole page script on every click, so without caching it would re-read the 284,807-row table each time. In `app/ui.py` I wrap the loaders with `@st.cache_data` for tables and JSON results, which stores the returned data. The saved model uses `@st.cache_resource`, which keeps one shared object instead of copying it. The risk with any cache is stale data: if the pipeline rewrites a file, the app could keep showing old numbers. So every loader also takes the file's modification time (`st_mtime_ns`) as an argument. When a file changes, the cache key changes, and the next page view reads the new file. `max_entries` caps how many versions each cache keeps. The app runs on localhost only.

**Where in the project:** `app/ui.py` (`_stamp`, `_fact`, `_model`); `src/web_data.py` (`load_fact`, `load_table`); `app/.streamlit/config.toml`.

**Follow-up:** *Why keep the pandas logic outside the Streamlit files?* The calculations are plain pandas functions in `src/web_data.py`, and `app/ui.py` adds the caching on top. So the 22 web-app tests can call those functions directly and compare them with the reports. They also check that every page runs.

## 7. Machine learning questions (15)

### M1. How did you frame the machine-learning part of this project?

**Answer:** I framed it as a ranking problem with a review budget. The model is a supervised classifier, which means it learns from past examples where the answer is known, here the historical `Class` label. For every transaction it gives a risk score between 0 and 1. The score only ranks how suspicious a transaction is. A bank cannot review everything, so I assumed a team can review 2 transactions per 1,000. A cut-off set on validation rows to fill that budget turns the top-ranked transactions into alerts, which means they go to manual review. An alert is a prediction, not confirmed fraud. I trained on the earliest 170,236 transactions, with 342 labelled frauds. That is 2.0 frauds per 1,000, so the budget is in the same range.

**Where in the project:** `reports/model_performance.md` §2 "Words used in this report" and §3 "Rules fixed before any result was computed"; `src/fraud_detection.py` (module docstring, constants `ALERT_BUDGETS` and `PRIMARY_BUDGET`, and `predict_transactions`, which returns `risk_score`, `decision_threshold` and `predicted_fraud`).

### M2. Only about 0.17% of transactions are fraud. Why didn't you judge the model by accuracy?

**Answer:** Accuracy is the share of all transactions that get the right label. When almost everything is legitimate, a "model" that never raises an alert already looks excellent. In my chronological test window, never alerting scores 99.87% accuracy and flags 0 of the 74 labelled frauds. My model scores 99.88%, almost the same, even though 58 of the 74 labelled frauds were among its alerts. The simple amount rule scores only 86.45%, yet 27 labelled frauds were among its alerts. So accuracy ranks the useless option above a rule that finds something. Instead I use measures that focus on the fraud class, such as recall: the share of labelled frauds that got an alert. I show accuracy only to explain why it misleads.

**Where in the project:** `reports/model_performance.md` §1 ("Why not accuracy") and §8 "Baselines on the same test rows"; `src/model_evaluation.py` module docstring ("Why not accuracy?") and `threshold_metrics`; the "Why accuracy misleads" part of the web app's Model performance page (`app/views/model.py`).

### M3. Explain precision and recall using your own test results.

**Answer:** Recall is the share of labelled frauds that received an alert. Precision is the share of alerts that were labelled fraud. In the chronological test window, at my threshold, the model raised 108 alerts. 58 of the 74 labelled frauds were among them, so recall is 78%, with a 95% interval, a range of plausible values, of 69–85%. The other 50 alerts were genuine transactions, so precision is 54% (38–66%). 16 labelled frauds got no alert. The two trade off. At a looser budget of 5 alerts per 1,000, recall rose to 82%, but precision fell to 25%, with 180 false alarms. I scored the test rows once, only to report these numbers.

**Where in the project:** `reports/model_performance.md` §8 "Test results (chronological split, scored once)" and §9 "What the four outcomes mean for a bank"; `src/model_evaluation.py` `threshold_metrics` and `confusion_counts`; `reports/figures/05_confusion_matrix_test.png`.

**Follow-up:** *Which matters more here, precision or recall?* It depends on costs the data does not contain: the cost of a review, the trouble for a genuine customer, and the loss from a missed fraud. Because I could not measure them, I fixed the review capacity instead and made the best use of it. F1, which combines precision and recall into one number and weighs a miss and a false alarm equally, is reported alongside, not used to decide.

### M4. Why did you use PR-AUC as your main metric instead of ROC-AUC?

**Answer:** ROC-AUC is the chance that a random fraud gets a higher score than a random legitimate transaction. PR-AUC, or average precision, summarises precision, the share of alerts that are labelled fraud, across all recall levels, so it focuses on the fraud class. With 99.8% legitimate rows, ROC-AUC can look excellent while most alerts are false. Isolation Forest, which only looks for unusual rows, is my clearest example. On validation its ROC-AUC was 0.937, but its PR-AUC was only 0.022, and at 2 alerts per 1,000 it alerted on 1 of 57 labelled frauds. Also, a useless model gets a PR-AUC about equal to the fraud rate, not 0.5. On test that no-skill value is 0.0013. My model's PR-AUC is 0.793, 608 times that, and its ROC-AUC is 0.975.

**Where in the project:** `src/model_evaluation.py` `ranking_metrics` (its docstring explains both metrics); `reports/model_performance.md` §5 "Model comparison on validation" and the "Ranking" line in §8; `reports/figures/05_pr_curves_validation.png`.

### M5. How did you deal with the class imbalance?

**Answer:** Class imbalance means one class is far rarer than the other. Across the file there are about 578 legitimate transactions per fraud. I compared three fixes on validation. Class weights make Logistic Regression and Random Forest count each training fraud more heavily. For XGBoost, `scale_pos_weight`, set to legitimate ÷ fraud training rows, does the same. SMOTE creates synthetic frauds between real training frauds; I tried it with Logistic Regression only, at 0.1 and 1.0 frauds per legitimate row. For Logistic Regression, PR-AUC, my main ranking measure, rose from 0.633 without rebalancing to 0.752 with class weights and 0.765 with SMOTE 1.0. For XGBoost at depth 3, weighting made no clear difference: 0.755 weighted, 0.770 unweighted. At the 2-per-1,000 budget, recall showed no clear difference in any comparison.

**Where in the project:** `reports/model_performance.md` §7 "Does class weighting or SMOTE help?"; `src/fraud_detection.py` `build_estimator`, `fit_candidate` (computes `scale_pos_weight` from the training rows) and `imbalance_comparison`; `reports/model_results.json` → `time_split.imbalance_comparison`.

**Follow-up:** *Why does SMOTE only touch the training rows?* If SMOTE ran before the split, synthetic frauds built from validation or test frauds would leak into training, and the evaluation rows would no longer have the real fraud rate. I put SMOTE inside an imbalanced-learn pipeline, which resamples only while fitting, so validation and test rows are never resampled. The test `test_smote_runs_only_while_fitting` in `tests/test_fraud_detection.py` checks this.

### M6. How did you choose the decision threshold?

**Answer:** A threshold is the cut-off score at or above which a transaction becomes an alert. I did not use the default 0.5. I chose it from an alert budget of 2 per 1,000, on the validation rows, which are the part of the timeline I kept for choosing. The function takes the highest scores, at most 2 per 1,000, and puts the cut-off half-way to the next lower score. It needs no labels. That gave 0.0274. On validation it produced 113 alerts, and 45 of the 57 labelled frauds were among them. I froze it and carried it to the test window unchanged, where it gave 108 alerts, 1.9 per 1,000. Across resampled validation sets the threshold's 90% range was 0.0195–0.0460, but recall moved by only 1 fraud of 57.

**Where in the project:** `src/model_evaluation.py` `threshold_for_budget` (the same rule as `SortedScores.budget_threshold`, which `threshold_choices` calls); `src/fraud_detection.py` `threshold_choices`; `reports/model_performance.md` §10 "Threshold choice and its stability"; `models/fraud_model_metadata.json` (`threshold`, `operating_points`); `reports/figures/05_threshold_tradeoff_validation.png`.

**Follow-up:** *Why not use the threshold with the best F1 score?* F1 weighs a missed fraud and a false alarm equally, which is a statistical convention, not a business rule. The best-F1 threshold on validation (0.8999) was also unstable: across resamples, recall moved by 6 frauds of 57, against 1 for the budget threshold. I still report it: on test it gave 62 alerts, 55 of the 74 labelled frauds among them, and 7 false alarms.

### M7. Why did you split the data by time instead of randomly?

**Answer:** A chronological split keeps time order. I trained on the first 60% of transactions, validated on the next 20% and tested on the last 20%. That copies real use: a model always scores later transactions. A random split mixes the two days. Frauds come in bursts, which I define as frauds at most 10 minutes apart, probably one attack. So a random split puts parts of the same attack in training and test: 90 of the 95 random-test frauds shared a burst with training frauds. Even on measures that ignore the fraud rate, random looks better, for example recall when only 0.05% of genuine transactions are alerted: 84% against 77%. So the random split is only an optimistic upper bound.

**Where in the project:** `src/data_cleaning.py` `time_split` and `split_data`; `reports/model_performance.md` §11 "Random split - an optimistic upper bound"; `reports/model_results.json` → `split.like_for_like` and `split.test_frauds_sharing_a_burst_with_training_frauds`.

### M8. What baselines did you compare against, and how did Isolation Forest do?

**Answer:** A baseline is a simple yardstick a model must beat. On the same test rows, the amount rule, alert if 0 < Amount ≤ 1 or Amount > 500, raised 135.1 alerts per 1,000, and 27 of the 74 labelled frauds were among them. With a cut-off matched to the rule's alert rate on validation and carried over, my model raised 103.9 per 1,000, and 67 of the 74 were among its alerts. A Logistic Regression using only V14, the strongest single feature in my EDA, reached a test PR-AUC of 0.639 against 0.793, which shows what the other 28 features add. Isolation Forest is unsupervised: it never sees labels and only looks for unusual rows. Its validation PR-AUC was 0.022. Unusual is not the same as fraud.

**Where in the project:** `src/fraud_detection.py` `AmountRule`, `AnomalyPercentile` and `baselines_on`; `reports/model_performance.md` §8 "Baselines on the same test rows" and the `isolation_forest` row in §5; `tests/test_fraud_detection.py::test_isolation_forest_never_sees_labels`.

### M9. Which model families did you compare, and how did you decide between them?

**Answer:** I trained 18 configurations: three baselines, Logistic Regression, Random Forest, XGBoost, and Isolation Forest for comparison. Only "selectable" ones could win. I fixed the rule before seeing any result. Inside each family, the best validation PR-AUC, my main ranking measure, wins. The best family winner is the reference. For each other family I measured its PR-AUC shortfall in 2,000 paired redraws of the validation bursts; paired means every model is scored on the same redraws. Its 97.5th percentile is a one-sided upper bound, 97.5 rather than 95 because a Bonferroni correction adjusts for two comparisons. If the bound is at most 0.05, the family is "non-inferior": not meaningfully worse. I pick the first non-inferior family in the order Logistic Regression, Random Forest, XGBoost, simplest first.

**Where in the project:** `src/fraud_detection.py` `candidate_list`, `choose_family` and the constants `NON_INFERIORITY_MARGIN` and `FAMILY_ORDER`; `reports/model_performance.md` §3 rule 4 and §6 "How the model was chosen"; `tests/test_fraud_detection.py::test_simpler_family_wins_when_shown_to_be_within_the_margin`.

### M10. Why did XGBoost (`xgb_weighted_depth5`) win?

**Answer:** XGBoost builds many small decision trees one after another, each correcting the earlier ones. Its best configuration, depth 5 with fraud weighting (`scale_pos_weight`), had the best validation PR-AUC, my main ranking measure: 0.793 (0.72–0.85). Random Forest's winner had 0.773, and the upper bound of its shortfall, a cautious high estimate across resamples, was 0.055, just over my 0.05 margin. Logistic Regression's winner had 0.753, with an upper bound of 0.100. No simpler family was shown to be within 0.05, so the rule chose XGBoost. I don't oversell it. The runner-up, unweighted XGBoost, scored 0.786 with an overlapping interval. Validation numbers also carry a "winner's curse": the winner was partly chosen for lucky noise. The honest figure is the test PR-AUC, 0.793 (0.687–0.855).

**Where in the project:** `reports/model_performance.md` §6 "How the model was chosen"; `reports/model_results.json` → `time_split.selection` (`decided_by`, `comparisons`, `resample_win_share`); `models/fraud_model_metadata.json` (`candidate`).

**Follow-up:** *Random Forest's winner alerted on 46 validation frauds and XGBoost on 45. Why not pick Random Forest?* At the 2-per-1,000 budget the family winners alerted on 44, 45 and 46 of 57, and Random Forest's paired recall difference was +2 points (+0 to +6), so there was no clear difference. Changing the rule after seeing results would be cherry-picking, so the pre-registered PR-AUC rule acted as the tie-breaker. XGBoost also fitted faster: 14.7 seconds against 53.8.

### M11. How does XGBoost work, and which settings did your chosen model use?

**Answer:** XGBoost is a gradient-boosting method. It builds decision trees, chains of yes/no questions about the features, one after another, and each new tree is fitted to correct the errors the earlier trees still make. A small learning rate, 0.05 in my model, means each tree adds only a small step, so 500 trees build the score gradually. Each tree is at most 5 levels deep and sees a random 80% of the training rows and 80% of the features, which adds randomness against memorising. `scale_pos_weight`, the number of legitimate training rows divided by the number of fraud training rows, makes each fraud count that many times more. I compared only depth 3 or 5, weighted or not; the other settings were the same for every XGBoost candidate.

**Where in the project:** `src/fraud_detection.py` `build_estimator` (the XGBoost settings), `candidate_list` and `fit_candidate` (computes `scale_pos_weight` from the training rows); `models/fraud_model_metadata.json` (`candidate`).

**Follow-up:** *Why not tune the learning rate or the number of trees too?* The validation set has only 57 labelled frauds in 13 bursts, so a bigger search would mostly fit noise. The `candidate_list` docstring says exactly that: the grids are small on purpose.

### M12. How did you check that the model was not overfitting?

**Answer:** Overfitting means a model memorises its training data and then does worse on new data. I kept the grids small on purpose, because validation has only 57 frauds in 13 bursts, so a big search would mostly fit noise. XGBoost trees were limited to depth 3 or 5. Raw `Time` is never a feature, so the model cannot memorise when past bursts happened. The model was trained once and not refit on validation. The test window, which it never saw, was scored once at the end. ROC-AUC, which does not depend on the fraud rate, was 0.982 on validation, where I chose the model, and 0.975 on test, a small drop. Removing any one test burst keeps the ranking measure PR-AUC between 0.77 and 0.81.

**Where in the project:** `src/fraud_detection.py` `candidate_list` (docstring: "Grids are small on purpose") and `build_estimator`; `src/feature_engineering.py` module docstring (why raw `Time` is left out); `reports/model_performance.md` §5 and §8; `tests/test_fraud_detection.py::test_test_rows_influence_nothing`.

### M13. Which features does the model rely on, and can you explain why one transaction got an alert?

**Answer:** For the whole model I used permutation importance: shuffle one feature on the validation rows 30 times and measure how much PR-AUC, my ranking measure, drops. V4 caused the biggest drop (0.102), then V14 (0.083) and V12 (0.051); Amount only 0.004. The strongest EDA features are correlated, so I also shuffled eight of them together: PR-AUC fell by 0.792. For single alerts I used XGBoost's built-in TreeSHAP in the risk phase. It splits an alert's score, on the model's internal scale, into a push from each feature, compared with a typical validation transaction. Over the 108 test alerts, the top 3 features carry a median 46% of the total contribution. V1–V28 are anonymised PCA components, mixes of hidden original columns, so I can name components, not business reasons.

**Where in the project:** `src/fraud_detection.py` `permutation_importance_table`; `reports/model_performance.md` §13 "Which inputs does the model rely on?"; `src/risk_analysis.py` `raw_contributions` and `explain`; `reports/risk_analysis.md` §8 "Why was a transaction alerted? (explanations)".

### M14. Is your risk score a probability?

**Answer:** No. A score is calibrated when transactions scored around 0.3 turn out to be fraud about 30% of the time. I ran no calibration step, and fraud weighting (`scale_pos_weight`) can push scores up. My reliability check compares scores with labelled frauds band by band. If the scores were probabilities, their sum would match the labelled frauds in every band. In total it looks close: 62.1 against 57 on validation, 73.3 against 74 on test. Band by band it fails. In the lowest band the sum is 2.8 times too low on validation and 4.8 times on test; the small bands in between are together 2.6 and 3.0 times too high. The errors cancel. So I only rank with the score, never multiply it by an amount or add it up.

**Where in the project:** `reports/model_performance.md` §14 "Is the risk score a probability?"; `reports/figures/05_reliability.png` (drawn by `plot_reliability` in `src/model_report.py`); `src/model_evaluation.py` `reliability_table`; `reports/model_results.json` → `time_split.score_totals`.

**Follow-up:** *How would you calibrate it?* I would fit a calibration step, such as Platt scaling (a logistic curve on the score) or isotonic regression (a step-wise increasing mapping), on validation rows, then check it with the reliability table on rows that were not used to choose anything. With only 57 validation frauds that fit would itself be fragile, which is why I kept the score as a ranking. I would only do it if a probability is really needed, for example for expected-cost decisions.

### M15. If you had more time, what would you try next on the model?

**Answer:** First, more data. My test window is 7.7 evening hours with 14 bursts and no night rows, so I would evaluate on more days, including nights, and re-check the time-of-day pattern. Second, data with card or customer identifiers, which this dataset does not have. Then I could build behaviour features, such as how often a card is used, and link attempts to one attacker instead of approximating bursts. Third, calibration if a probability is needed, and a budget based on measured review costs instead of my 2-per-1,000 assumption. Fourth, scheduled drift monitoring, which checks whether incoming data or scores change over time. A larger hyperparameter search, trying many model settings, only makes sense with more fraud bursts; with 57 validation frauds it would mostly fit noise.

**Where in the project:** `README.md` "Future improvements" and "Limitations"; `src/fraud_detection.py` `candidate_list` docstring (why the grids are small); `reports/model_performance.md` §18 "Limitations"; `reports/risk_analysis.md` §9 "Monitoring".

## 8. Business analytics questions (15)

### B1. What business problem does your project solve, and who would use its output?

**Answer:** A card issuer has to decide, payment by payment, which transactions its small fraud team should check. Fraud is rare: 492 of 284,807 transactions (0.17%) are labelled fraud, and it comes in bursts of attempts made minutes apart. An alert means the model sends a payment to manual review. Too few alerts let fraud through; too many bury the team in genuine payments. I had two kinds of user in mind. Fraud-operations analysts get a ranked alert list with the top reasons for each alert. A risk manager gets the bigger decisions: how many alerts to raise, the risk bands, the review order and daily monitoring. It is built on public 2013 data, not for a live bank.

**Where in the project:** `README.md` section "Business problem"; `reports/risk_alert_queue_test.csv` (the test-window alert list, column `top_reasons`); `dashboard/powerbi_dashboard_guide.md` section "Page 5 - Alert operations (test window)".

### B2. Which KPIs did you track, and why those?

**Answer:** A KPI, or key performance indicator, is one number a manager watches. Two come straight from the labels: the fraud rate, 0.17% of all 284,807 transactions, and the labelled fraud value, 60,127.97 in an unstated currency. The rest judge the alerts on the test window, the last 7.7 hours, scored only once: 1.9 alerts per 1,000 transactions; recall by count of 78% (95% interval 69–85%), meaning 58 of 74 labelled frauds got an alert; recall by value of 69%, the share of labelled fraud value that got an alert; 50 genuine payments alerted; and 0.86 false alarms per labelled fraud alerted. I keep count and value apart because a few large frauds carry most of the money.

**Where in the project:** `reports/business_insights.md` section 5 "How should monitoring performance be measured?"; `dashboard/dax_measures.md` measures `Fraud Rate`, `Alerts per 1000 Scored` and `Genuine Payments per Alerted Fraud`; `reports/model_performance.md` section 8 "Test results (chronological split, scored once)".

**Follow-up:** *Why is accuracy not one of your KPIs?* Fraud is so rare that accuracy hides everything that matters. On the test window a system that never alerts is 99.87% accurate and alerts no fraud at all, while my model is 99.88%. That is why the dashboard has no accuracy card.

### B3. You say count risk and money risk are different problems. What do you mean?

**Answer:** Count risk asks where frauds happen most often; money risk asks where the labelled fraud value sits. Across all 284,807 rows they point in different directions. 37% of labelled frauds are for 1.00 or less, yet they carry only 0.2% of the fraud value. Payments above 100 carry 88% of it, and the largest 10% of frauds carry 62%. The amount band above 1,000 holds 1.8% of frauds but 22.0% of the value. So a team judged only on the number of frauds alerted could look good while missing the expensive ones. That is why I report recall, the share of labelled frauds that got an alert, both by count and by value.

**Where in the project:** `reports/eda_findings.md` section 2 "Amounts: count risk and money risk are different problems"; `sql/business_queries.sql` query `b05_count_risk_vs_money_risk`; `dashboard/powerbi_dashboard_guide.md` "Page 2 - Transaction analysis" (chart "Where the frauds are vs where the money is").

### B4. How do your High, Medium and Low risk bands work, and what action goes with each?

**Answer:** The risk score is a 0–1 number that only ranks transactions; it is not a probability. I cut it into bands on validation, the time period I used for choices, using scores only, no labels. High is the top 2 per 1,000 (score ≥ 0.0274) and goes to manual review: that is the alert. Medium is the next 8 per 1,000 (score ≥ 0.0016), a watch list, which is an assumed action. Low is the rest: no action, which is not the same as safe. On the test window, reported once, High held 108 transactions and 58 of 74 labelled frauds, a lift of 412x. Lift is the band's fraud rate divided by the test window's overall rate. Low still held 11 labelled frauds.

**Where in the project:** `reports/risk_analysis.md` sections 3 "Risk threshold configuration" and 5 "Risk bands"; `src/risk_analysis.py` functions `thresholds_from_validation` and `assign_bands`; `sql/risk_queries.sql` query `r01_risk_band_summary_test`.

**Follow-up:** *Why not act on the Medium band as well?* Because of the customer cost. On validation it held 450 genuine payments for 4 labelled frauds, and on test afterwards 357 for 5. Any action such as step-up authentication would hit all those genuine payments, so I kept Medium descriptive until that cost is measured.

### B5. How did you decide how many transactions to send for review?

**Answer:** I set the threshold by review capacity, not at the usual 0.5. The budget is 2 alerts per 1,000 transactions, an assumption about what a small team can handle. The score cut-off that fills it was found on validation, the period I used for choices. Then I asked whether a bigger budget was worth it. On validation, budgets of 1, 2, 5, 10 and 20 per 1,000 alerted 43, 45, 48, 49 and 50 of 57 labelled frauds: at most 3 extra per step. My rule raised the budget only for a step with more than 3 extra frauds, so I kept 2 per 1,000. One honest caveat: I fixed that rule after seeing the validation table, and the 5 per 1,000 step sits exactly on it.

**Where in the project:** `reports/business_insights.md` section 3 "What threshold is appropriate?"; `reports/risk_analysis.md` section 6 (validation table); `README.md` "Business recommendations", item 1.

### B6. What do the four outcomes of an alert decision mean for a bank?

**Answer:** Every scored transaction lands in one cell of a confusion matrix, a table of alert or no alert against labelled fraud or not. On the test window at 2 alerts per 1,000 there are four cells. 58 true positives are labelled frauds with an alert, which an analyst can stop if the review is in time. 16 false negatives are labelled frauds with no alert, worth 2,398.79: a likely loss, chargeback work and an unhappy customer. 50 false positives are genuine payments with an alert: analyst time, and a genuine customer may be called or blocked. 56,621 true negatives are genuine payments with no alert, where nothing happens. The data has no review costs, chargebacks or recoveries, so I put no money value on any cell.

**Where in the project:** `reports/model_performance.md` section 9 "What the four outcomes mean for a bank"; `reports/figures/05_confusion_matrix_test.png`; `dashboard/powerbi_dashboard_guide.md` "Page 4 - Model performance" (the confusion matrix).

**Follow-up:** *Could you cut the 50 false positives?* A stricter cut-off can. On validation, the best-F1 cut-off, a threshold that balances false alarms against missed frauds, gave 46 alerts instead of 113: 65 fewer false alarms for 2 fewer labelled frauds. I did not adopt it, because it was fitted on those same labels and is unstable. The levers that usually cut false alarms most, such as customer history and device data, are missing here.

### B7. How would you present these results to a non-technical manager?

**Answer:** I would give one takeaway per page and use plain counts. For example: "In the test window, about 2 in every 1,000 payments went to review. Of those 108 alerts, 58 were labelled fraud and 50 were genuine." Counts are easier to picture than ratios. I would always show the range: recall, the share of labelled frauds that got an alert, was 78%, but the 95% interval is 69–85%, because the test window held only 14 bursts, groups of frauds minutes apart. I avoid three traps: showing accuracy alone, calling an alert "fraud", and saying "money saved", because the values are gross labelled amounts in an unstated currency. I finish with what the dashboard cannot show, such as night-time results.

**Where in the project:** `dashboard/powerbi_dashboard_guide.md` sections "Presenting this dashboard (interview notes)" and "What the dashboard cannot show"; `README.md` "Key findings".

### B8. What design choices did you make in your Power BI dashboard so that it is not misread?

**Answer:** My main rule was to keep labels and predictions visibly apart. Orange (`#e76624`) means actual, labelled fraud and is used for nothing else. Blue is used only for the risk bands, which are predictions, and grey for genuine payments and context. On the executive page, the whole-file label cards and the test-window alert cards sit in two separate boxes, so nobody reads 108 alerts against 492 frauds. There is no accuracy card, the score column is titled "Risk score (ranking only, not a probability)", and the cards ignore clicks on charts, so their scope never changes silently. It is a Power BI project built in Power BI Desktop: I loaded the 16 tables and set up the relationships, the measures and page layouts were added by scripts, and all 76 rows of the CHECK table matched the finished report.

**Where in the project:** `dashboard/powerbi_dashboard_guide.md` "Step 8 - Theme" (colour meanings) and "Page 1 - Executive overview"; `dashboard/check_observed.csv`.

### B9. What is the difference between holding a payment and reviewing it after it goes through, and why do you never add the two figures?

**Answer:** Action A is a real-time hold: the alerted payment is stopped before it completes. Action B is a review after the payment: the money has gone, so the review can only stop later attempts in the same burst, which I define as frauds at most 10 minutes apart. On the test window at 2 alerts per 1,000, A reaches 69% of the labelled fraud value but also holds 50 genuine payments worth 33,934.15. B reaches 54% if the review ends instantly, 9% after 15 minutes and 0% after 60. I never add them: they are alternative actions on the same alerts, and 45 of the later attempts B reaches were themselves alerted, so A already counts them. Neither figure is money saved.

**Where in the project:** `reports/risk_analysis.md` section 6 "Exposure and potential loss (labelled values, gross)"; `src/risk_analysis.py` functions `scenarios` and `contained_after`; `dashboard/powerbi_dashboard_guide.md` "Page 3 - Financial risk analysis (test window)", line chart 4.

**Follow-up:** *How much would you trust the 9% at 15 minutes?* Not much. 79% of the drop between a 5- and a 15-minute review comes from one burst of 17 frauds, so it describes one attack's timing more than a rule. It also assumes the bank can link later attempts to the same attacker, and the data has no card ids.

### B10. When alerts arrive faster than the team can review them, in what order should they be reviewed?

**Answer:** I replayed the alerts as a queue, a waiting line, with assumed team speeds of 10, 15, 20 or 30 reviews per hour. I compared three orders: first come first served (FIFO), highest risk score first, and largest amount first. I chose on validation at 15 reviews per hour, with a pre-declared rule: another order replaces FIFO only if it finishes at least 3 more reviews of labelled frauds within 30 minutes and reaches no fewer attack bursts. Highest score first finished 44, against 13 for FIFO and 29 for largest amount, so it won. The trade-off is waiting time: low-score alerts can wait much longer. On validation the longest wait was 344 minutes, against 87 for FIFO.

**Where in the project:** `reports/risk_analysis.md` section 7 "Suspicious transactions: the alert queue"; `src/risk_analysis.py` functions `replay_queue` and `choose_policy`; `dashboard/powerbi_dashboard_guide.md` "Page 5 - Alert operations (test window)", chart "Fraud reviews finished within 30 minutes".

**Follow-up:** *How many reviews per hour would you staff for?* On validation, reviewing 95% of alerts within 30 minutes needed about 30 reviews per hour with highest score first, but only 20 with first come first served, because it never pushes an alert back. These speeds are assumptions, so I would replace them with measured analyst times.

### B11. Walk me through your Power BI dashboard, page by page.

**Answer:** It has five pages, and each starts with a header that states its scope. Page 1, Executive overview, shows the whole-file labels, 492 labelled frauds, and the test-window alerts, 108, in separate boxes. Page 2, Transaction analysis, compares where the frauds are with where the money is, by amount band, and shows segments from training rows only. Page 3, Financial risk, covers the test window: what the High, Medium and Low bands hold, and holding a payment versus reviewing it after it goes through. Page 4, Model performance, shows test metrics with intervals, the confusion matrix (alerts against labels) and the validation comparison that chose the model. Page 5, Alert operations, has the alert list, alerts per hour against the budget and the review-queue replay.

**Where in the project:** `dashboard/powerbi_dashboard_guide.md` "Step 9 - The pages"; `README.md` section "Power BI dashboard"; `dashboard/fraud_dashboard.pbip`.

**Follow-up:** *Why does Power BI read CSV files instead of the database?* The CSVs are a static, versioned snapshot that anyone can rebuild with one command, `python -m src.dashboard_export`. A production version would connect Power BI to a PostgreSQL database with scheduled refresh, meaning automatic reloads, but that PostgreSQL run is still pending.

### B12. How would you monitor the system day to day, before fraud labels arrive?

**Answer:** In a bank, labels arrive weeks later, so I monitor what I can count today. The main check is the alert rate. The budget says how many alerts to expect, and I put 99% Poisson limits around it: a range the count stays inside 99% of the time if nothing changed. I check per hour and for the whole window, because a slow, steady shift can hide inside wide hourly limits. On the test window the High band, the top 2 per 1,000 scores, raised 108 alerts against 113 expected, inside its range of 87–142, and 0 of 8 hours left their range. The Medium watch list held 362 transactions against 454 expected, outside its 400–510 range, so a bank would investigate. I also track the backlog and drift.

**Where in the project:** `reports/risk_analysis.md` section 9 "Monitoring"; `src/risk_analysis.py` function `alert_rate_control`; `sql/risk_queries.sql` query `r04_alerts_by_hour_test`.

### B13. How did you check for drift, and what did you find?

**Answer:** Drift means the inputs or scores change over time, so a model can quietly get worse. I measured it with PSI, the population stability index: one number for how far a distribution has moved, with bins frozen on validation. Score PSI from validation to test was 0.0119, above chance (0.0009) and above the shift inside the validation window (0.0034). But validation is daytime and test is evening, so I cannot separate time of day from real drift. For inputs I compared the same clock hours of day 1. Amount's change looked like a time-of-day pattern. V4's PSI against day 1 was 0.189 for validation and 0.249 for test, above the 0.1 credit-scoring rule of thumb. Two days only show the method; they cannot calibrate an alarm.

**Where in the project:** `reports/risk_analysis.md` section 9 "Monitoring" (score drift and the input drift table); `src/risk_analysis.py` functions `psi`, `score_bin_edges` and `drift_checks`.

### B14. What are your main business recommendations, and what evidence supports each?

**Answer:** I made seven; here are the five I would lead with. One: set the threshold by review capacity, 2 per 1,000, because on validation, the period I used for choices, bigger budgets added at most 3 labelled frauds per step. Two: review highest risk first when a backlog builds, 44 against 13 reviews of labelled frauds within 30 minutes on validation, and staff for speed: on test, an instant review reaches 54% of the labelled value, a 15-minute review 9%. Three: do not treat the Low band as safe; it held 11 labelled frauds on test. Four: cost the Medium band before acting on it; on validation it held 450 genuine payments for 4 labelled frauds. Five: monitor daily without labels, and never report accuracy alone.

**Where in the project:** `README.md` "Business recommendations"; `reports/business_insights.md` sections 1–5.

**Follow-up:** *Would you add a rule for large payments in the Low band?* Possibly, because large low-score frauds exist: the largest Low-band fraud was 2,125.87 on validation and 1,096.99 on test. But such a rule would also alert genuine large payments, so it must be evaluated on validation before use. I list it as a future improvement, not a result.

### B15. If the business could give you more data, what would you ask for, and why?

**Answer:** First, card or customer identifiers. Without them I cannot build behaviour features or link attempts to one attacker, so I approximated an attack as a burst of frauds at most 10 minutes apart. Second, the data that usually cuts false alarms most: customer history, device, merchant and allow-lists. Third, money facts: the currency, recoveries and chargebacks, so values stop being gross labelled amounts. Fourth, measured review costs and analyst speed, because my budget of 2 per 1,000 and the 15 reviews per hour are assumptions. Fifth, more days including nights: my test window is 7.7 evening hours with no night rows. Last, how frauds get confirmed, since alerts change which frauds get labelled.

**Where in the project:** `README.md` sections "Limitations" and "Future improvements"; `reports/risk_analysis.md` section 11 "Limitations of risk scoring here".

## 9. Difficult questions about this project

These are the hardest honest challenges an interviewer could raise. Every answer has the same shape: admit the weakness plainly, then say what I did about it in the project, then say what I would do next. Three words stay apart in every answer: a **labelled fraud** is the historical `Class = 1` label, an **alert** is a prediction sent to manual review, and the **risk score** is a 0–1 number that only ranks transactions.

### D1. Your features V1–V28 are anonymised PCA components. So what does V14 actually mean?

**Answer:** Honestly, I don't know, and nobody outside the publisher does. PCA (principal component analysis) mixes the original columns into new, uncorrelated numbers, and the publisher kept the original columns secret for confidentiality. What I can show is that V14 separates fraud best. On the 101,852 training rows I explored, its KS statistic, the biggest gap at any cut-off between the share of fraud values and the share of genuine values below it, is 0.85, and V14 is lower in fraud. So I never invent a business story for it, and my alert explanations name components, not reasons. Next, on data with readable columns, I would use features an analyst can act on.

**Where in the project:** `reports/eda_findings.md` §5 "Which features carry fraud signal? (training rows only)"; `dataset/README.md` "What this dataset CANNOT tell us"; `reports/risk_analysis.md` §8 "Why was a transaction alerted? (explanations)".

**Follow-up:** *Then how would you explain an alert to an analyst?* I show which components pushed the score up, using XGBoost's built-in TreeSHAP, a method that splits how far an alert's score sits above a typical transaction into a contribution per feature. On validation alerts, V14 had the largest average contribution size (4.14 on the model's internal scale, not a probability), then V4 (2.93). That tells an analyst what the model relied on, not why the payment is suspicious.

### D2. Why didn't you just delete the outliers? Isn't that normal data cleaning?

**Answer:** An outlier is a value far from most others. The usual IQR (interquartile range) rule flags values that sit well outside the middle half of the data, more than 1.5 times its width beyond it. In fraud data, unusual rows are often exactly the ones we want, so I measured the damage before deciding. Deleting every row that is an IQR outlier in any of the 29 model features would remove 138,473 rows (48.6%) and 477 of the 492 frauds (97.0%). So I kept every row, added flags such as `is_amount_outlier`, and used log(1 + Amount) to tame the skew. Next, I would ask the data owner what the 1,825 zero-amount rows are, because the dataset does not say.

**Where in the project:** `reports/data_quality_report.md` §4 "Outliers"; `src/data_cleaning.py` (`outlier_impact`, `flag_amount_outliers`).

### D3. This is two days of 2013 data from one European source. Would your model work on today's payments?

**Answer:** I can't claim it would. The publisher says the data covers two days in September 2013 from European cardholders, and fraud patterns change. My test window is even narrower: 7.7 evening hours of day 2, with no night rows. Within those limits I did two things. I used a chronological split, so the model is judged only on hours after the ones it trained on. And I checked drift with PSI, the population stability index, which measures how much a distribution has shifted. V4 already differs between day 1 and day 2 at the same clock hours (PSI 0.189 and 0.249, above the 0.1 rule of thumb). Next, I would test on recent data covering many days and nights.

**Where in the project:** `dataset/README.md` "What this dataset CANNOT tell us"; `reports/model_performance.md` §18 "Limitations"; `reports/risk_analysis.md` §9 "Monitoring".

### D4. There are no customer or card IDs in your data. How can that be a fraud system?

**Answer:** It is the biggest gap in the data, and it limits what I can claim. Without card IDs I cannot build behaviour features, such as a customer's usual spending, and I cannot link attempts to one attacker. Two payments from one card can even land in different splits. My workaround is the burst: labelled frauds at most 10 minutes apart, treated as one attack. That is an assumption, and my reports say so. Bursts drive my confidence intervals, and my review-after-payment figures hold only if a bank could link later attempts to the same attacker. Next, I would repeat the analysis on data with card and customer IDs.

**Where in the project:** `README.md` "Limitations"; `reports/risk_analysis.md` §2 "Words used"; `sql/fraud_analysis.sql` (`q15_fraud_burst_summary`).

### D5. Your EDA says night-time and amounts of exactly 1.00 look riskier. How do you know those patterns are not just chance?

**Answer:** I can't be certain, so I report them with caution. To limit chance, I took segments from common fraud-monitoring logic instead of hunting for the highest lift, a segment's fraud rate divided by the overall rate. Because frauds come in bursts, a verdict needs at least 5 frauds and a robust interval covering both a bootstrap that redraws whole hours and the textbook Wilson interval. Night, 00:00–05:59 on an assumed clock, passes: lift 3.0x, interval 1.5–5.1x. But the validation and test windows contain 0 night rows, so my model evaluation cannot check it. The exactly-1.00 pattern, a rate of 0.83% against 0.27% for amounts between 0 and 1, was noticed after the bands were fixed, so it stays a hypothesis. Next, I would re-check both on new days and nights.

**Where in the project:** `reports/eda_findings.md` (the "Uncertainty" note at the top, §2 "Amounts: count risk and money risk are different problems", §3 "Time: when does fraud happen?" and §4 "Which patterns deserve extra monitoring?"); `README.md` "Future improvements".

**Follow-up:** *Does the night pattern also hold on the training rows alone?* Yes. On training rows the night lift is 2.6x, with a robust interval of 1.5–4.2x. The random split's test part does contain night rows, and recall there was 91%, but its bursts straddle training and test, so that is weak evidence.

### D6. You say your Low risk band is "not safe". Why not, if it is low risk?

**Answer:** My three risk bands are score ranges cut on validation. High is the top 2 per 1,000 and gets an alert, Medium is the next 8 per 1,000 and is a watch list, and Low is everything else. Low means "not alerted", not "safe". On the test window, Low held 56,275 transactions and 11 labelled frauds worth 1,725.79, which is 22% of the test fraud value. The largest was 1,096.99, and the model scored it at about 0.0000. Low's lift, its fraud rate divided by the window's overall rate, was 0.15, so it is much calmer on average, but not empty. Next, I would evaluate a separate high-amount review rule for the Low band, choosing it on validation first.

**Where in the project:** `reports/risk_analysis.md` §5 "Risk bands"; `README.md` "Key findings" (point 5); `sql/risk_queries.sql` (`r03_risk_band_by_amount_band_test`).

### D7. About half of your alerts were genuine payments. Is that good?

**Answer:** It depends on what a review costs, and the data does not tell me that. On the test window, 108 alerts held 58 labelled frauds and 50 genuine payments. So precision, the share of alerts that were labelled fraud, was 54%, with a 95% interval of 38–66%. That is 0.86 false alarms per labelled fraud alerted, at a budget of only 2 alerts per 1,000 transactions. A stricter cut-off would cut false alarms but miss more frauds. On validation that option was fitted on the same labels and was unstable, so I kept the budget. Some "genuine" alerts may even be fraud that was never labelled. Next, I would add customer history, device and merchant data.

**Where in the project:** `reports/model_performance.md` §9 "What the four outcomes mean for a bank"; `reports/business_insights.md` §2 "How can false positives be reduced?"; `reports/risk_analysis.md` §10 "Reducing false positives"; `dashboard/powerbi_dashboard_guide.md` "Presenting this dashboard (interview notes)" (the 0.86).

### D8. Your test window has only 74 frauds in 14 bursts. Is that enough to trust a 78% recall?

**Answer:** It is thin, and I say so up front. Recall is the share of labelled frauds that got an alert: 58 of 74, or 78%. But frauds come in bursts, so those 74 are really 14 attacks of very different sizes. Their effective sample size, how many independent cases they are worth, is about 8. That is why I built intervals with a burst bootstrap: 2,000 resamples of whole bursts, not single rows. The 95% interval is wide, 69–85%, and with fewer than 20 bursts it is approximate and probably too narrow. Leaving out any one burst keeps recall between 77% and 80%. Next, I need more test days, so the result rests on many more attacks.

**Where in the project:** `reports/model_performance.md` §8 "Test results (chronological split, scored once)", including "Bursts in the test window"; `src/model_evaluation.py` (`BurstBootstrap`, `leave_one_burst_out_range`).

**Follow-up:** *Why not report the random split instead? It has 95 test frauds.* Because 90 of those 95 frauds belong to an attack that also has frauds in the training rows, so it mostly tests recognising attacks the model has already seen. Its 84% recall is an optimistic upper bound, and I show it only as a comparison.

### D9. Why didn't you use deep learning, or engineer more features?

**Answer:** I did not try deep learning, so I can't claim it would be worse. My reason was what I could measure. I compared models on validation by PR-AUC, the area under the precision–recall curve: a 0–1 summary of how precise the alerts stay as more frauds are caught, across all thresholds. Validation had only 57 frauds in 13 bursts. At the review budget, my three model families alerted 44, 45 and 46 of them, with no clear difference. A neural network would be hard to judge fairly on so few frauds. For extra features, I tested adding hour of day to a logistic regression, on training rows only: PR-AUC changed by +0.005 (interval −0.003 to +0.014), no clear difference. Next, with card-level data, I would add behaviour features first.

**Where in the project:** `reports/model_performance.md` §6 "How the model was chosen" and §12 "Does the hour of day help? (experiment)"; `src/fraud_detection.py` (`choose_family`, `time_of_day_experiment`).

### D10. Tell me about a mistake that was found in your own work.

**Answer:** The biggest came from the second review round, where AI review agents re-checked the fixes. A draft of my testing report said all 80 DAX measures matched their pandas twins. But nine look-up measures are BLANK, Power BI's empty value, in all 27 filter states, because none selects a single row of their table. So they had only been compared as BLANK equals BLANK, and four never on a real value. Now the check also selects every row of those tables, 1,416 more comparisons, and fails if a measure is only compared as BLANK. The web-app review found two honesty slips: a caption called never alerting "the most accurate", and the Low band's lift of 0.15 showed as "0x". Next, I would ask for an independent review earlier.

**Where in the project:** `reports/testing_report.md` §13 "Independent review of this phase" (second round) and §14 "Addendum: the web app"; `scripts/powerbi/check_measures.py`.

**Follow-up:** *Did any of these fixes change a result?* No. The testing report states that none of the Phase 8 review fixes changed a model, risk or dashboard number, and after the fixes the measure check ran live again with 5,888 of 5,888 comparisons matching. The web-app slips were display wording; they are fixed, and each code fix has a test.

### D11. Your test precision, 54%, is higher than on validation, 40%. Isn't it suspicious when test beats validation?

**Answer:** It is a fair challenge: models usually do a little worse on new data than on the data used to choose them. Precision, the share of alerts that were labelled fraud, rises with the fraud rate, and the two windows differ: 0.130% on test against 0.100% on validation. Measures that do not depend on the fraud rate tell a steadier story. Recall, the share of labelled frauds alerted, was 79% on validation and 78% on test. ROC-AUC, the chance that a random fraud outscores a random genuine payment, fell slightly, from 0.982 to 0.975. Nothing was chosen on test: the threshold was frozen on validation, and test was scored once. Next, I would compare more windows, because two short ones cannot show how much of the gap is noise.

**Where in the project:** `reports/model_performance.md` §8 (the scope note: validation and test differ in time of day and fraud rate) and §11 ("PR-AUC and precision rise with the fraud rate"); `reports/model_results.json` → `time_split.validation_operating_points.budget_2` and `time_split.test.operating_points.budget_2`.

### D12. In money terms, what is your model worth?

**Answer:** I can't give a "money saved" figure, and I don't. The amounts are labelled, gross values: the currency is not stated, and recoveries and chargebacks are unknown. What I can say is narrower. On the test window, alerted payments carried 69% of the 7,727.67 labelled fraud value. But only a real-time hold, stopping the payment before it completes, could reach that, and it would also hold 50 genuine payments worth 33,934.15. If review happens after payment, only later attempts in the same burst can be stopped, and only if the bank can link them: 54% of the value with an instant review, 9% after 15 minutes. Those are two different actions, so I never add them. Next, I would need review costs and recovery data.

**Where in the project:** `reports/risk_analysis.md` §6 "Exposure and potential loss (labelled values, gross)"; `reports/business_insights.md` "What these insights cannot claim"; `reports/model_performance.md` §9 (break-even view).

**Follow-up:** *Can you at least give a break-even point?* Only a conditional one, on validation. Raising the budget from 2 to 5 per 1,000 adds 4.41 of labelled fraud value per extra alert if alerted payments are held, so it pays off only if one review costs less than that and a reviewed fraud is fully prevented. That step rests on just 3 extra frauds, so I treat it as an illustration, not a decision.

### D13. Your queue result on test, 54 fraud reviews against 0, looks too good. What is going on?

**Answer:** It is flattered, and I point that out myself. The queue replay simulates a team that finishes a fixed number of reviews per hour, 15 in the main case. I chose the order on validation: highest risk score first finished 44 fraud reviews within 30 minutes, against 13 for first come, first served (FIFO). On test it was 54 against 0. But the test replay runs straight after validation, so 17 validation alerts were already waiting, and that backlog is a large part of FIFO's 0. The cost is real too: on test, the longest wait was 457 minutes with highest score first, against 139 with FIFO. At 20 reviews per hour on test, both orders reach 58. Next, I would replay with a real team's measured capacity.

**Where in the project:** `reports/risk_analysis.md` §7 "Suspicious transactions: the alert queue"; `src/risk_analysis.py` (`replay_queue`, `choose_policy`); `tests/test_risk_analysis.py` (`test_queue_study_replays_test_straight_after_validation`).

### D14. How much of this did you build yourself, and how much did the AI assistant do?

**Answer:** *(This matches the project's recorded history. Change any sentence that is not exactly true for you, and say the last one only once it is true.)* I built it with an AI coding assistant, Claude Code, and I say that plainly. The assistant wrote most of the Python, SQL and tests from my phase-by-phase brief. I directed each phase, made the choices it put to me, such as continuing on SQLite when the PostgreSQL installer would not download, and ran and checked the results. In Power BI Desktop I loaded the 16 tables and set up the relationships; the 80 DAX measures and the page layouts were added by scripts, and I checked every page against the CHECK table: 76 of 76 rows match. I have studied every part, so I can explain it.

**Where in the project:** `dashboard/powerbi_dashboard_guide.md` (steps 1–5: tables and relationships; "Step 10 - CHECK table (fill in the last column)"); `scripts/powerbi/README.md` (the scripts that write the report pages and check the measures); `dashboard/check_observed.csv`.

**Follow-up:** *Pick one function and explain it to me.* Choose one you can really walk through, for example `demo_rows` in `src/predict.py`: it takes test-window rows without duplicate copies, picks half labelled frauds and half genuine payments at random with the fixed seed 42, and sorts them by time. If I can't explain a part, I say so, then show what it outputs and which test checks it, instead of guessing.

### D15. If a bank put this into production tomorrow, what would break?

**Answer:** Several things, which is why I don't claim production use. It was tested on one Windows machine, and the web app runs only on localhost. Scoring works on CSV files in batches, not in real time. With no card IDs, a real system could not link attempts or build behaviour features. The model learned from about 33 hours of 2013 data, so drift, a change in the data over time, is likely, and labels arrive weeks later. There are feedback loops too: alerts change which frauds get confirmed. Next, I would add continuous integration (tests on every code push), scheduled drift monitoring, the PostgreSQL run and a retraining plan.

**Where in the project:** `README.md` "Limitations" and "Future improvements"; `reports/risk_analysis.md` §11 "Limitations of risk scoring here"; `app/.streamlit/config.toml`.

## 10. Explaining business impact without exaggerating

### (a) The principle

An impact statement is honest only if the listener can tell what was counted, out of what, and on which rows. In this project that means saying "labelled frauds in the chronological test window", with the denominator, the interval and the limits said out loud. A smaller number I can defend is worth more in an interview than a bigger one I have to take back.

### (b) Don't say, say instead

| Don't say | Say instead | Why |
|---|---|---|
| "My model detects 78% of fraud." | "In the chronological test window (56,745 transactions, 74 labelled frauds in 14 bursts), at a budget of 2 alerts per 1,000, 58 of the 74 labelled frauds got an alert: recall 78%, 95% interval 69–85%." | It is one 7.7-hour evening window resting on 14 bursts, not a general detection rate. |
| "The model is 99.88% accurate." | "Accuracy is the wrong measure here: never alerting is 99.87% accurate on the same test rows and catches 0 frauds. I report recall, precision and PR-AUC at a fixed review budget." | With 0.13% fraud in the test window, accuracy barely changes even when every fraud is missed. |
| "It caught 108 frauds." | "It raised 108 alerts: 58 were labelled frauds and 50 were genuine payments." | An alert is a prediction sent to review, not confirmed fraud. |
| "It saved 69% of fraud losses." | "Alerted payments carried 69% of the 7,727.67 labelled test fraud value. Only a real-time hold could reach it, and that would also hold 50 genuine payments." | Values are gross, the currency is unknown and recoveries are unknown; a hold is an upper bound. |
| "Transaction 249168 has a 99.98% probability of fraud." | "Transaction 249168 has a risk score of 0.9998, so it sits near the top of the review queue." | The score was never calibrated; it only ranks. |
| "Expected loss = risk score × amount, added up." | "Within the alerts, larger amounts can be reviewed first. The score itself is never multiplied by an amount or added up." | An uncalibrated score has no scale to multiply. |
| "Hold plus review reaches 69% + 54% of the fraud value." | "A real-time hold reaches at most 69%. A review after payment reaches 54% with an instant review and 9% after 15 minutes. They are alternatives." | They are two actions on the same frauds, so adding them counts the same money twice. |
| "The High band catches almost all fraud: it is 412 times riskier." | "On test the High band held 0.2% of transactions and 58 of 74 labelled frauds. Its fraud rate was about 412 times the window's average (95% interval 323.6–529.9)." | Lift is a ratio of rates, and 16 labelled frauds were still missed. |
| "Low-risk payments are safe." | "The Low band is not alerted. On test it held 11 labelled frauds, the largest 1,096.99." | Not alerted is not the same as safe. |
| "I tuned the threshold to get the best test result." | "0.0274 is the risk score that sends 2 of every 1,000 validation transactions to review. Test was scored once, afterwards." | Validation chooses; test only reports. |
| "Recall is 84% and PR-AUC is 0.856." | "On the chronological test, recall is 78% and PR-AUC 0.793 (0.687–0.855). The random split's 84% is an optimistic upper bound." | 90 of the random split's 95 test frauds share an attack with training frauds. |
| "Highest-risk-first finished 54 fraud reviews against 0 for FIFO." | "On validation, where it was chosen, it finished 44 against 13 at 15 reviews per hour. The test's 54 against 0 is inflated by 17 carried-over validation alerts." | The test replay starts with a backlog. |
| "It runs in real time, is deployed and was tested on PostgreSQL." | "It scores CSV files and runs in a Streamlit app on localhost. The SQL is verified on SQLite; the PostgreSQL run is pending." | None of those claims is true: there is no real-time system or deployment, and PostgreSQL was never run. |

### (c) A 5-step template for any impact statement

1. **Scope:** which rows, which time, and were they used to choose or only to report?
2. **Number with its denominator:** "58 of 74", never "78%" on its own.
3. **Comparison or baseline:** against never alerting or a simple rule.
4. **Uncertainty:** the interval, and what it rests on.
5. **What it does not show:** the limits, said before the interviewer asks.

**Worked example:**

| Step | What I say |
|---|---|
| 1. Scope | "In the chronological test window, 56,745 transactions over the last 7.7 hours of day 2, scored once after every choice was made on validation," |
| 2. Number with its denominator | "at a review budget of 2 alerts per 1,000, the model raised 108 alerts, and 58 of the 74 labelled frauds were among them." |
| 3. Comparison or baseline | "A simple amount rule alerted on 135 per 1,000 transactions and caught 27 of the 74." |
| 4. Uncertainty | "Recall is 78%, with a 95% interval of 69–85%. It rests on only 14 fraud bursts, so even that interval is approximate." |
| 5. What it does not show | "50 of the 108 alerts were genuine payments. This does not show money saved, night-time results or how the model would do on today's payments." |

### (d) Common mix-ups to avoid

1. **Saying the 0.0274 threshold was chosen because of the test results.** The wrong version: "I picked 0.0274 because it gave 108 alerts, caught 58 of 74 frauds and alerted only 50 genuine payments." The truth: 0.0274 was chosen on VALIDATION, as the risk score that sends 2 of every 1,000 validation transactions to review. On validation that meant 113 alerts and 45 of 57 validation frauds. The test numbers were seen only afterwards, when the test window was scored once. Check it in `reports/model_performance.md` §10 "Threshold choice and its stability"; the 113 alerts and 45 frauds are in the §9 break-even table (budget 2).
2. **Quoting "2 of 4 frauds" from the demo as the result.** `python -m src.predict --demo` scores 8 rows: 4 labelled frauds and 4 genuine payments, drawn at random from the test window with the project's fixed seed (42). Half of those rows are fraud, against 0.13% in the real window, so fraud is heavily over-represented. The demo's outcome (2 frauds in High, 2 in Medium, the 4 genuine payments in Low) only shows that scoring works; read `demo_rows` in `src/predict.py`. The result to quote is 58 of 74 labelled frauds alerted on the whole test window.
3. **Treating the risk score as a probability.** Do not say a payment at the 0.0274 threshold has "a 2.7% chance of fraud". The score was not calibrated: in the lowest test score band, the average score was about 4.8 times lower than the actual fraud rate. Say "ranks", never "chance".
4. **Calling an alert "fraud".** "108 frauds flagged" is wrong. Say "108 alerts, 58 of them labelled fraud and 50 genuine payments". An alert only means the payment goes to manual review.
5. **Adding the hold and review exposures.** The 69% (real-time hold) and the 54% (review after payment, instant) are alternative actions on the same labelled frauds. Adding them counts the same money twice. Quote one, name the action, and say which it is.
6. **Quoting accuracy as the result.** The model's 99.88% accuracy sounds impressive, but never alerting scores 99.87% on the same test rows and catches 0 frauds. Quote recall and precision at the review budget instead.
7. **Quoting random-split numbers as the main result.** Recall 84% and PR-AUC 0.856 come from the random split, where 90 of 95 test frauds share an attack with training frauds. They are an optimistic upper bound. The main result is the chronological test: 78% recall and PR-AUC 0.793.
8. **Mixing validation, test and whole-file numbers.** "113 alerts caught 58 frauds" mixes validation (113 alerts) with test (58 caught). "58 of 492 frauds" mixes the test window with the whole file; the model scored only validation and test rows out of sample. Every number keeps its own scope: validation 45 of 57, test 58 of 74, whole file 492 labelled frauds.

### (e) CV / LinkedIn impact line

> Built a fraud analytics project on 284,807 public card transactions (Python, SQL, XGBoost, Power BI). On a chronological test window, at 2 alerts per 1,000 transactions, the model's alerts included 58 of 74 labelled frauds (recall 78%, 95% interval 69–85%), with 50 genuine payments alerted. 400 automated tests, including 27 leakage checks.

If an interviewer asks how it was built, answer as in D14: I built it with an AI coding assistant, and I explain what I decided, ran and checked myself.
