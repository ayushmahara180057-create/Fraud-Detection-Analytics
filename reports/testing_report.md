# Testing and quality control (Phase 8)

Written by hand on 2026-12-29 from the runs described below; every number is copied from the output of a run made that
day. Nothing here is a model or business result. Those are in the phase reports, and this report only checks that the
code producing them runs, is tested and can be reproduced.

## 1. Summary

- **The 10 pipeline commands of the README and all 6 notebooks ran without an error in a fresh clone** of the
  published commit, exit code 0 for each (section 4). The test, lint and prediction commands ran in the project folder
  (sections 6, 7 and 9).
- **Reproducible:** the 19 compared data files are byte-identical. These are the cleaned data, the model predictions,
  the risk cut-offs and the 16 dashboard tables. The database tables have identical contents. The other differences are
  timestamps, run times, and floating-point noise in two random-forest candidates that were not chosen. Their saved
  scores differ by at most 4.4e-16, and the numbers derived from them by a relative 4.5e-16 or less. See section 5.
- **373 unit tests pass**, with no warnings and **82% line coverage** of `src/` and `scripts/`. 27 of them are
  aimed at data leakage (section 8).
- **Lint:** `ruff` found 27 issues, all of them unused imports, unused variables or empty f-strings. All 27 are fixed.
  It found no undefined names, missing modules or syntax errors.
- **New in this phase:** `src/predict.py` is a command-line scorer that uses the saved model and the Phase 6 risk bands,
  with 8 tests. The Power BI build and check tools moved into the project as `scripts/powerbi/`, with 8 tests that run
  without Power BI.
- **Independent review:** separate AI review agents found 23 issues. The 20 that were confirmed or plausible are fixed.
  A second round on the fixes found 8 more, all of them fixed. The main one: 9 dashboard measures had only been
  compared as blank. They are now compared on real values, and all 5,888 engine comparisons match. None of the fixes
  changed a result (section 13).
- **Not tested (by choice, see section 12):**
  - the SQL layer on PostgreSQL (it is verified on SQLite);
  - installing the packages into a brand-new virtual environment (the lock file was compared with the installed
    packages instead).

## 2. Environment

| Item | Version |
|---|---|
| Operating system | Windows 11 Pro (10.0.22621) |
| Python | 3.14.7 (virtual environment outside OneDrive) |
| Key packages | pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, xgboost 3.5.0, imbalanced-learn 0.14.2, SQLAlchemy 2.1.10, matplotlib 3.11.2, seaborn 0.13.2, nbconvert 7.18.0 |
| Test tools | pytest 9.2.0, pytest-cov 7.1.0, ruff 0.17.8, jsonschema 4.26.0 (listed in `requirements-dev.txt`) |
| Database | SQLite (the project default) |
| Power BI | Power BI Desktop (Microsoft Store), used only by the `scripts/powerbi` engine checks |

## 3. The brief's checklist and where the evidence is

| Brief item (section 13) | Result | Evidence |
|---|---|---|
| Check that every Python script runs | ✅ the 10 pipeline commands and 6 notebooks exit with 0 in a fresh clone; the test, lint, prediction and Power BI scripts ran in the project folder; ⬜ `setup_database.py` not run (PostgreSQL) | sections 4, 9, 10 and 12 |
| Fix import errors | ✅ none were broken; 27 lint findings fixed | section 6 |
| Test data preprocessing | ✅ 50 cleaning tests, 6 feature tests, 12 loader tests | section 7 |
| Test prediction functionality | ✅ `src/predict.py` with 8 tests, plus the prediction function's own tests | section 9 |
| Check for data leakage | ✅ 27 tests named in section 8 | section 8 |
| Validate calculations | ✅ SQL vs pandas, Power BI vs pandas, model explanations vs the model | section 10 |
| Verify SQL queries | ✅ on SQLite; ⬜ PostgreSQL not run (user's choice) | sections 10 and 12 |
| Check that generated files are correctly saved | ✅ every pipeline output rebuilt in a fresh clone and compared | section 5 |
| Add basic unit tests | ✅ 373 tests, 82% coverage | sections 7 and 11 |
| Provide reproducible setup instructions | ✅ README setup and `requirements-lock.txt` (113/113 packages match); ⬜ fresh install not run | sections 5 and 12 |
| No fake code, placeholder functions or unfinished modules | ✅ search found none | section 6 |

## 4. Every script runs: the fresh-clone run

**What was done:**

1. The local repository at commit `ab6ee81` was cloned into an empty folder. That is the commit pushed to GitHub as
   `main`.
2. Today's lint fixes were applied to the clone.
3. The dataset file was copied in. It was not downloaded again: `download_dataset.py` verified the copy.
4. Every pipeline command from the README's run section at that commit was run in order, followed by every notebook through
   `jupyter nbconvert --execute`.

The clone held only committed files, so all outputs (data, model, reports, dashboard tables) were rebuilt from scratch.

| Step | Command | Exit code | Seconds |
|---|---|---|---|
| 1 | `python scripts/check_environment.py` | 0 | 3 |
| 2 | `python scripts/download_dataset.py` (verify the file) | 0 | 6 |
| 3 | `python -m src.data_cleaning` | 0 | 31 |
| 4 | `python -m src.eda` | 0 | 76 |
| 5 | `python -m src.database all` (before predictions exist) | 0 | 34 |
| 6 | `python -m src.fraud_detection` | 0 | 996 |
| 7 | `python -m src.model_report` | 0 | 12 |
| 8 | `python -m src.risk_analysis` | 0 | 40 |
| 9 | `python -m src.database all` (with predictions) | 0 | 40 |
| 10 | `python -m src.dashboard_export` | 0 | 19 |
| 11 | notebook `01_data_exploration` | 0 | 14 |
| 12 | notebook `02_data_cleaning` | 0 | 46 |
| 13 | notebook `03_exploratory_analysis` | 0 | 118 |
| 14 | notebook `04_fraud_detection` | 0 | 13 |
| 15 | notebook `05_model_evaluation` | 0 | 12 |
| 16 | notebook `06_risk_analysis` | 0 | 11 |

Total: about 25 minutes, two thirds of it model training (step 6). Training took 16.6 minutes here. That fits the
README's estimate ("about 15-20 minutes" at that commit; "13–17 min" in *How to run* now).

Not run in the clone:

- the setup commands: the package install, the dataset download and the Jupyter kernel registration. The clone used
  the existing environment (section 12).
- `scripts/setup_database.py`, which sets up PostgreSQL (section 12);
- the tests, lint and coverage commands, which ran in the project folder (sections 6, 7 and 11);
- the Phase 8 additions `src/predict.py` (section 9) and `scripts/powerbi/` (section 10), which ran in the project
  folder because they were not committed yet.

## 5. Generated files are saved correctly and can be reproduced

The clone's rebuilt outputs were compared with the project's own files:

- **19 data files are byte-identical:**
  - `data/processed/transactions_clean.csv`;
  - `data/processed/model_predictions.csv`;
  - `data/processed/risk_thresholds.csv`;
  - all 16 `dashboard/exports/*.csv`.

  The same data, the same fixed random seeds and the same package versions give the same rows, the same scores of the
  deployed model and the same cut-offs.
- **The SQLite database** (`data/processed/fraud_analytics.db`): the file's bytes differ, because SQLite lays out its
  pages differently each time. All 6 tables were compared row by row, and so were the schema objects (tables, views
  and indexes). Both are identical.
- **Saved candidate scores** (`data/processed/model_scores.npz`, which `src.model_report` reads): 4 of its 36 arrays
  differ by at most 4.4e-16. They are the validation scores of the random-forest candidates `rf_leaf5` and `rf_depth12`
  on both splits. The deployed XGBoost model's scores are identical.
- **Saved model** (`models/fraud_model.pkl`): only its `created_utc` field differs.
- **7 tracked files changed, none in a reported number:**

| File | What differed | Why |
|---|---|---|
| `models/fraud_model_metadata.json` | `created_utc` | the time the model was saved |
| `reports/business_insights.md`, `reports/risk_analysis.md` | the date line | generated on a different day |
| `reports/risk_results.json` | `runtime_seconds` | run time |
| `reports/model_performance.md`, `reports/model_results.json` | the date line and training seconds. In `model_results.json` also 6 numbers of the `rf_depth12` candidate differ by a relative 4.5e-16 or less, in the 15th–16th significant digit (e.g. PR-AUC 0.7630040555108621 vs 0.7630040555108618) | date, timing, and floating-point rounding in a random-forest candidate. That model was **not** chosen. The deployed XGBoost model, its threshold and every number shown in the reports are unchanged |
| `dashboard/check_values.csv` | line endings only | same content |

**Lock file:** all 113 packages pinned in `requirements-lock.txt` match the installed versions. The environment also
has 4 extra packages, all installed with the user's approval:

- `pytest-cov` and its dependency `coverage`;
- `ruff`;
- `pypdfium2` (used once to read the exported dashboard PDF).

`pytest-cov` and `ruff` are listed in `requirements-dev.txt` (`coverage` comes with `pytest-cov`). None of the four is
needed to run the analysis.

## 6. Import errors, lint and unfinished code

`ruff check --select F,E9 src scripts tests notebooks` checks for real errors: undefined or unused names, missing
imports and syntax errors.

- **Before:** 27 findings.
  - unused imports in 5 notebooks and 4 Python files (2 modules, 2 test files);
  - unused variables in `src/model_report.py` and `src/risk_report.py`;
  - f-strings with nothing to fill.

  None of them changed a result: they were leftovers.
- **After:** `All checks passed!`
- There were never any undefined names, broken imports or syntax errors. Every pipeline module was also run by the
  fresh-clone run (section 4). `src/predict.py` and `scripts/powerbi/` ran in the project folder, and
  `scripts/setup_database.py` has not been run (section 12).

**Unfinished code:** searching `src/`, `scripts/` and `tests/` for `TODO`, `FIXME`, `NotImplementedError` and empty
function bodies found none. The one bare `pass` (`scripts/check_environment.py`) is intended: if the Power BI version
check fails, the script reports "NOT found".

## 7. Unit tests

`python -m pytest -q` collects **373 tests**:

| Test file | Tests | What it covers |
|---|---|---|
| `test_data_loader.py` | 12 | loading, data types, schema checks, round trip of the processed file |
| `test_download_dataset.py` | 12 | file verification (header, columns, row counts, bad rows, MD5, byte-order mark) |
| `test_data_cleaning.py` | 50 | quality checks, duplicates, outlier flags, both splits, leakage-safe scaling, real-data pins |
| `test_feature_engineering.py` | 6 | feature list, preprocessing fitted on given rows only |
| `test_eda.py` | 64 | EDA statistics, the modelling view, charts and the findings report |
| `test_database.py` | 76 | schema, loading, reconciliation, load safety, every query vs pandas |
| `test_fraud_detection.py` | 25 | model training, threshold choice, saved model, prediction function |
| `test_model_evaluation.py` | 21 | metrics vs scikit-learn, budget thresholds, burst bootstrap intervals, reliability |
| `test_risk_analysis.py` | 25 | bands, exposure, queue replay, explanations, monitoring |
| `test_risk_sql.py` | 19 | prediction loading, `v_risk_scored`, every risk query vs pandas |
| `test_dashboard.py` | 47 | export tables, DAX measure twins, CHECK table, guide text |
| `test_predict.py` | 8 | the new prediction command (section 9) |
| `test_powerbi_scripts.py` | 8 | the Power BI tools without Power BI (section 10) |
| **Total** | **373** | |

**Result:** 373 passed in 311.44 s with no warnings and nothing skipped. This was the final coverage run on
2026-12-29, after both review rounds.

- An earlier run (367 tests) gave 1 warning: an SQLite connection left open by the helper behind one real-database
  test. The helper now closes its connection.
- Tests marked "real data" use the real dataset and saved model. They are skipped, not failed, on a machine where those
  files do not exist yet.

## 8. Data leakage

Leakage means information the model could not have at prediction time reaches training or the choice of a threshold.
These tests guard against it:

| Risk | Tests |
|---|---|
| A duplicate row in both training and test data | `test_data_cleaning.py`: `test_look_alike_rows_always_share_a_split`, `test_groups_shared_between_splits_detects_a_leak`, `test_split_labels_every_row_and_excludes_extra_copies`, `test_real_data_main_split_is_pinned_and_leak_free`, `test_time_split_look_alikes_are_counted` |
| Future rows used to predict the past | `test_time_split_is_chronological`, `test_real_data_time_split_is_pinned` |
| Scaling learnt from validation/test rows | `test_preprocessor_learns_from_training_rows_only`, `test_feature_engineering.py`: `test_preprocessor_learns_only_from_the_rows_it_is_fitted_on` |
| `Time` or the label used as a feature | `test_base_features_exclude_time_and_label` |
| EDA "signal" computed on test rows | `test_eda.py`: `test_modelling_sample_is_train_in_both_splits`, `test_modelling_view_uses_only_rows_trained_on_in_both_splits` |
| SMOTE (synthetic frauds) applied to evaluation rows | `test_fraud_detection.py`: `test_smote_runs_only_while_fitting` |
| The unsupervised model seeing labels | `test_isolation_forest_never_sees_labels` |
| Class weights or models fitted on other rows | `test_xgboost_weighting_is_computed_from_the_training_rows_given`, `test_every_model_is_fitted_on_its_training_rows_only` |
| Test rows influencing any choice | `test_test_rows_influence_nothing` (Phase 5), `test_risk_analysis.py`: `test_test_rows_change_nothing_that_is_chosen` (Phase 6) |
| The label used when scoring | `test_prediction_function_ignores_the_label_and_validates_input`, `test_predict.py`: `test_the_actual_label_is_never_used` |
| Risk cut-offs or the queue policy chosen on test | `test_cut_offs_fill_their_budget_on_validation_scores`, `test_the_policy_is_chosen_on_validation_even_when_test_favours_another`, `test_threshold_table_is_validation_only_and_in_range`, `test_queue_study_replays_test_straight_after_validation` |
| Risk SQL mixing models, splits or parts | `test_risk_sql.py`: `test_every_risk_query_reports_test_rows_of_the_saved_model_only` |
| Prediction bands from another model run | `test_predict.py`: `test_scores_equal_the_model_and_bands_follow_the_validation_cut_offs`, `test_cut_offs_from_another_run_are_refused` |

That is 27 test functions. Further tests check that the splits are correct in general (sizes, stratification,
reproducibility: the other `test_split_*` tests in `test_data_cleaning.py`).

The tests do not cover leakage that the dataset could already contain. The V1–V28 components were made by the data
provider, and the data has no card or customer identifiers, so two transactions of one card can still fall into
different splits. Where this is stated:

- that the components were computed by the provider: the Phase 2 and Phase 5 reports;
- that there are no identifiers: `dataset/README.md` and the limitations in `reports/risk_analysis.md`.

## 9. Prediction

**New command:** `python -m src.predict`

- `python -m src.predict --input X.csv --output Y.csv` scores any CSV with the columns V1–V28 and Amount. It writes:
  - the model's **risk score** (a ranking, not a probability);
  - the alert decision at the saved threshold (`predicted_fraud`);
  - the **risk band** (High / Medium / Low), using the Phase 6 cut-offs chosen on validation.
- It refuses:
  - to write over its input (also through a hard link);
  - a CSV with missing columns;
  - cut-offs that belong to a different model run;
  - an empty `--input`;
  - `--output` together with `--demo`.
- File problems are reported as one "Error:" line with exit code 1. Examples: a locked output file, or a folder given
  as a file.
- Its message says that an alert is a prediction to review, not confirmed fraud.
- A custom `--threshold` moves the alerts only. The bands stay where validation put them.
- `python -m src.predict --demo` scores 8 rows of the test window: 4 labelled frauds and 4 legitimate rows, picked at
  random with the project's seed (42).
  - The historical label is shown in a separate column named `actual_label_evaluation_only`.
  - Run on 2026-12-29: 2 of the 4 frauds were placed in High (alerted) and 2 in Medium. The 4 legitimate rows were
    placed in Low.
  - The banner prints the real figure next to it: on the whole test window the High band held 108 transactions, 58 of
    the 74 labelled frauds and 50 genuine payments.
  - Frauds are heavily over-represented in the demo, so it is **not** a performance figure.

**Tests (8, all pass):**

- the scores equal the saved model's scores, High equals `predicted_fraud`, and the bands follow the validation
  cut-offs;
- changing the label column changes nothing;
- a custom threshold moves alerts but not bands. It is tried both at 0 and at 0.5, which is above the High cut-off;
- cut-offs from another run are refused;
- the CLI writes a CSV and reports a missing column;
- the CLI refuses unclear requests, reports file problems as "Error:", and never writes over its input through a hard
  link;
- the demo is labelled as an illustration and prints the whole-window figure. The test counts the labels in the label
  column, so it would fail if the demo showed only frauds;
- the whole-window figure is read from the saved risk results of the same model only.

`test_fraud_detection.py` also checks the prediction function underneath:

- it ignores the label;
- it rejects missing columns, missing or infinite values, negative amounts, text in a number column and a threshold
  outside 0–1.

## 10. Calculations and SQL

- **SQL:** 29 queries.
  - 16 fraud-analysis queries and 8 business queries (Phase 4), plus 5 risk queries (Phase 6).
  - Each query's result is compared with an independent pandas calculation on the same data
    (`test_every_query_matches_an_independent_pandas_result`, `test_every_query_has_an_independent_check`, and the
    risk-query tests in `test_risk_sql.py`). These comparisons include scores exactly on a cut-off.
  - The real database is checked row by row against the Python bands
    (`test_real_database_bands_match_python_row_by_row`).
  - Loading refuses to report from a database that no longer matches its source data.
- **Model and risk numbers:**
  - `src.model_report` rebuilds the Phase 5 report from saved scores. A test checks that the rebuilt report is identical
    to the one the training run wrote, and that scores saved for other rows are refused.
  - Phase 6 explanations are checked against the model itself: the explained margins match the model's own to 4.4e-04
    and give back each alert's stored score to 3.8e-07 (`reports/risk_analysis.md`).
- **Power BI dashboard:** checked against the same pandas calculations, in three ways (the tools are in
  `scripts/powerbi/`):

| Check | Needs Power BI | Result on 2026-12-29 |
|---|---|---|
| `check_report.py`: every CHECK row queried the way its saved visual queries it | open | **76/76** match (41 of them also read on screen); re-run after the review fixes: 76/76 |
| `check_measures.py`: every measure in Power BI's engine vs its pandas twin | open | First run: CHECK rows **76/76** in both filter variants (152/152 evaluations), filter grid **4,320/4,320** (27 states × 80 measures × 2 variants). After the second review it also selects every row of the look-up tables: **5,888/5,888** comparisons match (152 CHECK + 4,320 grid + 1,416 look-up rows), and all **80/80** measures are compared on at least one non-blank value (4,022 non-blank comparisons) |
| `validate_report_pages.py`: page and visual files vs Microsoft's published schemas | no | **68/68** files valid |
| `build_report_pages.py plan`: rebuild every page | no | reproduces the committed pages **byte for byte** (59 visuals) |

What the CHECK rows cover:

- The 76 CHECK rows sit in 39 of the 59 visuals, and they cover every KPI card and chart with numbers except one: the
  hourly line chart on the Executive overview page.
- The other 20 visuals are:
  - 11 text boxes;
  - 3 slicers;
  - 2 cards that show a sentence;
  - 3 tables, which list exported rows;
  - that line chart.
- The measures behind them are still compared with pandas in the filter grid, but not in those visuals' own filter
  context.

`tests/test_powerbi_scripts.py` runs without Power BI:

- It repeats the generator, binding and schema checks.
- It checks that every measure has a pandas twin value in 5 representative filter states, and that the look-up row
  sweep gives each look-up measure real values to compare.
- It feeds saved engine results (a match, a wrong value, BLANK, a DAX error) to the comparison steps of both check
  scripts.
- It checks that `plan --out` never deletes a folder.
- It runs `run_dax.ps1` with a stand-in for the process list, so it needs no Power BI. With no engine, or with two, the
  script must stop before connecting.

## 11. Coverage

`python -m pytest --cov=src --cov=scripts` (final run): **82%** of 5,967 statements run during the tests (1,076 not
run).

| File | Statements | Covered |
|---|---|---|
| `src/config.py`, `src/data_loader.py`, `src/feature_engineering.py`, `src/plot_style.py` | 116 | 100% |
| `src/risk_report.py` | 365 | 99% |
| `src/eda.py` | 643 | 97% |
| `src/model_report.py` | 533 | 97% |
| `src/predict.py` | 93 | 97% |
| `src/model_evaluation.py` | 274 | 96% |
| `scripts/powerbi/build_report_pages.py` | 322 | 95% |
| `src/fraud_detection.py` | 624 | 94% |
| `src/dashboard_spec.py` | 280 | 93% |
| `src/database.py` | 395 | 93% |
| `src/risk_analysis.py` | 522 | 93% |
| `src/data_cleaning.py` | 303 | 90% |
| `scripts/powerbi/check_report.py` | 214 | 88% |
| `scripts/powerbi/check_measures.py` | 155 | 87% |
| `scripts/powerbi/validate_report_pages.py` | 49 | 84% |
| `scripts/download_dataset.py` | 138 | 52% |
| `src/dashboard_export.py` | 269 | 43% |
| `scripts/setup_database.py` | 65 | 26% |
| `src/dashboard_docs.py` | 249 | 18% |
| `src/dashboard_preview.py` | 281 | 9% |
| `scripts/check_environment.py` | 77 | 0% |

**Why some files are low:**

- `dashboard_docs.py`, `dashboard_preview.py` and `dashboard_export.py` write documents, mock-up images and files.
  - The tests check what they produce (the tables, the measures and the guide's text).
  - They were run in full by the fresh-clone run, and their 16 tables were byte-identical.
- `check_environment.py` was run, not unit-tested: step 1 of section 4.
- In `download_dataset.py`, the tests cover verifying the file. Downloading it needs a Kaggle account and the network.
- `setup_database.py` creates the PostgreSQL database with a password typed by the user. It is not run until PostgreSQL
  is set up (section 12).
- In `check_report.py` and `check_measures.py`, the untested lines are mostly `main()`, which sends the queries to a
  running Power BI and was run live (section 10), plus a few error branches. Their comparison steps are tested offline
  with saved engine results.

## 12. Not tested and limitations

- **PostgreSQL:** the SQL uses the subset shared by PostgreSQL and SQLite and is verified on SQLite only. The user chose
  to keep SQLite for now. The database tests run automatically against PostgreSQL once `scripts/setup_database.py`
  has configured it (it sets `FRAUD_DB_URL`; see the PostgreSQL tip in the README's Installation section). Until then, "works on PostgreSQL" is not claimed.
- **Fresh install:** the packages were not installed into a brand-new virtual environment (the user chose not to). The
  lock file was compared with the installed versions instead (113/113). A new install could still meet a problem that
  this check cannot see, such as a package missing for one platform.
- **One machine:** everything ran on one Windows 11 laptop with Python 3.14. Other operating systems and Python
  versions (3.12–3.13) were not tested. Python 3.11 cannot work: the locked NumPy, SciPy, scikit-learn and XGBoost
  need 3.12, and so does one f-string in `src/risk_report.py`. The README and `scripts/check_environment.py` say 3.12
  or newer, as corrected in Phase 9.
- **Coverage is not correctness:** 82% says which lines ran during the tests, not that every result is right. The
  result checks are the independent comparisons in sections 8 and 10.
- **Power BI visuals:**
  - The CHECK rows prove the numbers of the 39 visuals that have one, in each visual's own filter context (section 10).
    The measure check compares every measure with pandas in 27 filter states and every row of the look-up tables, but
    not in the filter context of each remaining visual.
  - Only opening the report shows how it looks. The 5 visible pages were opened and looked at on 2026-12-29
    (`dashboard/screenshots/`).
  - The 3 hidden check pages are covered by the engine checks only.
- **Power BI file:** the engine checks query whichever Power BI file is open. They stop when more than one is open. Open
  only `dashboard/fraud_dashboard.pbip`, not the git-ignored `.pbix` copy.

## 13. Independent review of this phase

**How it was done:**

- After the first draft of this report, the Phase 8 changes were reviewed by separate Claude review agents (AI). Each
  agent was given the code and the evidence, not the conclusions.
- There were three reviewers:
  - the prediction command;
  - the Power BI tools;
  - this report and the README, checked against the evidence.
- A second agent then tried to refute each finding by reading the code and re-running the smallest check.

**Result:** 23 findings. 17 were confirmed, 3 were judged plausible and 3 were refuted. All confirmed and plausible
findings were fixed. Each code fix got a test, apart from wording fixes in docstrings and help text:

| Area | Found | Fixed |
|---|---|---|
| `src/predict.py` | an empty `--input` silently ran the demo; `--output` was ignored with `--demo`; a locked or folder output gave a traceback; a hard link could overwrite the input; the docstring called High "alert" even with a custom threshold; the demo's default seed happened to show a perfect result | refused or reported as "Error:"; docstring and help corrected; the demo uses the project seed and prints the whole-window figure |
| `tests/test_predict.py` | the demo test could never fail (it counted words of the banner) | counts the label column |
| `scripts/powerbi/` | `plan --out` deleted an existing folder; a BLANK engine result crashed `check_report.py`; a "read on screen" note could stay next to a wrong value; with several Power BI files open the checks queried whichever came first; the schema test failed instead of skipping when offline | refused; handled; note kept only for matches on the same visual; refused when more than one file is open; skips only for a file or network error |
| This report and the README | "every README command" (the test, setup and PostgreSQL commands were not run in the clone); "byte-identical data outputs" (the database, the saved candidate scores and the model file were not mentioned); swapped SQL query counts; "152/152 CHECK rows" (76 rows × 2 variants); "the numbers behind each visual" (39 of 59 visuals have a CHECK row); "all pages looked at" (the 5 visible ones); "the GitHub repository was cloned" (the local copy of the pushed commit) | reworded as in sections 1, 4, 5, 10 and 12 |

**Refuted (no change needed):**

- the `--rows` lower limit, which is deliberate (an out-of-range value is now refused with a clearer message anyway);
- the custom-threshold test, which already fails for the natural bug (a second probe was added anyway);
- the check that refuses to write while Power BI runs, which does detect it.

**Second round:** the fixes themselves were reviewed again in the same way. That gave 8 more findings, all confirmed,
and all fixed:

- **The biggest one:** "80/80 measures" overstated the measure check. Nine look-up measures are BLANK in every grid
  state, because no grid state selects a single row of their table. They had only been compared as BLANK = BLANK, and
  four of them (the Low/High interval measures behind the validation chart's tooltips and the test matrix) had never
  been compared with pandas on a real value.
  - `check_measures.py` now also selects every row of those tables (1,416 more comparisons).
  - It names any measure compared only as BLANK, and then fails.
- **Smaller ones:**
  - `--rows` accepted one row over its stated limit;
  - three tests could not fail for a case they named: a new folder inside the report, an expected value that changed,
    and infinite inputs;
  - the multiple-engine refusal of `run_dax.ps1` had no test. It is now tested with a stub, without Power BI;
  - the floating-point bound in section 1 and two digit positions in section 5 were imprecise.

None of the fixes changed a model, risk or dashboard number. After the fixes, both check scripts were run again on the
saved engine results and gave the same answers (76/76; 4,472/4,472). Both were also run live again in Power BI: 76/76
and 4,472/4,472. After the second round, the extended measure check ran live: 5,888/5,888.

## 14. Addendum: the web app (added after Phase 9, 2026-12-29)

A Streamlit web app was added later (`app/`, with its data layer in `src/web_data.py`; see the README's *Web app*
section). Everything above describes the suite before it. The suite now has 22 more tests in `tests/test_web_app.py`:

- the app's numbers equal the reports';
- the alert-budget explorer reproduces Phase 5's validation counts and never reads test rows;
- scoring never uses the label;
- every page runs without an error, and a missing output gives instructions.

**Result of the full suite:** 395 passed in 385.67 s. Line coverage was 82% for `src/` and `scripts/` (6,081
statements) and 92% for `app/` (299 statements).

**The review:** the app was reviewed in the same way as Phase 8.

- It found 13 issues: 12 confirmed, 1 refuted (an extra test was added for it anyway).
- **The two that mattered for honesty:**
  - a caption claimed never alerting is "the most accurate", although the model is slightly more accurate;
  - the Low band's lift (0.15) was rounded to "0x".
- **The others:**
  - the localhost-only setting applied only when the app was started from the project folder (now
    `app/.streamlit/config.toml`, which applies from any folder);
  - three tests could not fail for what they named;
  - the scoring page crashed when the model file was missing;
  - the app kept old numbers after a pipeline re-run (its caches are now keyed on each file's modification time).

All are fixed, and each code fix has a test.

## 15. How to re-run these checks

```powershell
python -m pip install -r requirements-dev.txt                       # once: pytest-cov, ruff, jsonschema
python -m pytest -q                                                 # all unit tests (about 5-6 minutes)
python -m pytest --cov=src --cov=scripts --cov-report=term          # with coverage
ruff check --select F,E9 src scripts tests notebooks                # lint for real errors
python -m src.predict --demo                                        # the prediction command
python scripts/powerbi/validate_report_pages.py                     # report files vs published schemas
python scripts/powerbi/check_report.py                              # needs Power BI Desktop open with the project
python scripts/powerbi/check_measures.py                            # needs Power BI Desktop open with the project
```

## 16. Addendum: the interview guide (Phase 10, 2026-12-29)

Phase 10 added the interview guide, `docs/interview_preparation.md` (brief section 14), and 5 tests for it in
`tests/test_interview_guide.py`.

**How the guide was checked:**

- AI agents drafted its seven parts from a fact sheet that was extracted from the reports.
- A separate agent fact-checked each part against the primary files: numbers, file, function and query names, quoted
  code and SQL, and the rules that keep labels, alerts and scores apart.
- A final agent read all parts together. It replaced 15 duplicate questions and made 6 numbers agree across parts.
- A last review reworded first-person answers that claimed hands-on work not done personally. For example, the Power
  BI measures and page layouts were added by scripts, not by hand.
- 55 numbers sampled across the parts were all found in the generated reports.

**The 5 tests check that:**

- the guide has the ten parts of the brief, in order;
- the question parts hold 30, 20, 20, 15, 15 and 15 questions:
  - their ids run in order;
  - each has an answer and a "Where in the project" line;
  - no question is asked twice;
- the "Numbers to know by heart" table equals values rebuilt from `reports/*.json`;
- the introduction's headline counts match the saved results;
- every file, `src` module and SQL query name the guide mentions exists.

The tests read only files that are in git, so they also run in a fresh clone. They were run against 17 deliberately
broken copies of the guide. Two errors were missed at first and the checks were fixed: a wrong count hidden by a
repeated correct one, and a misspelt query name that matched as a prefix. Now all 17 are caught.

**Result of the full suite:** 400 passed in 454.82 s. Line coverage is unchanged: 82% for `src/` and `scripts/` (6,081
statements) and 92% for `app/` (299 statements). `ruff check --select F,E9` passes.

**Not checked automatically:** the numbers inside the 115 answers. Only the table and the introduction's headline are
tested. The answers were checked by the review agents and by the spot check above.
