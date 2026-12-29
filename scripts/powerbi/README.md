# Power BI tools (Phase 7, verified in Phase 8)

Scripts that build and check the dashboard in `dashboard/fraud_dashboard.pbip` (a Power BI project: the report pages are
text files in `fraud_dashboard.Report/`, the model in `fraud_dashboard.SemanticModel/`). Run them from the project root
with the project's Python environment.

| Script | Power BI Desktop | What it does |
|---|---|---|
| `build_report_pages.py plan [--out DIR]` | not needed | Builds all pages and visuals of guide step 9 in memory and prints a summary; `--out` writes a copy into a new or empty folder (a non-empty folder is refused, never deleted) |
| `build_report_pages.py write` | **must be closed** | Writes the pages into `dashboard/fraud_dashboard.Report` (refuses while Power BI runs: its next save would overwrite them) |
| `validate_report_pages.py [PAGES_DIR]` | not needed | Checks every page/visual file against Microsoft's published JSON schemas (downloaded once into `.cache/pbir_schemas`) |
| `check_report.py [--write]` | **must be open** with the project | Guide step 10: every CHECK row, queried the way its saved visual queries it; `--write` records `dashboard/check_observed.csv` |
| `check_measures.py` | **must be open** with the project | Every measure in Power BI's engine vs its pandas twin, in a grid of filter states (slicer-style and chart-row-style) and for every row of the look-up tables; fails if a measure is compared only as BLANK = BLANK |
| `run_dax.ps1` | **must be open** | Helper: runs read-only DAX queries through the ADOMD client that ships with Power BI Desktop; refuses when more than one Power BI file is open (it cannot tell which one is the project) and prints the window it queried |

What each check can and cannot prove:

- The schema check proves the files are well-formed, not that a visual looks right - only opening the report in Power BI
  does that (the 5 visible pages were opened and looked at on 2026-12-29, see `dashboard/screenshots/`; the 3 hidden
  check pages are covered by the engine checks only).
- The engine checks query the open model. They read only (DAX queries, no changes) and need no password: Power BI
  Desktop's local engine accepts connections from the same Windows user.
- `tests/test_powerbi_scripts.py` runs without Power BI: the generator must reproduce the committed pages exactly, every
  CHECK row must be bound to the visual it names, and every measure must have a pandas twin value in five representative
  filter states (the full grid of filter states is compared with Power BI only by `check_measures.py`). It also feeds
  saved engine results to the comparison steps (a match, a wrong value, BLANK, a DAX error) and checks that a "read on
  screen" note is kept only next to a matching value, and that `plan --out` never deletes a folder.
- For the engine checks, open only `dashboard/fraud_dashboard.pbip` (not the git-ignored `.pbix` copy): with two files
  open the checks stop, and with the wrong single file open they would query that file.

Lessons from the build (each one cost a broken chart before it was found):

- `categoryAxis.axisType` is stored as `'Scalar'` or `'Categorical'` (the Format pane says *Continuous*).
- The base theme draws smooth lines; each line chart sets `lineChartType` `'linear'`.
- Reference-line labels are off unless `dataLabelShow` is set.
- Filter literal types must follow the model's column type (`2.0D` for a decimal column, `2L` for a whole number).
- A chart row grouped by a label also filters the label's sort-by column; fixed-scope measures therefore remove the whole
  dimension (`REMOVEFILTERS ( dim_risk_band )`), not one column.
