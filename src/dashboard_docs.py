"""
Phase 7: generate the Power BI build kit from the specification (src/dashboard_spec.py):

* dashboard/powerbi_dashboard_guide.md  - step-by-step build guide for a first-time Power BI user
* dashboard/dax_measures.md             - every DAX measure (copy-paste), with format, folder and meaning
* dashboard/power_query_m.md            - one typed Power Query (M) query per CSV
* dashboard/check_values.csv            - what every visual must show, with an empty column to fill in Power BI
* dashboard/fraud_dark_navy_theme.json  - the report theme (colours checked for contrast and colour blindness)

Every data value in these files is computed from the exported tables or the earlier phases' result files.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from src import config
from src import dashboard_spec as ds

DASHBOARD_DIR = config.PROJECT_ROOT / "dashboard"
GUIDE_PATH = DASHBOARD_DIR / "powerbi_dashboard_guide.md"
DAX_PATH = DASHBOARD_DIR / "dax_measures.md"
M_PATH = DASHBOARD_DIR / "power_query_m.md"
CHECK_PATH = DASHBOARD_DIR / "check_values.csv"
THEME_PATH = DASHBOARD_DIR / "fraud_dark_navy_theme.json"

# ---------------------------------------------------------------------------
# colours. Series colours and the risk ramp were checked during development with a data-viz palette validator
# (colour-blind separation, lightness, chroma) against CARD; text contrast is recomputed below and by the tests.
# ---------------------------------------------------------------------------
PAGE = "#0d1830"            # page background (darkest navy)
CARD = "#16233d"            # visual / card surface - every colour below was checked against this
CARD_ALT = "#1d2d4d"        # table header, alternate rows
GRID = "#2a3a57"            # hairlines (recessive by design)
INK = ds.INK                # primary text
INK_2 = "#b4bfd0"           # secondary text
CONTEXT = ds.CONTEXT_GREY   # legitimate / context grey
FRAUD = "#e76624"           # ACTUAL fraud label only (orange)
SERIES = [ds.ACCENT, "#9887ef", "#d28e05"]   # automatic series colours: aqua, violet, yellow - pass all-pairs CVD checks
STATUS = {"good": "#0aac23", "neutral": "#fbb315", "bad": "#dc3c3d"}   # reserved; always with an icon + a word


def _luminance(hex_colour: str) -> float:
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(foreground: str, background: str) -> float:
    """WCAG 2 contrast ratio between two colours."""
    a, b = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def theme(band_colours: dict) -> dict:
    """Power BI report theme. Visual containers, text classes, axes, tables, slicers, tooltips and the filter pane are
    all set, because anything a dark theme leaves out keeps Power BI's default dark text and becomes unreadable."""
    def solid(c):
        return {"solid": {"color": c}}
    table_style = {"grid": [{"gridHorizontalColor": solid(GRID), "gridVerticalColor": solid(GRID), "outlineColor": solid(GRID)}],
                   "columnHeaders": [{"fontColor": solid(INK), "backColor": solid(CARD_ALT)}],
                   "rowHeaders": [{"fontColor": solid(INK), "backColor": solid(CARD)}],
                   "values": [{"fontColorPrimary": solid(INK), "backColorPrimary": solid(CARD),
                               "fontColorSecondary": solid(INK), "backColorSecondary": solid(CARD_ALT)}],
                   "total": [{"fontColor": solid(INK), "backColor": solid(CARD_ALT)}]}
    return {
        "name": "Fraud Analytics - Dark Navy",
        "dataColors": SERIES,
        "foreground": INK, "foregroundNeutralSecondary": INK_2, "foregroundNeutralTertiary": CONTEXT,
        "background": CARD, "backgroundLight": CARD_ALT, "backgroundNeutral": GRID,
        "tableAccent": SERIES[0],
        "good": STATUS["good"], "neutral": STATUS["neutral"], "bad": STATUS["bad"],
        "maximum": band_colours["High"], "center": band_colours["Medium"], "minimum": band_colours["Low"],
        "textClasses": {
            "callout": {"fontSize": 26, "fontFace": "Segoe UI Semibold", "color": INK},
            "title": {"fontSize": 12, "fontFace": "Segoe UI Semibold", "color": INK},
            "header": {"fontSize": 12, "fontFace": "Segoe UI Semibold", "color": INK},
            "label": {"fontSize": 10, "fontFace": "Segoe UI", "color": INK_2},
        },
        "visualStyles": {
            "*": {"*": {
                "background": [{"show": True, "color": solid(CARD), "transparency": 0}],
                "border": [{"show": True, "color": solid(GRID), "radius": 6}],
                "title": [{"show": True, "fontColor": solid(INK), "fontSize": 12}],
                "subTitle": [{"show": True, "fontColor": solid(INK_2), "fontSize": 10}],
                "categoryAxis": [{"labelColor": solid(INK_2), "titleColor": solid(INK_2), "fontSize": 10, "gridlineColor": solid(GRID)}],
                "valueAxis": [{"labelColor": solid(INK_2), "titleColor": solid(INK_2), "fontSize": 10, "gridlineColor": solid(GRID)}],
                "legend": [{"labelColor": solid(INK_2), "fontSize": 10}],
                "labels": [{"color": solid(INK), "fontSize": 10}],
                "categoryLabels": [{"color": solid(INK_2), "fontSize": 10}],
                "visualTooltip": [{"titleFontColor": solid(INK), "valueFontColor": solid(INK), "background": solid(PAGE)}],
                "visualHeader": [{"background": solid(CARD), "foreground": solid(INK_2), "border": solid(GRID)}],
                "dropShadow": [{"show": False}],
            }},
            "page": {"*": {"background": [{"color": solid(PAGE), "transparency": 0}],
                           "outspace": [{"color": solid(PAGE), "transparency": 0}]}},
            "outspacePane": {"*": {"outspacePane": [{"backgroundColor": solid(PAGE), "foregroundColor": solid(INK),
                                                     "borderColor": solid(GRID)}]}},
            "filterCard": {"*": {"filterCard": [{"$id": "Applied", "backgroundColor": solid(CARD), "foregroundColor": solid(INK),
                                                 "borderColor": solid(GRID)},
                                                {"$id": "Available", "backgroundColor": solid(CARD), "foregroundColor": solid(INK),
                                                 "borderColor": solid(GRID)}]}},
            "slicer": {"*": {"items": [{"fontColor": solid(INK), "background": solid(CARD)}],
                             "header": [{"fontColor": solid(INK_2)}]}},
            "tableEx": {"*": table_style},
            "pivotTable": {"*": table_style},
            # classic card: Display units = None so 284,807 is not shown as 285K (the guide repeats this by hand)
            "card": {"*": {"labels": [{"color": solid(INK), "fontSize": 26, "labelDisplayUnits": 1}],
                           "categoryLabels": [{"color": solid(INK_2), "fontSize": 10}]}},
            "multiRowCard": {"*": {"dataLabels": [{"color": solid(INK)}], "categoryLabels": [{"color": solid(INK_2)}]}},
            "textbox": {"*": {"background": [{"show": False}], "border": [{"show": False}]}},
        },
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _table(rows, header) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


class Values:
    """Expected values from the oracles, formatted the way the measure formats them."""

    def __init__(self, tables, measures):
        self.prepared = ds.prepare(tables)
        self.by_name = {m.name: m for m in measures}

    def raw(self, measure, cols=None, **filters):
        return self.by_name[measure].oracle(ds.Ctx(self.prepared, cols, **filters))

    def __call__(self, measure, fmt=None, cols=None, **filters):
        m = self.by_name[measure]
        return ds.format_value(self.raw(measure, cols, **filters), fmt or m.fmt)


def m_query(table: str, specs: pd.DataFrame) -> str:
    """Typed Power Query (M) for one CSV, driven by the ExportFolder parameter, culture fixed to en-US."""
    cols = specs[specs["table"] == table]
    types = ",\n        ".join(f'{{"{r.column}", {r.m_type}}}' for r in cols.itertuples())
    return (f'let\n    Source = Csv.Document(File.Contents(ExportFolder & "{table}.csv"), '
            f'[Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),\n'
            f'    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),\n'
            f'    Typed = Table.TransformColumnTypes(Promoted, {{\n        {types}\n    }}, "en-US")\n'
            f'in\n    Typed')


def coverage(measures: list[ds.Measure], check_table: pd.DataFrame) -> dict:
    """Honest counts of what is checked - used wherever the kit describes its own verification."""
    number = [m for m in measures if not m.text]
    return {"measures": len(measures), "number_measures": len(number), "text_measures": len(measures) - len(number),
            "with_oracle": sum(m.oracle is not None for m in measures),
            "number_with_oracle": sum(m.oracle is not None for m in number),
            "check_rows": len(check_table), "checked_measures": check_table["measure"].nunique()}


# ---------------------------------------------------------------------------
# dax_measures.md and power_query_m.md
# ---------------------------------------------------------------------------
def build_dax_doc(measures: list[ds.Measure], cov: dict) -> str:
    out = ["# DAX measures (Phase 7)\n",
           f"Generated by `python -m src.dashboard_export` on {date.today().isoformat()} from `src/dashboard_spec.py`. "
           "The test suite checks this DAX as text (lint rules) and through pandas twins; the measures were also run as DAX "
           "queries in Power BI Desktop's engine during the build (see the README). The final proof is the CHECK table read "
           "from the visuals of the built report. "
           f"{cov['number_with_oracle']} of the {cov['number_measures']} number-returning measures and all "
           f"{cov['text_measures']} text measures have a pandas twin written to apply the same filters (DAX = twin filters is "
           "tested automatically for the look-ups; the other measures are covered by the lint rules); "
           f"{cov['checked_measures']} measures appear in the CHECK table (`check_values.csv`).\n",
           "How to add one: in the **Data** pane select the home table -> **New measure** -> paste the whole block "
           "(name included) -> Enter. Create them **in the order listed** (later measures use earlier ones). Then, in "
           "**Model view**, Ctrl-click all measures of one section and set in the Properties pane: **Display folder = the "
           "section heading** (e.g. `1 Actual labels (historical)`) and the **Format** listed under each measure "
           "(custom format string). Text measures have no format.\n",
           "Rules: prediction measures filter `dim_risk_band` (never a blank prediction column). A measure with a fixed "
           "scope first removes every filter on that dimension (`REMOVEFILTERS ( dim_risk_band )`, `REMOVEFILTERS ( dim_part )`) "
           "and then sets its own: a visual that groups by a label also filters the label's sort column, and clicking a band "
           "row would otherwise change the cards. Look-ups use `SELECTEDVALUE`, which shows BLANK rather than adding rows "
           "together, and remove the chart's own label filters where they would clash. An empty count is BLANK (empty "
           "categories stay hidden); ratios use `COALESCE ( count, 0 )` in the numerator so a true zero shows as 0, and where "
           "the denominator ignores the axis category (the amount-band shares) the ratio is guarded so an empty category stays "
           "hidden. `Band per 1000 Scored` is a row measure with no COALESCE on purpose. Charts over hours use the "
           "`(0 if none)` versions, because a chart skips a BLANK point. Sentences never show a blank number (they use 0, "
           "`n/a`, or return BLANK as a whole). No measure sums or averages `risk_score`.\n"]
    folder = None
    for m in measures:
        if m.folder != folder:
            folder = m.folder
            out.append(f"\n## {folder}\n")
        out.append(f"### {m.name}\n")
        out.append(f"Home table: `{m.table}` - Format: {'none (text measure)' if m.text else f'`{m.fmt}`'} - {m.description}\n")
        out.append(f"```dax\n{m.name} =\n{m.dax}\n```\n")
    return "\n".join(out)


def build_m_doc(tables: dict, specs: pd.DataFrame) -> str:
    out = ["# Power Query (M) - one query per CSV (Phase 7)\n",
           "Create the text parameter `ExportFolder` first (guide step 2). For each block: **Home > New source > Blank "
           "query**, open **Advanced editor**, replace everything with the block, click Done, then rename the query to "
           "the name in the heading (exactly - the DAX uses these names; names are case-sensitive). The types are set "
           "explicitly with the en-US culture, so Power BI never guesses a type from the first 200 rows and your Windows "
           "number format does not matter.\n"]
    for name, frame in tables.items():
        out.append(f"## {name}\n\nExpected rows after loading: **{len(frame):,}**\n")
        out.append(f"```m\n{m_query(name, specs)}\n```\n")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# the guide
# ---------------------------------------------------------------------------
def _facts(tables: dict, src: dict, v: Values) -> dict:
    """Numbers the guide's prose needs, each computed from the exports or the results files."""
    mr, rr = src["model_results"], src["risk_results"]
    parts = tables["dim_part"].set_index("time_split_part")
    t = mr["time_split"]
    op = t["test"]["operating_points"]["budget_2"]
    comp = tables["model_comparison_validation"].set_index("model_code")
    chosen_val = comp.loc[comp["is_chosen"] == 1].iloc[0]
    runner = comp.loc[(comp["is_chosen"] == 0) & (comp["is_baseline"] == 0)].iloc[0]
    med = rr["test"]["alert_rate_control"]["Medium"]
    med_out = [h for h in med["hours"] if h["outside"]]
    fact = tables["fact_transactions"]
    unscored_frauds = fact[(fact["risk_band"] == "Not scored") & (fact["actual_fraud"] == 1)]
    sizes = fact["fraud_burst_id"].dropna().value_counts()
    in_big = int(sizes[sizes >= 5].sum())
    return {
        "val_start": float(parts.loc["validation", "first_elapsed_hour"]), "test_start": float(parts.loc["test", "first_elapsed_hour"]),
        "test_end": float(parts.loc["test", "last_elapsed_hour"]),
        "acc_model": op["accuracy"], "acc_never": t["baselines_test"]["always_legitimate"]["accuracy"],
        "intervals": op["intervals"], "high_budget": rr["config"]["high_per_1000"],
        "margin": mr["protocol"]["non_inferiority_margin"],
        "chosen_val_pr": float(chosen_val["pr_auc"]), "chosen_val_low": float(chosen_val["pr_auc_low"]),
        "chosen_val_high": float(chosen_val["pr_auc_high"]), "runner_label": runner["model_label"],
        "runner_pr": float(runner["pr_auc"]), "runner_low": float(runner["pr_auc_low"]), "runner_high": float(runner["pr_auc_high"]),
        "iso_roc": float(comp.loc["isolation_forest", "roc_auc"]) if "isolation_forest" in comp.index else None,
        "iso_pr": float(comp.loc["isolation_forest", "pr_auc"]) if "isolation_forest" in comp.index else None,
        "val_no_skill": v.raw("Fraud Rate", part=["validation"]),
        "medium_window": med["window"], "medium_hours": len(med["hours"]), "medium_below": med["hours_below_expected"],
        "medium_outside_hours": [(h["elapsed_hour"], h["alerts"], h["low"], h["high"]) for h in med_out],
        "unscored_train_frauds": int((unscored_frauds["time_split_part"] == "train").sum()),
        "unscored_copy_frauds": int((unscored_frauds["time_split_part"] == "excluded_duplicate").sum()),
        "bursts_multi": int((sizes >= 2).sum()), "frauds_in_big_bursts_share": in_big / int(sizes.sum()),
        "queue_policy": rr["queue"]["policy_names"][rr["queue"]["chosen_policy"]], "queue_capacity": rr["queue"]["primary_capacity"],
    }


def build_guide(tables: dict, src: dict, specs: pd.DataFrame, measures: list[ds.Measure], check_table: pd.DataFrame) -> str:
    v = Values(tables, measures)
    f = _facts(tables, src, v)
    cov = coverage(measures, check_table)
    band = dict(zip(tables["dim_risk_band"]["risk_band"], tables["dim_risk_band"]["colour_hex"]))
    # a placeholder, not this machine's path: the guide is published, and the real path holds the Windows user name
    export_dir = "<your project folder>\\Fraud-Detection-Analytics\\dashboard\\exports\\"
    test = {"part": ["test"]}
    hb = f"{f['high_budget']:g}"
    ci = f["intervals"]
    out: list[str] = []
    w = out.append

    w("# Power BI dashboard - build guide (Phase 7)\n")
    w(f"Generated by `python -m src.dashboard_export` on {date.today().isoformat()}. Every data value in this guide is computed "
      "from the exported data or the earlier phases' result files.\n")
    w("> **Status - read first.** This guide is the build procedure; the `.pbix` is built by hand in Power BI Desktop "
      "(it cannot be generated by this project's code). What the test suite checks without Power BI: the CSV exports, the "
      f"typed Power Query code, the theme, this guide and {cov['measures']} DAX measures. {cov['number_with_oracle']} of the {cov['number_measures']} "
      f"number-returning measures have a pandas twin written to apply the same filters (the measures were also run in "
      f"Power BI Desktop's engine during the build - see the README), and {cov['checked_measures']} measures "
      f"appear in the {cov['check_rows']}-row CHECK table with an independently computed expected value. The dashboard counts "
      "as verified only after you build it and every CHECK row matches. The images in `dashboard/mockups/` are **Python "
      "mock-ups of the planned layout, not Power BI screenshots**.\n")
    w("**Golden rule of this dashboard:** an *actual* fraud is a historical label in the data; a *High-risk alert* is a "
      "model prediction sent to review - never confirmed fraud. Amounts are labelled values (gross, currency not stated). "
      "The risk score is a ranking, never a probability: it is never summed, averaged or shown as a percentage.\n")

    w("## What you need\n")
    w("- **Power BI Desktop** (free; Windows): Microsoft Store -> search *Power BI Desktop* -> Install.")
    w(f"- **The exports**: run `python -m src.dashboard_export` in this project (it writes {len(tables)} CSV files to "
      "`dashboard/exports/`, this guide, the DAX and M files, the theme and the mock-ups). If you build on another PC, copy "
      "the whole project folder (or re-run the command there) - the CSVs are not in git.")
    w("- **Time:** about a full day for a first build, best split over 3-4 sessions. Save (`dashboard/fraud_dashboard.pbix`) "
      "and stop at these checkpoints: after step 5 (data and relationships), after step 7 (measures), and after each page.\n")

    w("## Step 1 - Settings before loading anything\n")
    w("File > Options and settings > Options:")
    w("- **Current file > Data Load**: untick *Autodetect new relationships after data is loaded* (it would create a "
      "wrong two-way link between the alert list and the transactions) and untick *Auto date/time* (there are no dates).")
    w("- **Current file > Regional settings > Locale for import**: *English (United States)*. Your Windows uses en-IN, so "
      "Power BI may display 284807 as **2,84,807** (Indian digit grouping). That is the same number - the CHECK table uses "
      "plain digits.\n")

    w("## Step 2 - One parameter for the folder\n")
    w("Home > **Transform data** (the Power Query Editor opens) > in the editor: Home > **Manage Parameters > New**: Name "
      "`ExportFolder` (case-sensitive), Type **Text**, Suggested values *Any value*, Current value = the full path of the "
      "exports folder **ending with a backslash** - in File Explorer open `dashboard\\exports`, click the address bar, copy "
      "it and add `\\` at the end. It looks like:\n")
    w(f"```\n{export_dir}\n```\n")
    w("If you move the project, change only this parameter (Report view: Transform data drop-down > Edit parameters).\n")

    w("## Step 3 - Load the tables with typed queries\n")
    w(f"Open `dashboard/power_query_m.md`. For each of the {len(tables)} blocks: still in the Power Query Editor, **Home > New "
      "source > Blank query** -> **Advanced editor** -> paste -> Done -> rename the query to the heading name (exactly). Do "
      "**not** use *Get data > Folder* (it would glue all the files into one table) and do not let Power BI detect types (it "
      "would read the empty score cells of the first 200 rows as text). Then **Close & Apply**.\n")

    w("## Step 4 - Checkpoint: row counts\n")
    w("In Table view, each table's row count is shown at the bottom left. They must be:\n")
    w(_table([[name, f"{len(frame):,}"] for name, frame in tables.items()], ["Table", "Rows"]))
    w("")

    w("## Step 5 - Relationships (Model view)\n")
    w("Drag each *many* column onto its *one* column, then double-click the line and set **Cardinality = Many to one** and "
      "**Cross filter direction = Single**. Delete any relationship not in this list.\n")
    w(_table([[r.many_table, r.many_column, r.one_table, r.one_column, r.why] for r in ds.RELATIONSHIPS],
             ["Many side table", "Column", "One side table", "Column", "Why"]))
    w("\nThe alert list (`alert_queue_test`) has unique ids too, so Power BI may suggest *One to one* - choose **Many to one** "
      "instead: one-to-one is always two-way, and clicking an alert would then filter every chart on the page. "
      "**Checkpoint - save now.**\n")

    w("## Step 6 - Column settings (before building any visual)\n")
    w("Do this in **Model view**: Ctrl-click several columns of one table, then set the options in the **Properties** pane "
      "for all of them at once.")
    w("1. **Summarization**: every numeric column -> *Summarize by* = **None** (Power BI calls it *Don't summarize* in the "
      "ribbon). Power BI would otherwise sum ids, hours and the risk score. Then click an empty area of the Model view and, in "
      "the model's Properties, turn on **Discourage implicit measures** (if your version shows it): charts can then only use "
      "the measures from step 7.")
    w("2. **Hide** these helper columns (*Is hidden* = Yes):\n")
    hidden = specs[specs["hidden"]].groupby("table")["column"].apply(lambda c: ", ".join(f"`{x}`" for x in c)).reset_index()
    w(_table(hidden.values.tolist(), ["Table", "Hidden columns"]))
    w("\n3. **Sort by column** (select the label column -> Column tools -> Sort by column):\n")
    w(_table([[r.table, f"`{r.column}`", f"`{r.sort_by}`"] for r in specs[specs["sort_by"] != ""].itertuples()],
             ["Table", "Label column", "Sort by"]))
    w("\n4. **Formats** (Properties > Format > Custom). Never use the currency button - the data does not say which currency "
      "it is, and on an en-IN PC it would add a rupee sign. These matter most; other decimal columns can stay at `0.000`:\n")
    w(_table([[tbl, f"`{col}`", f"`{fmt_}`"] for (tbl, col), fmt_ in ds.FORMATS.items()], ["Table", "Column", "Format string"]))
    w("")

    w("## Step 7 - Measures\n")
    w(f"Add the {cov['measures']} measures from `dashboard/dax_measures.md` in the order listed (copy each block, name "
      "included). The **display folder is the section heading** in that file; the format is written under each measure "
      "(text measures have none). Tip: create a whole section, then multi-select its measures in Model view and set the "
      "folder in one go. **Checkpoint - save now.**\n")

    w("## Step 8 - Theme\n")
    w("View > Themes > **Browse for themes** -> `dashboard/fraud_dark_navy_theme.json`. Then a 2-minute check: open a slicer "
      "drop-down, hover a tooltip, look at a table header, the filter pane, an axis title and a data label inside a bar. If "
      "any text is dark-on-navy, format that element by hand and save it with View > Themes > *Save current theme*.\n")
    w("**Colour meanings** (a theme cannot tie a colour to a category, so set these per series: Format > Columns/Lines > "
      "Colors):\n")
    w(_table([["Actual fraud (historical label)", f"`{FRAUD}`", "orange - used for nothing else"],
              ["Legitimate / context", f"`{CONTEXT}`", "grey"],
              ["Risk band High (prediction)", f"`{band['High']}`", "lightest blue = most salient on navy"],
              ["Risk band Medium", f"`{band['Medium']}`", "middle blue"],
              ["Risk band Low", f"`{band['Low']}`", "darkest blue; blue is used for nothing else"],
              ["Not scored", f"`{band['Not scored']}`", "neutral grey"],
              ["Other series (policies, evaluation sets)", ", ".join(f"`{c}`" for c in SERIES), "theme order; at most 3 per chart"],
              ["Status (good / warning / bad)", ", ".join(f"`{c}`" for c in STATUS.values()), "reserved; always with an icon and a word"]],
             ["Meaning", "Hex", "Note"]))
    w(f"\nThe three series colours and the risk ramp were checked during development with a data-viz palette validator "
      f"(colour-blind separation for every pair, ordered-ramp lightness) against the card colour `{CARD}`. Text contrast "
      f"(WCAG 2, recomputed by the tests): primary `{INK}` {contrast(INK, CARD):.1f}:1, secondary `{INK_2}` "
      f"{contrast(INK_2, CARD):.1f}:1, orange `{FRAUD}` {contrast(FRAUD, CARD):.1f}:1, grey `{CONTEXT}` {contrast(CONTEXT, CARD):.1f}:1.\n")

    # ---------------- pages ----------------
    w("## Step 9 - The pages\n")
    w("Canvas: View > Page view > *Fit to page*; Format page > Canvas settings: 16:9 (1280 x 720). Every page starts with a "
      "header stating its scope. Keep to at most 6 charts per page.\n")
    w("**Three habits for every page:**")
    w("- **Cards:** Format > Callout value > **Display units = None** (otherwise 284,807 shows as 285K) and decimals as the "
      "measure's format.")
    w("- **Text measures** (headers, subtitles): either a **text box > + Value** (type the measure name), or a Card with the "
      "callout font at 10-11 pt and word wrap on. Subtitles of a visual: Format > Title > Subtitle > **fx** > Field value = the "
      "text measure.")
    w("- **Bar and column charts sort by value by default.** Where the guide says *sort by the axis*: More options (...) > "
      "**Sort axis** > the axis field, then **Sort ascending**.\n")

    w("### Page 1 - Executive overview\n")
    w("Header (text box): *Executive overview - historical labels for the whole file, and the model's alerts in the test window only*.\n")
    w("**Group A - Whole file, 2 days (actual labels).** Draw a rectangle behind four **Card** visuals:")
    w(f"- `Transactions` -> {v('Transactions')}; `Actual Fraud Transactions` -> {v('Actual Fraud Transactions')}; "
      f"`Fraud Rate` -> {v('Fraud Rate')}; `Labelled Fraud Value` -> {v('Labelled Fraud Value')} (title: *Labelled fraud value "
      "(gross, currency not stated)*).")
    w("- Below them the text measure `Duplicate Note` (text box + Value).\n")
    w("**Group B - Model, test window only (predictions).** A second rectangle with a visibly different border; at its top the "
      "text measure `Test Window Text`; below it three cards:")
    w(f"- `Test Alerts` -> {v('Test Alerts')} (title *Alerts - High band (predicted, for review)*), `Test Alerts Labelled Fraud` "
      f"-> {v('Test Alerts Labelled Fraud')}, `Test Genuine Payments Alerted` -> {v('Test Genuine Payments Alerted')}. "
      "Subtitle of the first card (fx > Field value): `Test Frauds Alerted Text`.")
    w(f"- Never place a prediction card in Group A: {v('Test Alerts')} alerts must never be read against "
      f"{v('Actual Fraud Transactions')} whole-file frauds.\n")
    w("**Hourly pattern over the 2 days** - two **Line charts** stacked vertically, same width:")
    w("- Top: X = `dim_hour[elapsed_hour]` (X-axis type **Continuous**), Y = `Transactions`, line colour grey. Title "
      "*Transactions per hour*.")
    w(f"- Bottom: same X, Y = `Actual Fraud Transactions (0 if none)`, line colour orange `{FRAUD}`; tooltip `Fraud Bursts (0 if "
      "none)`. (The plain count is BLANK for an hour with transactions but no fraud, and a line chart skips a BLANK point, so "
      "the line would jump across those hours.) Title *Labelled frauds per hour (bursts in the tooltip)*. Analytics pane: two "
      "**X-axis constant lines** at "
      f"**{f['val_start']:.2f}** (*validation starts*) and **{f['test_start']:.2f}** (*test window starts*).")
    w("- Do **not** use the 'line and clustered column' chart (two y-axes) or the Analytics trend/forecast lines: two days "
      "cannot show a trend.\n")
    w("**Fraud vs legitimate amounts** - a **Table**: `fact_transactions[actual_class]`, `Transactions`, `Median Amount`, "
      "`Average Amount`. Subtitle: *A few large frauds pull the average up; the median is the typical amount.*")
    w(f"- Fraud row: median {v('Median Amount', actual=[1])}, average {v('Average Amount', actual=[1])}; legitimate row: "
      f"median {v('Median Amount', actual=[0])}, average {v('Average Amount', actual=[0])}.")
    w("- **Edit interactions (cards stay fixed):** select the top line chart, then Format > **Edit interactions**, and click "
      "the **None** icon on every card and text box of Group A and Group B. Repeat for the bottom line chart and for the "
      "amount table. Clicking an hour or a label row would otherwise silently re-filter cards titled *whole file* or *test "
      "window only*.\n")

    w("### Page 2 - Transaction analysis\n")
    w("Header: *Transaction analysis - all rows, historical labels; amount bands have unequal widths*.")
    w("Slicers (max 3, one row): `dim_hour[day_label]`, `dim_amount_band[amount_band]` and `fact_transactions[copy_status]`. "
      "Leave all three on **All** while you check this page; pick *Original record* in copy_status to see the figures without "
      "the duplicate copies. Everything else goes in the Filters pane.\n")
    w("1. **Clustered bar chart** - *Where the frauds are vs where the money is*: Y = `dim_amount_band[amount_band]`, X = "
      "`Share of Labelled Frauds` and `Share of Labelled Fraud Value` (two measures, no legend field). **Sort by the axis, "
      f"ascending** (first bar *0 (zero)*). Check: band >1,000 holds {v('Share of Labelled Frauds', amount_band=[8])} of labelled "
      f"frauds but {v('Share of Labelled Fraud Value', amount_band=[8])} of labelled fraud value.")
    w(f"2. **Column chart** - *Fraud rate by amount band*: X = amount band, Y = `Fraud Rate` (orange), tooltips `Actual Fraud "
      f"Transactions`, `Fraud Bursts`, `Fraud Lift vs All Amount Bands`. **Sort by the axis, ascending.** Bars resting on few "
      f"frauds are unstable - the tooltip shows how few. Check: band 0 (zero) {v('Fraud Rate', amount_band=[1])}.")
    w("3. **Clustered column chart** - *Labelled frauds and fraud bursts by hour of day (assumed clock)*: X = "
      "`dim_hour[clock_label_assumed]`, Y = `Actual Fraud Transactions (0 if none)` and `Fraud Bursts (0 if none)` (with the "
      "day slicer on one day, an hour without fraud then shows 0 instead of disappearing). **Sort by the axis, ascending** "
      f"(first column 00:00). Check: 11:00 has {v('Actual Fraud Transactions (0 if none)', hour_of_day=[11])} labelled frauds "
      f"but only {v('Fraud Bursts (0 if none)', hour_of_day=[11])} bursts - one attack can make an hour look risky.")
    w("4. **Table** - *Phase 3 segments - training rows only, not affected by slicers*: `eda_segments_training` columns segment, "
      "transactions, frauds, lift, lift_robust_low, lift_robust_high, verdict. Format > Edit interactions: set every slicer to "
      "**None** for this table.")
    w("5. **Table** - *Largest labelled frauds*: `fact_transactions` transaction_id, amount, `dim_hour[day_hour_label]`; "
      "visual filters `fact_transactions[actual_class]` = Fraud (actual label) and `transaction_id` **Top N = 10, by value = "
      "`Total Amount`**. (A plain top-10 by amount would show no fraud at all.)\n")

    w("### Page 3 - Financial risk analysis (test window)\n")
    w("**Page filter** (Filters pane > Filters on this page): `dim_part[time_split_part]` = **test**. Header: the text measure "
      "`Test Window Text`. All values here are predictions or labelled values in the test window.\n")
    w(f"1. **Matrix** - *Risk bands*: Rows = `dim_risk_band[risk_band]` (visual filter `dim_risk_band[is_scored]` = 1), Values = "
      "`Transactions`, `Band per 1000 Scored`, `Actual Fraud Transactions`, `Fraud Bursts`, `Labelled Fraud Value`, `Legitimate "
      f"Transactions`. Check High row: {v('Transactions', part=['test'], band=['High'])} transactions, "
      f"{v('Band per 1000 Scored', part=['test'], band=['High'])} per 1,000, {v('Actual Fraud Transactions', part=['test'], band=['High'])} "
      f"labelled frauds, {v('Labelled Fraud Value', part=['test'], band=['High'])} labelled fraud value. Medium is a descriptive watch "
      "list - show no verdict word on it.")
    w("2. **100% stacked bar chart** - *What each band holds*: Y = `band_mix_metric[metric]`, Legend = `dim_risk_band[risk_band]`, "
      "X = `Band Mix Value`; visual filter is_scored = 1; data labels off; colours per band as in step 8; subtitle (fx) = "
      f"`High Band Takeaway` (it should read: *{v('High Band Takeaway', **test)}*).")
    w("3. **Cards** - `Share of Labelled Fraud Value Alerted` (title *Labelled fraud value in alerted transactions - reachable "
      f"only if held*) -> {v('Share of Labelled Fraud Value Alerted', **test)}; `Genuine Payments per Alerted Fraud` -> "
      f"{v('Genuine Payments per Alerted Fraud', **test)}; `Alerts per 1000 Scored` -> {v('Alerts per 1000 Scored', **test)}.")
    action_b = tables["risk_exposure"].loc[tables["risk_exposure"]["action_code"] == "B", "action"].iloc[0]
    w("4. **Line chart** - *Labelled fraud value reachable: hold vs review after the payment*: X = `risk_exposure[review_minutes]` "
      f"(X-axis type **Categorical**), Y = `Exposure Share` (B, aqua `{SERIES[0]}`) and `Hold Share (A)` (grey, dashed - a flat "
      f"reference); visual filters `risk_exposure[action]` = *{action_b}* and `risk_exposure[budget_per_1000]` = {hb}. Subtitle "
      f"(fx) = `Exposure Range Text`. Check: A = "
      f"{v('Hold Share (A)', cols={('risk_exposure', 'action'): [action_b], ('risk_exposure', 'budget_per_1000'): [f['high_budget']]}, **test)}"
      f" at every point; B at 0 minutes = {v('Exposure Share', cols={('risk_exposure', 'action'): [action_b], ('risk_exposure', 'budget_per_1000'): [f['high_budget']], ('risk_exposure', 'review_minutes'): [0]}, **test)}. "
      "Never add A and B, never call them 'saved' or 'loss avoided'.\n")

    w("### Page 4 - Model performance\n")
    w("Header: *Model performance - the chosen model on the chronological test window (reported once); the comparison of "
      "candidates is on validation, where the choice was made*.\n")
    w(f"1. **Cards, group 'Ranking (all thresholds)'**: `Test PR-AUC` -> {v('Test PR-AUC')} (subtitle fx `Test PR-AUC Interval Text`; "
      f"add a small card `Test No-Skill PR-AUC` -> {v('Test No-Skill PR-AUC')}, the value a useless model would get); `Test ROC-AUC` "
      f"-> {v('Test ROC-AUC')} (subtitle `Test ROC-AUC Interval Text`).")
    w(f"2. **Cards, group 'At the High band ({hb} per 1,000)'**: `Test Precision` -> {v('Test Precision')}, `Test Recall` -> "
      f"{v('Test Recall')}, `Test F1` -> {v('Test F1')} (subtitles: the matching *Interval Text* measures). No accuracy card.")
    w("3. **Matrix** - *Confusion matrix (test, High band)*: Rows = `confusion_matrix_test[actual]` (title *Actual - historical "
      "label*), Columns = `confusion_matrix_test[predicted]` (*Predicted - model alert*), Values = `CM Count` and `CM Row Share`; "
      "visual filter `dim_operating_point[operating_point]` = *2 alerts per 1,000 (High band)*. No colour scale (the big TN cell "
      "would drown the rest).")
    w("4. **Bar chart** - *Validation PR-AUC by candidate (the comparison that chose the model)*: Y = "
      "`model_comparison_validation[model_label]`, X = `Validation PR-AUC` (sorted by value, descending - the default); bar colour: "
      "Format > Bars > Colors > fx > Format style *Field value* = `Chosen Bar Colour`. Tooltips `Validation PR-AUC Low`/`High`. "
      f"Subtitle: *Rule fixed before the results: best validation PR-AUC; a simpler family wins if it is shown to be within "
      f"{f['margin']:g}. Overlapping intervals - no clear winner is claimed.* (Optional: Analytics pane error bars with the "
      "Low/High measures.)")
    w("5. **Matrix** - *Test ranking metrics: chosen model vs the V14-only baseline (and the random split - optimistic)*: Rows = "
      "`model_metrics[model_label]`, Columns = `model_metrics[metric]`, Values = `Model Metric`; visual filters "
      "`model_metrics[evaluation_set]` is *Test, chronological - reported once* or *Test, random split - optimistic, different "
      "rows*, and `dim_operating_point[operating_point]` is *Ranking (all thresholds)*. Grey out the random-split row: Format > "
      "Cell elements > Font colour > fx > Field value = `Metric Font Colour`. The no-skill reference is the card in item 1.")
    w("6. **Line chart** - *Precision-recall curve*: X = `curve_points[x]` (Continuous, 0-1), Y = `Curve Y`, Legend = "
      "`curve_points[evaluation_set]`; visual filter `curve_points[curve]` = *Precision-recall (interpolated)*. Subtitle: "
      "*Interpolated precision; the PR-AUC card shows average precision.*\n")

    w("### Page 5 - Alert operations (test window)\n")
    w("Page filter `dim_part[time_split_part]` = test. Header: *What an analyst team would see - alerts are predictions, the "
      "historical label is shown for evaluation only*.")
    w(f"1. **Card** `Test Alerts` -> {v('Test Alerts')} (= the rows of the list), then a **Table** - *Alert list*: "
      "`alert_queue_test[arrival_order]`, `fact_transactions[transaction_id]`, `fact_transactions[amount]`, "
      "`fact_transactions[risk_score]` (rename *Risk score (ranking only, not a probability)*, format 0.000000), "
      f"`fact_transactions[actual_class]` (rename *{ds.VISUAL_TITLES[('fact_transactions', 'actual_class')]}* - next to the score, "
      "so it is visible without scrolling), `alert_queue_test[minutes_to_review_end_chosen_policy]`, "
      "`alert_queue_test[top_reasons]`. Totals **off**. Sort by risk score, descending.")
    w("2. **Two line charts** against the budget's 99% range: X = `dim_hour[elapsed_hour]`, Y = `Control Rows in Band` "
      f"(aqua `{SERIES[0]}`, markers on), `Control Expected` (grey), `Control Low 99` and `Control High 99` (grey, dashed). Chart "
      "one: visual filter `dim_risk_band[risk_band]` = High, title *High band: alerts per hour*. Chart two: Medium, title "
      "*Medium band (watch list, not alerts): transactions per hour*.")
    w(f"3. **Line chart** - *Fraud reviews finished within 30 minutes*: X = `risk_queue_replay[capacity_per_hour]` (Categorical), "
      "Y = `Queue Frauds Reviewed in 30 min`, Legend = `risk_queue_replay[policy]`. Subtitle (fx) = `Queue Denominator Text`; "
      f"add to the title *Policy chosen on validation at {f['queue_capacity']} reviews per hour: {f['queue_policy']}*.")
    w("4. **Edit interactions:** select each control chart and the alert list in turn, Format > **Edit interactions**, and "
      "set the queue chart and the `Test Alerts` card to **None**. The queue replay has no link to hours or to single alerts, "
      "so a click would change its subtitle (the denominator) but not its lines. Clicking an hour on a control chart may still "
      "filter the alert list - that is a useful drill-down.\n")

    w("### Checks pages (hidden - for step 10 only)\n")
    w("Some CHECK values are not on a presentation page. Add three small pages, then right-click each tab > **Hide page** "
      "before presenting:")
    w("- **Checks** (no filters at all): cards `Fraud Bursts`, `Labelled Frauds Not Alerted (FN)`, and `Actual Fraud Transactions` "
      "with a visual filter `fact_transactions[copy_status]` = Original record.")
    w("- **Checks - validation** (page filter `dim_part[time_split_part]` = validation): cards `Alerts (High Band)` and "
      "`Alerted Labelled Frauds (TP)`.")
    w("- **Checks - test** (page filter = test): card `Hold Share (A)`.\n")

    # ---------------- checks ----------------
    w("## Step 10 - CHECK table (fill in the last column)\n")
    w("Every value below was computed in Python with the measure's own filter rules, and the number rows were compared by the "
      "tests with the earlier phases' results. Read each value exactly where the second column says (hover for tooltips; allow "
      "for Indian digit grouping). A different value means a relationship, filter or measure is wrong - fix it before trusting "
      "the page. The same table is in `dashboard/check_values.csv`.\n")
    rows = [[r.page, r.where, f"`{r.measure}`", r.expected_display, r.note, ""] for r in check_table.itertuples()]
    w(_table(rows, ["Page", "Where to read it", "Measure", "Expected", "Note", "Observed in Power BI"]))
    w(f"\nWhy the TRAP row matters: a measure that tested a blank prediction column instead of the band dimension would show "
      f"**{f['unscored_train_frauds'] + f['unscored_copy_frauds'] + int(v.raw('Labelled Frauds Not Alerted (FN)'))}** missed "
      f"frauds there: the {f['unscored_train_frauds']} training-period frauds and the {f['unscored_copy_frauds']} duplicate-copy "
      f"frauds that were never scored, plus the {v('Labelled Frauds Not Alerted (FN)')} real misses.\n")

    w("## Step 11 - Save and screenshot\n")
    w("- Save as `dashboard/fraud_dashboard.pbix`. Optionally File > Save as > *Power BI project (.pbip)* for a text-based copy "
      "that git can diff (check its size before committing: the data is inside).")
    w("- Take real screenshots of each page into `dashboard/screenshots/` - only those may be called Power BI screenshots.\n")

    # ---------------- presenting ----------------
    w("## Presenting this dashboard (interview notes)\n")
    w("**One takeaway per page** (numbers from the measures and the Phase 5 intervals):")
    w(f"1. Fraud is rare: {v('Actual Fraud Transactions')} of {v('Transactions')} transactions ({v('Fraud Rate')}), worth "
      f"{v('Labelled Fraud Value')} in labelled value; typical fraud amounts are small (median {v('Median Amount', actual=[1])}).")
    w(f"2. Count and money disagree: the >1,000 band holds {v('Share of Labelled Frauds', amount_band=[8])} of labelled frauds but "
      f"{v('Share of Labelled Fraud Value', amount_band=[8])} of their value. Frauds cluster: {100 * f['frauds_in_big_bursts_share']:.1f}% "
      f"of them sit in bursts of 5 or more ({v('Fraud Bursts')} bursts, {f['bursts_multi']} with 2 or more frauds).")
    w(f"3. In the test window the High band ({v('Alerts per 1000 Scored', **test)} alerts per 1,000) held "
      f"{v('Test Alerts Labelled Fraud')} of {v('Test Actual Frauds')} labelled frauds and "
      f"{v('Share of Labelled Fraud Value Alerted', **test)} of their value (95% interval {ci['fraud_value_caught_pct']['low']:.0f}%"
      f"-{ci['fraud_value_caught_pct']['high']:.0f}%) - reachable only by holding payments; a review after the payment reaches at "
      f"most {v('Review Share at 0 Minutes (B)', **test)}.")
    w(f"4. On the test window the model reached PR-AUC {v('Test PR-AUC')} ({v('Test PR-AUC Low')}-{v('Test PR-AUC High')}; "
      f"no-skill {v('Test No-Skill PR-AUC')}), precision {v('Test Precision')} ({ci['precision']['low']:.3f}-{ci['precision']['high']:.3f}) "
      f"and recall {v('Test Recall')} ({ci['recall']['low']:.3f}-{ci['recall']['high']:.3f}) at {hb} alerts per 1,000 - "
      f"intervals resting on only {v('Test Fraud Bursts')} attack bursts.\n")
    w("**90-second walkthrough:** scope first (whole file vs test window) -> the hourly pattern and where validation/test begin -> "
      "count vs money by amount band -> the High band and what it holds -> hold vs review -> model cards with intervals -> the "
      "confusion matrix -> what the dashboard cannot show.\n")
    w("**Likely questions:**\n")
    med = f["medium_window"]
    outside = "; ".join(f"hour {h}: {a} against a lower limit of {lo}" for h, a, lo, _ in f["medium_outside_hours"]) or "none"
    roc_example = (f" On validation our isolation forest had ROC-AUC {f['iso_roc']:.3f} but PR-AUC {f['iso_pr']:.3f}."
                   if f["iso_roc"] is not None else "")
    qa = [
        ("Why does page 1 show more frauds than page 4?",
         f"Page 1 is the whole file ({v('Actual Fraud Transactions')} labelled frauds, including duplicate copies). The model was "
         f"scored out-of-sample only on validation and test, and the test window (elapsed hours {f['test_start']:.1f}-"
         f"{f['test_end']:.1f}) holds {v('Test Actual Frauds')} labelled frauds."),
        ("Why is there no accuracy card?",
         f"A system that never alerts is {100 * f['acc_never']:.2f}% accurate on the test window; the model is "
         f"{100 * f['acc_model']:.2f}%. Accuracy hides everything that matters on rare events."),
        ("Is a precision of about one half acceptable?",
         f"Of {v('Test Alerts')} alerts, {v('Test Alerts Labelled Fraud')} were labelled fraud and {v('Test Genuine Payments Alerted')} "
         f"genuine: {v('Genuine Payments per Alerted Fraud', **test)} false alarms per fraud found, at a fixed review budget of "
         f"{hb} per 1,000. Whether that is acceptable depends on review cost - the dashboard shows the trade-off, it does not decide it."),
        ("Why PR-AUC rather than ROC-AUC as the headline?",
         "ROC-AUC measures false alarms as a share of all genuine rows, so even a tiny false-positive rate can mean as many false "
         f"alarms as frauds found, and a model can score a high ROC-AUC while its top alerts are poor.{roc_example} PR-AUC's "
         f"no-skill value is the fraud rate ({v('Test No-Skill PR-AUC')} on test, {ds.format_value(f['val_no_skill'], '0.0000')} on "
         f"validation), so {v('Test PR-AUC')} is meaningful. A useless model scores 0.5 ROC-AUC whatever the fraud rate."),
        ("Validation and test PR-AUC are almost identical - suspicious?",
         f"Validation {f['chosen_val_pr']:.3f} vs test {v('Test PR-AUC')}: a coincidence. The test interval "
         f"({v('Test PR-AUC Low')} to {v('Test PR-AUC High')}) rests on only {v('Test Fraud Bursts')} attack bursts."),
        ("Is the chosen model clearly the best?",
         f"No - on validation it scored {f['chosen_val_pr']:.3f} ({f['chosen_val_low']:.3f}-{f['chosen_val_high']:.3f}); the runner-up "
         f"({f['runner_label']}) {f['runner_pr']:.3f} ({f['runner_low']:.3f}-{f['runner_high']:.3f}). The intervals overlap; a rule fixed "
         "before the results made the choice."),
        ("What does the Medium control chart on page 5 show?",
         f"The Medium band is a watch list, not alerts. In all {f['medium_below']} of {f['medium_hours']} test hours it held fewer "
         f"transactions than its budget predicts, and one hour fell below its 99% range ({outside}). Over the whole window the "
         f"Phase 6 report gives {med['alerts']} rows against {med['expected']:.0f} expected (99% range {med['low']}-{med['high']}). "
         "With one daytime and one evening window, a time-of-day effect cannot be told apart from drift - a bank would "
         "investigate, not conclude."),
        ("Is the risk score a probability?",
         "No. No calibration step was done, so only its order is used: it sorts the alert list and defines the bands. It is never "
         "summed, averaged or shown as a percentage."),
        ("Why CSV files instead of the database?",
         "A static, versioned snapshot that anyone can rebuild with one command. A production version would connect Power BI to "
         "the PostgreSQL database (Phase 4) with scheduled refresh; that run is still pending."),
        ("How were the numbers verified?",
         f"In three layers. (1) The test suite: {cov['number_with_oracle']} of the {cov['number_measures']} number-returning "
         f"measures and all {cov['text_measures']} text measures have a pandas twin written to apply the same filters and to "
         "return BLANK where DAX does; the CHECK values are compared with the EDA summary, the model and risk results and the SQL "
         "outputs; and lint rules read the DAX text itself (look-up filters equal their twin's, every fixed scope removes its "
         "whole dimension, no number is printed or divided while it can be BLANK). (2) The measures were run as DAX queries "
         "in Power BI Desktop's engine against the real model and compared with the twins under hundreds of filter states. "
         "That run found what the twins could not see - clicking a band row turned 'Alerts per 1000 Scored' into 1000 "
         "because the label's sort column kept its filter, and empty counts showed as gaps in sentences and as BLANK instead "
         "of 0 in ratios; all were fixed and are now covered by regression tests. (3) The CHECK table, read from the visuals "
         "of the finished report."),
    ]
    for q, a in qa:
        w(f"- **{q}** {a}")
    w("")

    w("## What the dashboard cannot show\n")
    w("- Customers, merchants, locations or devices - the data has no such fields (V1-V28 are anonymised components).")
    w("- No 'money saved' or 'loss avoided' figure - amounts are labelled, gross values in an unstated currency; recoveries "
      "are unknown.")
    w("- A trend - two days of data; hours use an assumed clock (elapsed time from the first transaction).")
    w(f"- Model results outside the validation and test windows (elapsed hours {f['val_start']:.1f}-{f['test_end']:.1f}, daytime "
      "and evening, no night rows) or for the whole file. Validation results appear only as the evidence used to choose the "
      "model and the bands.")
    w("- Calibrated probabilities - the risk score is a ranking only.\n")

    w("## Troubleshooting\n")
    w("- *DataSource.Error: could not find file* -> the `ExportFolder` parameter is wrong or lacks the final backslash.")
    w("- A card shows 285K or 60.13K -> Format > Callout value > Display units = **None**.")
    w("- A card shows a much larger number than the CHECK table -> a relationship is missing or two-way, or a measure was created "
      "on a filtered visual. Compare with the relationship list in step 5.")
    w("- A chart shows 'Sum of ...' -> that column was not set to Summarize by = **None** (step 6), or a column was used instead of a "
      "measure.")
    w("- Bars or columns in the wrong order -> More options > Sort axis > the axis field, ascending; labels sorting 10 before 2 "
      "-> the Sort by column step was skipped.")
    w("- A look-up measure shows BLANK -> two or more rows match; check the visual filters listed for that visual.")
    w("- Text invisible on navy -> step 8's checklist; format that element by hand.")
    return "\n".join(out) + "\n"


def write_all(tables: dict, src: dict) -> list[Path]:
    """Write the guide, DAX, M, CHECK and theme files; return their paths."""
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    measures = ds.build_measures(src["model_results"]["deployed"]["model_name"])
    specs = ds.column_specs(tables)
    check_table = ds.evaluate_checks(tables, measures)
    out = check_table.copy()
    out["observed_in_power_bi"] = ""
    out.to_csv(CHECK_PATH, index=False, encoding="utf-8", lineterminator="\n")
    DAX_PATH.write_text(build_dax_doc(measures, coverage(measures, check_table)), encoding="utf-8")
    M_PATH.write_text(build_m_doc(tables, specs), encoding="utf-8")
    band = dict(zip(tables["dim_risk_band"]["risk_band"], tables["dim_risk_band"]["colour_hex"]))
    THEME_PATH.write_text(json.dumps(theme(band), indent=2), encoding="utf-8")
    GUIDE_PATH.write_text(build_guide(tables, src, specs, measures, check_table), encoding="utf-8")
    return [GUIDE_PATH, DAX_PATH, M_PATH, CHECK_PATH, THEME_PATH]
