"""
Phase 7/8: write the dashboard's report pages (guide step 9) as Power BI project files (PBIR, text-based report format).

    python scripts/powerbi/build_report_pages.py plan [--out DIR]   # build in memory, print a summary; --out writes a copy
    python scripts/powerbi/build_report_pages.py write               # write into dashboard/fraud_dashboard.Report (Power BI CLOSED)

Every page, visual, field, filter, sort, colour and "Edit interactions" setting comes from guide step 9
(dashboard/powerbi_dashboard_guide.md). Labels (operating points, evaluation sets, curve names, actions...) are read from
the exports, measures' home tables from src/dashboard_spec.py and column types from the model's TMDL files, so nothing is
retyped by hand. Power BI must be closed while writing: it keeps its own copy and would overwrite the files on its next save.

Format notes learned while building (see scripts/powerbi/README.md): categoryAxis.axisType stores 'Scalar'/'Categorical'
(the UI says 'Continuous'); the base theme makes lines smooth, so each line chart sets lineChartType 'linear'; reference-line
labels need dataLabelShow; literal types must follow the model's dataType; Power BI adds `active: true` to grouping fields.
"""
import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys

import pandas as pd

PROJECT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src import dashboard_spec as ds  # noqa: E402

EXPORTS = PROJECT / "dashboard" / "exports"
T = {p.stem: pd.read_csv(p) for p in EXPORTS.glob("*.csv")}
MODEL = json.loads((PROJECT / "reports" / "model_results.json").read_text(encoding="utf-8"))["deployed"]["model_name"]
MEASURES = {m.name: m for m in ds.build_measures(MODEL)}

SCHEMA_VC = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.16.0/schema.json"
SCHEMA_PAGE = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.2.0/schema.json"
SCHEMA_PAGES = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.1.0/schema.json"

# colours (dashboard_docs / guide step 8)
FRAUD, GREY, AQUA, NOT_SCORED = "#e76624", "#7d8aa0", "#00a888", "#5b6b85"
BAND_COLOURS = {"High": "#cce3fd", "Medium": "#6aabf1", "Low": "#2370cd", "Not scored": NOT_SCORED}

EXISTING_PAGE = "b91a981e6a0db9b5d24b"           # page 1, created by Power BI (renamed 'Executive overview' by the user)
EXISTING_HEADER = "34957558b2ba068e0a28"         # the user's header text box on page 1 (rewritten: text fixed, moved)


def hexid(*parts) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:20]


# ---------------------------------------------------------------- expression helpers
def L(value):
    """A PBIR literal expression."""
    if isinstance(value, bool):
        v = "true" if value else "false"
    elif isinstance(value, str):
        v = "'" + value.replace("'", "''") + "'"
    elif isinstance(value, int):
        v = f"{value}L"
    else:
        v = f"{float(value)!r}D"
    return {"expr": {"Literal": {"Value": v}}}


def lit_value(value, column_is_int: bool):
    if isinstance(value, str):
        return {"Literal": {"Value": "'" + value.replace("'", "''") + "'"}}
    return {"Literal": {"Value": f"{int(value)}L" if column_is_int else f"{float(value)!r}D"}}


def col(table, column):
    return {"Column": {"Expression": {"SourceRef": {"Entity": table}}, "Property": column}}


def meas(name):
    m = MEASURES[name]
    return {"Measure": {"Expression": {"SourceRef": {"Entity": m.table}}, "Property": name}}


def proj(field, display=None):
    inner = field.get("Measure") or field.get("Column")
    entity, prop = inner["Expression"]["SourceRef"]["Entity"], inner["Property"]
    p = {"field": field, "queryRef": f"{entity}.{prop}", "nativeQueryRef": prop}
    if display:
        p["displayName"] = display
    return p


def qref(field):
    inner = field.get("Measure") or field.get("Column")
    return f'{inner["Expression"]["SourceRef"]["Entity"]}.{inner["Property"]}'


def colour(hex_):
    return {"solid": {"color": L(hex_)}}


TMDL = PROJECT / "dashboard" / "fraud_dashboard.SemanticModel" / "definition" / "tables"


def model_types():
    """dataType of every column as Power BI's model declares it (TMDL), e.g. {('risk_exposure', 'budget_per_1000'): 'double'}."""
    out = {}
    for f in TMDL.glob("*.tmdl"):
        table, current = f.stem, None
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*column '?([^'=]+?)'?\s*$", line)
            if m:
                current = m.group(1).strip()
            m = re.match(r"\s*dataType:\s*(\w+)", line)
            if m and current:
                out[(table, current)] = m.group(1)
                current = None
    return out


MODEL_TYPES = model_types()


def is_int_column(table, column):
    return MODEL_TYPES[(table, column)] == "int64"


def cat_filter(name, table, column, values, ordinal=0):
    """A basic (Categorical) filter: column IN values."""
    is_int = is_int_column(table, column)
    alias = table[0]
    return {
        "name": name, "ordinal": ordinal, "type": "Categorical", "howCreated": "User",
        "field": col(table, column),
        "filter": {"Version": 2, "From": [{"Name": alias, "Entity": table, "Type": 0}],
                   "Where": [{"Condition": {"In": {
                       "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": alias}}, "Property": column}}],
                       "Values": [[lit_value(v, is_int)] for v in values]}}}]},
    }


def topn_filter(name, table, column, n, by_measure):
    m = MEASURES[by_measure]
    return {
        "name": name, "type": "TopN", "howCreated": "User", "field": col(table, column),
        "filter": {"Version": 2, "From": [
            {"Name": "subquery", "Expression": {"Subquery": {"Query": {
                "Version": 2, "From": [{"Name": "f", "Entity": table, "Type": 0}],
                "Select": [{"Column": {"Expression": {"SourceRef": {"Source": "f"}}, "Property": column}, "Name": "field"}],
                "OrderBy": [{"Direction": 2, "Expression": {"Measure": {"Expression": {"SourceRef": {"Source": "f"}},
                                                                        "Property": by_measure}}}],
                "Top": n}}}, "Type": 2},
            {"Name": "f", "Entity": table, "Type": 0}],
            "Where": [{"Condition": {"In": {
                "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "f"}}, "Property": column}}],
                "Table": {"SourceRef": {"Source": "subquery"}}}}}]},
    } if m.table == table else None


# ---------------------------------------------------------------- visuals
class Page:
    def __init__(self, key, title, page_filters=(), hidden=False, name=None):
        self.key, self.title, self.hidden = key, title, hidden
        self.name = name or hexid("page", key)
        self.visuals, self.filters, self.interactions = [], list(page_filters), []
        self.z = 0

    def add(self, key, vtype, x, y, w, h, roles=None, objects=None, vco=None, filters=None, sort=None, z=None):
        self.z += 1000
        if vtype == "lineChart":                   # the base theme (Fluent2) draws smooth curves; counts need straight lines
            objects = dict(objects or {})
            objects["lineStyles"] = [{"properties": {"lineChartType": L("linear")}}] + list(objects.get("lineStyles", []))
        name = EXISTING_HEADER if (self.name == EXISTING_PAGE and key == "header") else hexid(self.key, key)
        visual = {"visualType": vtype}
        if roles:
            grouping = {"Category", "Rows", "Columns"} | ({"Values"} if vtype == "slicer" else set())
            roles = {r: [{**p_, "active": True} if r in grouping and "Column" in p_["field"] else p_ for p_ in ps]
                     for r, ps in roles.items()}             # Power BI's own form when it saves (verified by diff)
            visual["query"] = {"queryState": {r: {"projections": ps} for r, ps in roles.items()}}
            if sort:
                visual["query"]["sortDefinition"] = {"sort": [{"field": f, "direction": d} for f, d in sort]}
        if objects:
            visual["objects"] = objects
        if vtype not in ("textbox",):             # the themes switch on an automatic subtitle listing raw field names
            vco = dict(vco or {})
            vco.setdefault("subTitle", [{"properties": {"show": L(False)}}])
        if vco:
            visual["visualContainerObjects"] = vco
        visual["drillFilterOtherVisuals"] = True
        container = {"$schema": SCHEMA_VC, "name": name,
                     "position": {"x": x, "y": y, "z": self.z if z is None else z, "height": h, "width": w,
                                  "tabOrder": self.z if z is None else z},
                     "visual": visual}
        if filters:
            container["filterConfig"] = {"filters": filters}
        self.visuals.append((key, container))
        return name

    def no_filter(self, sources, targets):
        for s in sources:
            for t in targets:
                self.interactions.append({"source": s, "target": t, "type": "NoFilter"})

    def page_json(self):
        p = {"$schema": SCHEMA_PAGE, "name": self.name, "displayName": self.title, "displayOption": "FitToPage",
             "height": 1080, "width": 1920}
        if self.filters:
            p["filterConfig"] = {"filters": self.filters}
        if self.interactions:
            p["visualInteractions"] = self.interactions
        if self.hidden:
            p["visibility"] = "HiddenInViewMode"
        return p


def title(text, size=12):
    return {"title": [{"properties": {"show": L(True), "text": L(text), "titleWrap": L(True), "fontSize": L(size)}}]}


def subtitle_measure(measure, text_title=None):
    vco = {"subTitle": [{"properties": {"show": L(True), "text": {"expr": meas(measure)}, "titleWrap": L(True)}}]}
    if text_title:
        vco.update(title(text_title))
    return vco


def subtitle_text(text, text_title=None):
    vco = {"subTitle": [{"properties": {"show": L(True), "text": L(text), "titleWrap": L(True)}}]}
    if text_title:
        vco.update(title(text_title))
    return vco


def textbox(page, key, text, x, y, w, h, size=16, bold=False, italic=False, frame=None):
    style = {"fontSize": f"{size}pt"}
    if bold:
        style["fontWeight"] = "bold"
    if italic:
        style["fontStyle"] = "italic"
    objects = {"general": [{"properties": {"paragraphs": [{"textRuns": [{"value": text, "textStyle": style}]}]}}]}
    vco = None
    if frame:
        vco = {"border": [{"properties": {"show": L(True), "color": colour(frame), "radius": L(6.0)}}],
               "background": [{"properties": {"show": L(True), "transparency": L(85.0)}}]}
    return page.add(key, "textbox", x, y, w, h, objects=objects, vco=vco, z=0 if frame else None)


def card(page, key, measure, x, y, w, h, card_title=None, sub=None, filters=None, text_measure=False, size=None):
    objects = {"labels": [{"properties": {"labelDisplayUnits": L(1.0), **({"fontSize": L(size)} if size else {})}}],
               "categoryLabels": [{"properties": {"show": L(not text_measure and not card_title)}}]}
    if text_measure:
        objects["wordWrap"] = [{"properties": {"show": L(True)}}]
    vco = {"title": [{"properties": {"show": L(False)}}]} if text_measure and not card_title else {}
    if card_title:
        vco.update(title(card_title, 11))
    if sub:
        vco.update(subtitle_measure(sub))
    return page.add(key, "card", x, y, w, h, roles={"Values": [proj(meas(measure))]}, objects=objects,
                    vco=vco or None, filters=filters)


def series_colours(fields_colours):
    return [{"properties": {"fill": colour(c)}, "selector": {"metadata": qref(f)}} for f, c in fields_colours]


# ---------------------------------------------------------------- the pages
def labels():
    op = T["dim_operating_point"].set_index("op_code")["operating_point"]
    mm = T["model_metrics"]
    ev = dict(zip(mm["eval_code"], mm["evaluation_set"]))
    cp = T["curve_points"]
    curve_label = cp.loc[cp["curve_code"] == "pr", "curve"].iloc[0]
    ex = T["risk_exposure"]
    action_b = ex.loc[ex["action_code"] == "B", "action"].iloc[0]
    high_budget = float(T["dim_risk_band"].set_index("risk_band").loc["High", "band_budget_per_1000"])
    rq = T["risk_queue_replay"]
    chosen_policy = rq.loc[rq["is_chosen_policy"] == 1, "policy"].iloc[0]
    capacity = int(rq.loc[rq["is_primary_capacity"] == 1, "capacity_per_hour"].iloc[0])
    dp = T["dim_part"].set_index("time_split_part")
    hours = {"val_start": float(dp.loc["validation", "first_elapsed_hour"]), "test_start": float(dp.loc["test", "first_elapsed_hour"])}
    return dict(op_ranking=op["ranking"], op_budget2=op["budget_2"], ev_time=ev["test_time"], ev_random=ev["test_random"],
                curve_label=curve_label, action_b=action_b, high_budget=high_budget, chosen_policy=chosen_policy,
                capacity=capacity, **hours)


def build():
    lb = labels()
    test_filter = lambda p: cat_filter(hexid(p, "part=test"), "dim_part", "time_split_part", ["test"])
    pages = []

    # ---------------- page 1
    p = Page("p1", "Executive overview", name=EXISTING_PAGE)
    textbox(p, "header", "Executive overview - historical labels for the whole file, and the model's alerts in the test "
            "window only", 20, 10, 1880, 55, size=18, bold=True)
    textbox(p, "groupA", "Whole file, 2 days (actual labels)", 20, 75, 935, 305, size=12, bold=True, frame=GREY)
    a = [card(p, f"a{i}", m, 35 + i * 228, 115, 215, 150,
              card_title="Labelled fraud value (gross, currency not stated)" if m == "Labelled Fraud Value" else None)
         for i, m in enumerate(["Transactions", "Actual Fraud Transactions", "Fraud Rate", "Labelled Fraud Value"])]
    a.append(card(p, "dupnote", "Duplicate Note", 35, 275, 905, 95, text_measure=True, size=11))
    textbox(p, "groupB", "Model, test window only (predictions)", 965, 75, 935, 305, size=12, bold=True, frame=AQUA)
    b = [card(p, "testwindow", "Test Window Text", 980, 110, 905, 60, text_measure=True, size=11)]
    b += [card(p, f"b{i}", m, 980 + i * 303, 180, 295, 190,
               card_title="Alerts - High band (predicted, for review)" if m == "Test Alerts" else None,
               sub="Test Frauds Alerted Text" if m == "Test Alerts" else None)
          for i, m in enumerate(["Test Alerts", "Test Alerts Labelled Fraud", "Test Genuine Payments Alerted"])]
    x_hour = col("dim_hour", "elapsed_hour")
    axis_cont = {"categoryAxis": [{"properties": {"axisType": L("Scalar")}}]}         # 'Continuous' in the UI
    top = p.add("line_tx", "lineChart", 20, 395, 1240, 330,
                roles={"Category": [proj(x_hour)], "Y": [proj(meas("Transactions"))]},
                objects={**axis_cont, "dataPoint": series_colours([(meas("Transactions"), GREY)])},
                vco=title("Transactions per hour"))
    ref_lines = [{"properties": {"show": L(True), "value": L(lb[k]), "displayName": L(label), "lineColor": colour(GREY),
                                 "style": L("dashed"), "dataLabelShow": L(True), "dataLabelText": L("Name"),
                                 "dataLabelColor": colour(GREY)}, "selector": {"id": str(i + 1)}}
                 for i, (k, label) in enumerate([("val_start", "validation starts"), ("test_start", "test window starts")])]
    bottom = p.add("line_fraud", "lineChart", 20, 735, 1240, 330,
                   roles={"Category": [proj(x_hour)], "Y": [proj(meas("Actual Fraud Transactions (0 if none)"))],
                          "Tooltips": [proj(meas("Fraud Bursts (0 if none)"))]},
                   objects={**axis_cont, "dataPoint": series_colours([(meas("Actual Fraud Transactions (0 if none)"), FRAUD)]),
                            "xAxisReferenceLine": ref_lines},
                   vco=title("Labelled frauds per hour (bursts in the tooltip)"))
    amounts = p.add("amounts", "tableEx", 1280, 395, 620, 300,
                    roles={"Values": [proj(col("fact_transactions", "actual_class")), proj(meas("Transactions")),
                                      proj(meas("Median Amount")), proj(meas("Average Amount"))]},
                    objects={"total": [{"properties": {"totals": L(False)}}]},
                    vco=subtitle_text("A few large frauds pull the average up; the median is the typical amount.",
                                      "Fraud vs legitimate amounts"))
    p.no_filter([top, bottom, amounts], a + b)
    pages.append(p)

    # ---------------- page 2
    p = Page("p2", "Transaction analysis")
    textbox(p, "header", "Transaction analysis - all rows, historical labels; amount bands have unequal widths",
            20, 10, 1880, 55, size=18, bold=True)
    slicers = [p.add(f"slicer{i}", "slicer", 20 + i * 400, 70, 380, 85,
                     roles={"Values": [proj(col(t, c), label)]},
                     objects={"data": [{"properties": {"mode": L("Dropdown")}}]})
               for i, (t, c, label) in enumerate([("dim_hour", "day_label", "Day"),
                                                  ("dim_amount_band", "amount_band", "Amount band"),
                                                  ("fact_transactions", "copy_status", "Copy status")])]
    band = col("dim_amount_band", "amount_band")
    p.add("bands_share", "clusteredBarChart", 20, 170, 620, 420,
          roles={"Category": [proj(band)], "Y": [proj(meas("Share of Labelled Frauds")), proj(meas("Share of Labelled Fraud Value"))]},
          vco=title("Where the frauds are vs where the money is"), sort=[(band, "Ascending")])      # theme order colours
    p.add("bands_rate", "clusteredColumnChart", 660, 170, 620, 420,
          roles={"Category": [proj(band)], "Y": [proj(meas("Fraud Rate"))],
                 "Tooltips": [proj(meas("Actual Fraud Transactions")), proj(meas("Fraud Bursts")),
                              proj(meas("Fraud Lift vs All Amount Bands"))]},
          objects={"dataPoint": [{"properties": {"fill": colour(FRAUD)}}] + series_colours([(meas("Fraud Rate"), FRAUD)])},
          vco=title("Fraud rate by amount band"), sort=[(band, "Ascending")])
    clock = col("dim_hour", "clock_label_assumed")
    p.add("hour_of_day", "clusteredColumnChart", 1300, 170, 600, 420,
          roles={"Category": [proj(clock)], "Y": [proj(meas("Actual Fraud Transactions (0 if none)")),
                                                  proj(meas("Fraud Bursts (0 if none)"))]},
          vco=title("Labelled frauds and fraud bursts by hour of day (assumed clock)"), sort=[(clock, "Ascending")])
    seg_cols = ["segment", "transactions", "frauds", "lift", "lift_robust_low", "lift_robust_high", "verdict"]
    segments = p.add("segments", "tableEx", 20, 610, 1180, 450,
                     roles={"Values": [proj(col("eda_segments_training", c)) for c in seg_cols]},
                     objects={"total": [{"properties": {"totals": L(False)}}]},
                     vco=title("Phase 3 segments - training rows only, not affected by slicers"),
                     sort=[(col("eda_segments_training", "segment"), "Ascending")])
    tid = col("fact_transactions", "transaction_id")
    p.add("largest", "tableEx", 1220, 610, 680, 450,
          roles={"Values": [proj(tid), proj(col("fact_transactions", "amount")), proj(col("dim_hour", "day_hour_label"))]},
          objects={"total": [{"properties": {"totals": L(False)}}]},
          vco=title("Largest labelled frauds"),
          filters=[cat_filter(hexid("p2", "largest", "class"), "fact_transactions", "actual_class", ["Fraud (actual label)"]),
                   topn_filter(hexid("p2", "largest", "topn"), "fact_transactions", "transaction_id", 10, "Total Amount")],
          sort=[(col("fact_transactions", "amount"), "Descending")])
    p.no_filter(slicers, [segments])
    pages.append(p)

    # ---------------- page 3
    p = Page("p3", "Financial risk (test window)", page_filters=[test_filter("p3")])
    card(p, "header", "Test Window Text", 20, 10, 1880, 60, text_measure=True, size=12)
    scored = lambda k: [cat_filter(hexid("p3", k, "scored"), "dim_risk_band", "is_scored", [1])]
    rb = col("dim_risk_band", "risk_band")
    p.add("bands", "pivotTable", 20, 85, 935, 340,
          roles={"Rows": [proj(rb)], "Values": [proj(meas(m)) for m in ("Transactions", "Band per 1000 Scored",
                 "Actual Fraud Transactions", "Fraud Bursts", "Labelled Fraud Value", "Legitimate Transactions")]},
          objects={"subTotals": [{"properties": {"rowSubtotals": L(False), "columnSubtotals": L(False)}}]},
          vco=title("Risk bands (predictions) - test window"), filters=scored("bands"), sort=[(rb, "Ascending")])
    p.add("mix", "hundredPercentStackedBarChart", 965, 85, 935, 340,
          roles={"Category": [proj(col("band_mix_metric", "metric"))], "Series": [proj(rb)], "Y": [proj(meas("Band Mix Value"))]},
          objects={"labels": [{"properties": {"show": L(False)}}],
                   "dataPoint": [{"properties": {"fill": colour(c)},
                                  "selector": {"data": [{"scopeId": {"Comparison": {"ComparisonKind": 0,
                                                                                     "Left": rb, "Right": {"Literal": {"Value": f"'{b_}'"}}}}}]}}
                                 for b_, c in BAND_COLOURS.items() if b_ != "Not scored"]},
          vco=subtitle_measure("High Band Takeaway", "What each band holds"), filters=scored("mix"),
          sort=[(col("band_mix_metric", "metric"), "Ascending")])
    for i, (m, t_) in enumerate([("Share of Labelled Fraud Value Alerted", "Labelled fraud value in alerted transactions - reachable only if held"),
                                 ("Genuine Payments per Alerted Fraud", None), ("Alerts per 1000 Scored", None)]):
        card(p, f"c{i}", m, 20 + i * 630, 440, 620, 150, card_title=t_)
    rm = col("risk_exposure", "review_minutes")
    p.add("exposure", "lineChart", 20, 605, 1880, 460,
          roles={"Category": [proj(rm)], "Y": [proj(meas("Exposure Share")), proj(meas("Hold Share (A)"))]},
          objects={"categoryAxis": [{"properties": {"axisType": L("Categorical")}}],
                   "dataPoint": series_colours([(meas("Exposure Share"), AQUA), (meas("Hold Share (A)"), GREY)]),
                   "lineStyles": [{"properties": {"lineStyle": L("dashed")}, "selector": {"metadata": qref(meas("Hold Share (A)"))}}]},
          vco=subtitle_measure("Exposure Range Text", "Labelled fraud value reachable: hold vs review after the payment"),
          filters=[cat_filter(hexid("p3", "exp", "action"), "risk_exposure", "action", [lb["action_b"]]),
                   cat_filter(hexid("p3", "exp", "budget"), "risk_exposure", "budget_per_1000", [lb["high_budget"]])],
          sort=[(rm, "Ascending")])
    pages.append(p)

    # ---------------- page 4
    p = Page("p4", "Model performance")
    textbox(p, "header", "Model performance - the chosen model on the chronological test window (reported once); the "
            "comparison of candidates is on validation, where the choice was made", 20, 10, 1880, 55, size=16, bold=True)
    textbox(p, "g1", "Ranking (all thresholds)", 20, 70, 930, 35, size=12, bold=True)
    textbox(p, "g2", f"At the High band ({lb['high_budget']:g} per 1,000)", 970, 70, 930, 35, size=12, bold=True)
    card(p, "prauc", "Test PR-AUC", 20, 105, 360, 185, sub="Test PR-AUC Interval Text")
    card(p, "noskill", "Test No-Skill PR-AUC", 390, 105, 200, 185, card_title="No-skill PR-AUC (a useless model)")
    card(p, "rocauc", "Test ROC-AUC", 600, 105, 350, 185, sub="Test ROC-AUC Interval Text")
    for i, m in enumerate(["Test Precision", "Test Recall", "Test F1"]):
        card(p, f"cls{i}", m, 970 + i * 313, 105, 303, 185, sub=f"{m} Interval Text")
    p.add("cm", "pivotTable", 20, 305, 600, 340,
          roles={"Rows": [proj(col("confusion_matrix_test", "actual"), "Actual - historical label")],
                 "Columns": [proj(col("confusion_matrix_test", "predicted"), "Predicted - model alert")],
                 "Values": [proj(meas("CM Count")), proj(meas("CM Row Share"))]},
          objects={"subTotals": [{"properties": {"rowSubtotals": L(False), "columnSubtotals": L(False)}}]},
          vco=title("Confusion matrix (test, High band)"),
          filters=[cat_filter(hexid("p4", "cm", "op"), "dim_operating_point", "operating_point", [lb["op_budget2"]])])
    ml = col("model_comparison_validation", "model_label")
    p.add("val_bars", "clusteredBarChart", 640, 305, 620, 340,
          roles={"Category": [proj(ml)], "Y": [proj(meas("Validation PR-AUC"))],
                 "Tooltips": [proj(meas("Validation PR-AUC Low")), proj(meas("Validation PR-AUC High"))]},
          objects={"dataPoint": [{"properties": {"fill": {"solid": {"color": {"expr": meas("Chosen Bar Colour")}}}},
                                  "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}}]},
          vco=subtitle_text("Rule fixed before the results: best validation PR-AUC; a simpler family wins if it is shown "
                            "to be within 0.05. Overlapping intervals - no clear winner is claimed.",
                            "Validation PR-AUC by candidate (the comparison that chose the model)"),
          sort=[(meas("Validation PR-AUC"), "Descending")])
    p.add("test_metrics", "pivotTable", 1280, 305, 620, 340,
          roles={"Rows": [proj(col("model_metrics", "model_label"))], "Columns": [proj(col("model_metrics", "metric"))],
                 "Values": [proj(meas("Model Metric"))]},
          objects={"subTotals": [{"properties": {"rowSubtotals": L(False), "columnSubtotals": L(False)}}],
                   "values": [{"properties": {"fontColor": {"solid": {"color": {"expr": meas("Metric Font Colour")}}}},
                               "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                            "metadata": qref(meas("Model Metric"))}}]},
          vco=title("Test ranking metrics: chosen model vs the V14-only baseline (and the random split - optimistic)"),
          filters=[cat_filter(hexid("p4", "tm", "ev"), "model_metrics", "evaluation_set", [lb["ev_time"], lb["ev_random"]]),
                   cat_filter(hexid("p4", "tm", "op"), "dim_operating_point", "operating_point", [lb["op_ranking"]])])
    cx = col("curve_points", "x")
    p.add("pr_curve", "lineChart", 20, 660, 1880, 405,
          roles={"Category": [proj(cx)], "Y": [proj(meas("Curve Y"))], "Series": [proj(col("curve_points", "evaluation_set"))]},
          objects={"categoryAxis": [{"properties": {"axisType": L("Scalar")}}]},
          vco=subtitle_text("Interpolated precision; the PR-AUC card shows average precision.", "Precision-recall curve"),
          filters=[cat_filter(hexid("p4", "pr", "curve"), "curve_points", "curve", [lb["curve_label"]])],
          sort=[(cx, "Ascending")])
    pages.append(p)

    # ---------------- page 5
    p = Page("p5", "Alert operations (test window)", page_filters=[test_filter("p5")])
    textbox(p, "header", "What an analyst team would see - alerts are predictions, the historical label is shown for "
            "evaluation only", 20, 10, 1880, 55, size=16, bold=True)
    alerts_card = card(p, "alerts", "Test Alerts", 20, 75, 300, 140, card_title="Alerts in the list (High band, test window)")
    alert_list = p.add("alert_list", "tableEx", 20, 225, 1100, 840,
                       roles={"Values": [proj(col("alert_queue_test", "arrival_order")),
                                         proj(col("fact_transactions", "transaction_id")),
                                         proj(col("fact_transactions", "amount")),
                                         proj(col("fact_transactions", "risk_score"), ds.VISUAL_TITLES[("fact_transactions", "risk_score")]),
                                         proj(col("fact_transactions", "actual_class"), ds.VISUAL_TITLES[("fact_transactions", "actual_class")]),
                                         proj(col("alert_queue_test", "minutes_to_review_end_chosen_policy")),
                                         proj(col("alert_queue_test", "top_reasons"))]},
                       objects={"total": [{"properties": {"totals": L(False)}}]},
                       vco=title("Alert list"), sort=[(col("fact_transactions", "risk_score"), "Descending")])
    ctl = {}
    for i, (band_, t_) in enumerate([("High", "High band: alerts per hour"),
                                     ("Medium", "Medium band (watch list, not alerts): transactions per hour")]):
        ys = ["Control Rows in Band", "Control Expected", "Control Low 99", "Control High 99"]
        ctl[band_] = p.add(f"control_{band_}", "lineChart", 1140, 75 + i * 330, 760, 320,
                           roles={"Category": [proj(x_hour)], "Y": [proj(meas(m)) for m in ys]},
                           objects={"categoryAxis": [{"properties": {"axisType": L("Scalar")}}],
                                    "dataPoint": series_colours([(meas(ys[0]), AQUA)] + [(meas(m), GREY) for m in ys[1:]]),
                                    "lineStyles": [{"properties": {"showMarker": L(True)}, "selector": {"metadata": qref(meas(ys[0]))}}]
                                                  + [{"properties": {"lineStyle": L("dashed")}, "selector": {"metadata": qref(meas(m))}}
                                                     for m in ys[2:]]},
                           vco=title(t_),
                           filters=[cat_filter(hexid("p5", band_, "band"), "dim_risk_band", "risk_band", [band_])])
    cap = col("risk_queue_replay", "capacity_per_hour")
    queue = p.add("queue", "lineChart", 1140, 745, 760, 320,
                  roles={"Category": [proj(cap)], "Y": [proj(meas("Queue Frauds Reviewed in 30 min"))],
                         "Series": [proj(col("risk_queue_replay", "policy"))]},
                  objects={"categoryAxis": [{"properties": {"axisType": L("Categorical")}}]},
                  vco=subtitle_measure("Queue Denominator Text",
                                       f"Fraud reviews finished within 30 minutes - policy chosen on validation at "
                                       f"{lb['capacity']} reviews per hour: {lb['chosen_policy']}"),
                  sort=[(cap, "Ascending")])
    p.no_filter([ctl["High"], ctl["Medium"], alert_list], [queue, alerts_card])
    pages.append(p)

    # ---------------- hidden checks pages
    p = Page("checks", "Checks", hidden=True)
    textbox(p, "header", "Checks page (hidden) - values for the CHECK table, step 10", 20, 10, 1880, 55, size=16, bold=True)
    card(p, "bursts", "Fraud Bursts", 20, 80, 400, 160, card_title="Fraud Bursts (whole file)")
    card(p, "fn", "Labelled Frauds Not Alerted (FN)", 440, 80, 400, 160, card_title="Labelled Frauds Not Alerted (FN) - TRAP")
    card(p, "original", "Actual Fraud Transactions", 860, 80, 400, 160, card_title="Actual frauds - Original records only",
         filters=[cat_filter(hexid("checks", "orig"), "fact_transactions", "copy_status", ["Original record"])])
    pages.append(p)
    p = Page("checks_val", "Checks - validation", page_filters=[cat_filter(hexid("checks_val", "part"), "dim_part",
                                                                            "time_split_part", ["validation"])], hidden=True)
    textbox(p, "header", "Checks - validation (page filter part = validation)", 20, 10, 1880, 55, size=16, bold=True)
    card(p, "alerts", "Alerts (High Band)", 20, 80, 400, 160)
    card(p, "tp", "Alerted Labelled Frauds (TP)", 440, 80, 400, 160)
    pages.append(p)
    p = Page("checks_test", "Checks - test", page_filters=[test_filter("checks_test")], hidden=True)
    textbox(p, "header", "Checks - test (page filter part = test)", 20, 10, 1880, 55, size=16, bold=True)
    card(p, "hold", "Hold Share (A)", 20, 80, 400, 160)
    pages.append(p)
    return pages


def pages_json(pages):
    return {"$schema": SCHEMA_PAGES, "pageOrder": [p.name for p in pages], "activePageName": pages[0].name}


REPORT_DIR = PROJECT / "dashboard" / "fraud_dashboard.Report"


def power_bi_is_running() -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq PBIDesktop.exe"], capture_output=True, text=True, timeout=30)
        return "PBIDesktop.exe" in out.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write the dashboard's report pages as Power BI project (PBIR) files.")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="build in memory and print a summary")
    plan.add_argument("--out", help="also write a copy of every page file into this NEW or empty folder (for review or "
                                    "validation); an existing non-empty folder is refused, never deleted")
    wr = sub.add_parser("write", help="write into the project's report folder (Power BI must be closed)")
    wr.add_argument("--report", default=str(REPORT_DIR), help="the <name>.Report folder (default: the project's)")
    args = parser.parse_args(argv)
    pages = build()
    if args.command == "plan":
        for p in pages:
            print(f"{p.title:32} {p.name} visuals={len(p.visuals):2} filters={len(p.filters)} "
                  f"interactions={len(p.interactions)} hidden={p.hidden}")
        print("total visuals:", sum(len(p.visuals) for p in pages))
        if args.out:
            out, report = pathlib.Path(args.out).resolve(), REPORT_DIR.resolve()
            if out == report or report in out.parents or out in report.parents:
                print(f"--out must be a folder outside the project's report ({report}).", file=sys.stderr)
                return 2
            if out.exists() and (not out.is_dir() or any(out.iterdir())):
                print(f"{out} already exists and is not empty - give a new or empty folder (nothing is deleted).",
                      file=sys.stderr)
                return 2
            write(pages, out)
            print("copy written to", out)
        return 0
    if power_bi_is_running():
        print("Power BI Desktop is running - close it first, or its next save overwrites these files.", file=sys.stderr)
        return 1
    write(pages, pathlib.Path(args.report) / "definition" / "pages")
    print(f"wrote {len(pages)} pages to {args.report}")
    return 0


def write(pages, pages_dir: pathlib.Path):
    pages_dir.mkdir(parents=True, exist_ok=True)
    keep = {p.name for p in pages}
    for p in pages:
        pdir = pages_dir / p.name
        vdir = pdir / "visuals"
        if vdir.exists():                          # rebuilt from the spec every time (page 1 included)
            shutil.rmtree(vdir)
        vdir.mkdir(parents=True)
        (pdir / "page.json").write_text(json.dumps(p.page_json(), indent=2), encoding="utf-8")
        for _, container in p.visuals:
            d = vdir / container["name"]
            d.mkdir()
            (d / "visual.json").write_text(json.dumps(container, indent=2), encoding="utf-8")
    (pages_dir / "pages.json").write_text(json.dumps(pages_json(pages), indent=2), encoding="utf-8")
    stray = [d.name for d in pages_dir.iterdir() if d.is_dir() and d.name not in keep]
    if stray:
        print("pages on disk not in the build (left untouched):", stray)


if __name__ == "__main__":
    sys.exit(main())
