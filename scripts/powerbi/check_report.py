"""
Guide step 10 against the BUILT report: for every CHECK row, take the visual it names from the saved report files (its
fields, visual filters, page filters and the named data point), build the query that visual sends, run it in Power BI's
engine and compare with the expected value.

    python scripts/powerbi/check_report.py            # Power BI Desktop OPEN with dashboard/fraud_dashboard.pbip
    python scripts/powerbi/check_report.py --write    # also (re)write dashboard/check_observed.csv

Before running anything it checks that every CHECK row's measure is really bound in the visual it names and that the
data point is a field of that visual. A row read on screen earlier keeps that note (with its date) only while its
expected value and visual are unchanged and the engine still gives that value.
"""
import datetime
import json
import math
import pathlib
import re
import sys

import pandas as pd

PROJECT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from src import dashboard_spec as ds  # noqa: E402
import build_report_pages as pb  # noqa: E402   (the deterministic visual names and the export tables)

RUN_DAX = pathlib.Path(__file__).with_name("run_dax.ps1")
OBSERVED_PATH = PROJECT / "dashboard" / "check_observed.csv"

PAGES_DIR = PROJECT / "dashboard" / "fraud_dashboard.Report" / "definition" / "pages"
CHECKS = pd.read_csv(PROJECT / "dashboard" / "check_values.csv", keep_default_na=False)
T = pb.T

def label(table, key_col, key, label_col):
    t = T[table]
    return t.loc[t[key_col] == key, label_col].iloc[0]


CM = {"fraud": "Fraud (actual label)", "legit": "Legitimate (actual label)", "alert": "Alert (predicted high risk)",
      "none": "No alert"}


def where_to_visual(page, where, measure):
    """(page key, visual key, {(table, column): value}) for one CHECK row."""
    q = re.findall(r"'([^']+)'", where)
    if page.startswith("1"):
        if where.startswith("Card subtitle of 'Alerts'"):
            return "p1", "b0", {}
        if where.startswith("Text card above group B"):
            return "p1", "testwindow", {}
        if where.startswith("Card:"):
            key = {"Transactions": "a0", "Actual Fraud Transactions": "a1", "Fraud Rate": "a2", "Labelled Fraud Value": "a3",
                   "Test Alerts": "b0", "Test Alerts Labelled Fraud": "b1", "Test Genuine Payments Alerted": "b2"}[measure]
            return "p1", key, {}
        if where.startswith("Bottom line chart, hour"):
            return "p1", "line_fraud", {("dim_hour", "elapsed_hour"): int(re.search(r"hour (\d+)", where).group(1))}
        if where.startswith("Amount table"):
            return "p1", "amounts", {("fact_transactions", "actual_class"): CM["fraud" if "Fraud row" in where else "legit"]}
    if page.startswith("2"):
        band_id = 8 if ">1,000" in where else 1 if "0 (zero)" in where else 2 if ">0 to 1" in where else None
        if where.startswith("Bar chart 1"):
            return "p2", "bands_share", {("dim_amount_band", "amount_band"): label("dim_amount_band", "amount_band_id", band_id, "amount_band")}
        if where.startswith("Column chart 2"):
            return "p2", "bands_rate", {("dim_amount_band", "amount_band"): label("dim_amount_band", "amount_band_id", band_id, "amount_band")}
        if where.startswith("Column chart 3"):
            return "p2", "hour_of_day", {("dim_hour", "clock_label_assumed"): label("dim_hour", "hour_of_day_assumed", 11, "clock_label_assumed")}
    if page.startswith("3"):
        if where.startswith("Band matrix"):
            return "p3", "bands", {("dim_risk_band", "risk_band"): where.split(", ")[1].split(" row")[0]}
        if where.startswith("100% bar subtitle"):
            return "p3", "mix", {}
        if where.startswith("100% bar"):
            return "p3", "mix", {("band_mix_metric", "metric"): q[0], ("dim_risk_band", "risk_band"): "High"}
        if where.startswith("Card:"):
            key = {"Share of Labelled Fraud Value Alerted": "c0", "Genuine Payments per Alerted Fraud": "c1",
                   "Alerts per 1000 Scored": "c2"}[measure]
            return "p3", key, {}
        if where.startswith("Exposure chart subtitle"):
            return "p3", "exposure", {}
        if where.startswith("Exposure line chart, B point"):
            return "p3", "exposure", {("risk_exposure", "review_minutes"): float(re.search(r"at ([\d.]+) min", where).group(1))}
        if where.startswith("Exposure line chart, A line"):
            return "p3", "exposure", {("risk_exposure", "review_minutes"): 5.0}
    if page.startswith("4"):
        if where.startswith("Card:") or "card subtitle" in where:
            key = {"Test PR-AUC": "prauc", "Test PR-AUC Interval Text": "prauc", "Test No-Skill PR-AUC": "noskill",
                   "Test ROC-AUC": "rocauc", "Test Precision": "cls0", "Test Recall": "cls1", "Test F1": "cls2",
                   "Test Recall Interval Text": "cls1"}[measure]
            return "p4", key, {}
        if where.startswith("Confusion matrix"):
            actual = "fraud" if "Fraud row" in where else "legit"
            predicted = "alert" if "x Alert column" in where else "none"
            return "p4", "cm", {("confusion_matrix_test", "actual"): CM[actual], ("confusion_matrix_test", "predicted"): CM[predicted]}
        if where.startswith("Validation bars"):
            return "p4", "val_bars", {("model_comparison_validation", "model_label"): q[0]}
        if where.startswith("Test matrix"):
            return "p4", "test_metrics", {("model_metrics", "model_label"): q[0], ("model_metrics", "metric"): "PR-AUC"}
        if where.startswith("PR curve"):
            x = float(re.search(r"x = ([\d.]+)", where).group(1))
            cp = T["curve_points"]
            exact = cp.loc[(cp["curve_code"] == "pr") & (cp["eval_code"] == "test_time") & ((cp["x"] - x).abs() < 1e-6), "x"].iloc[0]
            ev = label("model_metrics", "eval_code", "test_time", "evaluation_set")
            return "p4", "pr_curve", {("curve_points", "x"): float(exact), ("curve_points", "evaluation_set"): ev}
    if page.startswith("5"):
        if where.startswith("Card above the alert list"):
            return "p5", "alerts", {}
        if where.startswith("High control chart") or where.startswith("Medium control chart"):
            band_ = "High" if where.startswith("High") else "Medium"
            return "p5", f"control_{band_}", {("dim_hour", "elapsed_hour"): int(re.search(r"hour (\d+)", where).group(1))}
        if where.startswith("Queue chart subtitle"):
            return "p5", "queue", {}
        if where.startswith("Queue chart"):
            return "p5", "queue", {("risk_queue_replay", "capacity_per_hour"): 15, ("risk_queue_replay", "policy"): q[0]}
    if page.startswith("Checks"):
        if "validation" in where:
            return "checks_val", {"Alerts (High Band)": "alerts", "Alerted Labelled Frauds (TP)": "tp"}[measure], {}
        if "test (page filter" in where:
            return "checks_test", "hold", {}
        key = {"Fraud Bursts": "bursts", "Labelled Frauds Not Alerted (FN)": "fn", "Actual Fraud Transactions": "original"}[measure]
        return "checks", key, {}
    raise KeyError((page, where, measure))


PAGE_NAMES = {"p1": pb.EXISTING_PAGE}


def page_dir(page_key):
    return PAGES_DIR / PAGE_NAMES.get(page_key, pb.hexid("page", page_key))


def visual_name(page_key, key):
    return pb.EXISTING_HEADER if (page_key == "p1" and key == "header") else pb.hexid(page_key, key)


def dax_literal(lit: str):
    if lit.startswith("'"):
        return '"' + lit[1:-1].replace("''", "'").replace('"', '""') + '"'
    return lit.rstrip("LD")


def filters_to_dax(cfg):
    out = []
    for f in (cfg or {}).get("filters", []):
        if f.get("type") != "Categorical":
            raise ValueError(f"unsupported filter type in a CHECK visual: {f.get('type')}")
        cond = f["filter"]["Where"][0]["Condition"]["In"]
        col = f["field"]["Column"]
        vals = [dax_literal(v[0]["Literal"]["Value"]) for v in cond["Values"]]
        out.append(f"TREATAS ( {{ {', '.join(vals)} }}, '{col['Expression']['SourceRef']['Entity']}'[{col['Property']}] )")
    return out


def literal(v):
    if isinstance(v, str):
        return '"' + v.replace('"', '""') + '"'
    return repr(v) if isinstance(v, float) and not float(v).is_integer() else str(int(v)) if float(v).is_integer() else repr(v)


def bound_fields(visual):
    """(table, column) grouping fields and measure names the visual uses, incl. fx subtitles."""
    cols, measures = set(), set()
    for role, st in visual.get("query", {}).get("queryState", {}).items():
        for p in st["projections"]:
            f = p["field"]
            if "Column" in f:
                cols.add((f["Column"]["Expression"]["SourceRef"]["Entity"], f["Column"]["Property"]))
            if "Measure" in f:
                measures.add(f["Measure"]["Property"])
    for sub in visual.get("visualContainerObjects", {}).get("subTitle", []):
        expr = sub["properties"].get("text", {}).get("expr", {})
        if "Measure" in expr:
            measures.add(expr["Measure"]["Property"])
    return cols, measures


def make():
    queries, meta = {}, {}
    for i, r in CHECKS.iterrows():
        page_key, vkey, coords = where_to_visual(r["page"], r["where"], r["measure"])
        pdir = page_dir(page_key)
        page = json.loads((pdir / "page.json").read_text(encoding="utf-8"))
        vfile = pdir / "visuals" / visual_name(page_key, vkey) / "visual.json"
        container = json.loads(vfile.read_text(encoding="utf-8"))
        cols, measures = bound_fields(container["visual"])
        problems = []
        if r["measure"] not in measures:
            problems.append(f"measure not bound in this visual (it has {sorted(measures)})")
        dax = filters_to_dax(page.get("filterConfig")) + filters_to_dax(container.get("filterConfig"))
        for (t, c), v in coords.items():
            if (t, c) not in cols:
                problems.append(f"{t}[{c}] is not a field of this visual")
            dax.append(f"TREATAS ( {{ {literal(v)} }}, '{t}'[{c}] )")
            sort_col = ds.SORT_BY.get(t, {}).get(c)              # a visual grouping by a label also filters its sort column
            if sort_col:
                sv = T[t].loc[T[t][c] == v, sort_col].iloc[0]
                dax.append(f"TREATAS ( {{ {literal(sv.item() if hasattr(sv, 'item') else sv)} }}, '{t}'[{sort_col}] )")
        m = pb.MEASURES[r["measure"]]
        body = f"CALCULATE ( [{m.name}], {', '.join(dax)} )" if dax else f"[{m.name}]"
        name = f"chk{i:02d}"
        queries[name] = f'EVALUATE ROW ( "v", {body} )'
        meta[name] = {"page": r["page"], "where": r["where"], "measure": r["measure"], "expected": r["expected"],
                      "expected_display": r["expected_display"], "format": r["format"], "is_text": r["is_text"] in (True, "True"),
                      "visual": f"{pdir.name}/{visual_name(page_key, vkey)} ({container['visual']['visualType']})",
                      "problems": problems, "dax": body}
    bad = {k: v["problems"] for k, v in meta.items() if v["problems"]}
    print(f"{len(queries)} CHECK queries built from the saved visuals; binding problems: {bad or 'none'}")
    return queries, meta


def compare(meta: dict, outdir, out_csv=None):
    previous = {}
    if OBSERVED_PATH.exists():
        old = pd.read_csv(OBSERVED_PATH, dtype=str, keep_default_na=False)      # text, as written
        previous = {(r["page"], r["where"], r["measure"]): r for _, r in old.iterrows()}
    rows, today = [], datetime.date.today().isoformat()
    for name, m in meta.items():
        err = pathlib.Path(outdir) / f"{name}.csv.error.txt"
        if err.exists():
            observed, shown = None, "DAX ERROR: " + err.read_text()[:120]
        else:
            df = pd.read_csv(pathlib.Path(outdir) / f"{name}.csv", dtype=str, keep_default_na=False)
            raw = df.iloc[0, 0] if len(df) else ""          # BLANK: run_dax.ps1 writes the header and an empty line
            observed = raw if m["is_text"] else (float(raw) if raw != "" else None)
            shown = observed if m["is_text"] else ds.format_value(observed, m["format"])
        if m["is_text"]:
            ok = shown == m["expected_display"]
        else:
            exp = float(m["expected"])
            ok = observed is not None and shown == m["expected_display"] and math.isclose(observed, exp, rel_tol=1e-9, abs_tol=1e-9)
        ok = ok and not m["problems"]
        how = "engine query built from the saved visual (its fields, visual filters, page filters and data point)"
        prev = previous.get((m["page"], m["where"], m["measure"]))
        if (ok and prev is not None and prev["expected"] == m["expected_display"]
                and prev.get("report_visual") == m["visual"] and "read on screen" in prev["how_observed"]):
            how += "; " + prev["how_observed"].split("; ", 1)[1]
        rows.append({"page": m["page"], "where": m["where"], "measure": m["measure"], "expected": m["expected_display"],
                     "observed_in_power_bi": shown, "match": "yes" if ok else "NO", "how_observed": how,
                     "report_visual": m["visual"], "observed_on": today})
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    print(f"{(df['match'] == 'yes').sum()} of {len(df)} CHECK rows match; read on screen too: "
          f"{df['how_observed'].str.contains('screen').sum()}" + (f"; written to {out_csv}" if out_csv else ""))
    for r in df[df["match"] != "yes"].itertuples():
        print(f" - NO: {r.page} | {r.where} | {r.measure}: expected {r.expected!r}, observed {r.observed_in_power_bi!r}")
    return df


def main(argv=None) -> int:
    import argparse
    import subprocess
    import tempfile
    parser = argparse.ArgumentParser(description="Check every CHECK row in the built report (Power BI must be open).")
    parser.add_argument("--write", action="store_true", help=f"(re)write {OBSERVED_PATH.relative_to(PROJECT)}")
    args = parser.parse_args(argv)
    queries, meta = make()
    if any(m["problems"] for m in meta.values()):
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        qfile = pathlib.Path(tmp) / "queries.json"
        qfile.write_text(json.dumps(queries), encoding="utf-8")
        run = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(RUN_DAX),
                              "-Queries", str(qfile), "-OutDir", str(pathlib.Path(tmp) / "out")], capture_output=True, text=True)
        if run.returncode != 0:
            print(run.stderr.strip() or run.stdout.strip(), file=sys.stderr)
            return 1
        print(next((line for line in run.stdout.splitlines() if line.startswith("Power BI window:")), ""))
        df = compare(meta, pathlib.Path(tmp) / "out", OBSERVED_PATH if args.write else None)
    return 0 if (df["match"] == "yes").all() else 1


if __name__ == "__main__":
    sys.exit(main())
