"""
Run every DAX measure in Power BI's engine and compare it with its pandas twin (src/dashboard_spec.py), and evaluate
every CHECK row in the twins' own filter states.

    python scripts/powerbi/check_measures.py           # Power BI Desktop OPEN with dashboard/fraud_dashboard.pbip

Each measure is evaluated in a grid of filter states, each in two variants:
  code   - filter the key/code columns the twin names (dimension keys, summary-table columns)
  visual - filter what a chart row filters: the visible label column AND its sort-by column (Power BI adds the sort-by
           column to a visual's group-by, so both are filtered - the mechanism behind the band-click bug of Phase 7)
Look-up measures (one row of a summary table) are BLANK in every grid state, so every row of their tables is also
selected once (LOOKUP_SWEEP). The comparison is strict: the twins return None exactly where DAX returns BLANK, and the
run fails if any measure was compared only as BLANK = BLANK.
"""
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd

PROJECT = pathlib.Path(__file__).resolve().parents[2]
RUN_DAX = pathlib.Path(__file__).with_name("run_dax.ps1")
sys.path.insert(0, str(PROJECT))
from src import dashboard_spec as spec  # noqa: E402

EXPORTS = PROJECT / "dashboard" / "exports"


def load_tables():
    return {p.stem: pd.read_csv(p, keep_default_na=True) for p in EXPORTS.glob("*.csv")}


def measures():
    results = json.loads((PROJECT / "reports" / "model_results.json").read_text(encoding="utf-8"))
    return spec.build_measures(results["deployed"]["model_name"])


def lit(v):
    if isinstance(v, str):
        return '"' + v.replace('"', '""') + '"'
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
        return str(int(v))
    return repr(float(v))


def treatas(table, col, values):
    return f"TREATAS ( {{ {', '.join(lit(v) for v in values)} }}, '{table}'[{col}] )"


# oracle filter key -> (dimension/fact table, code column, visible label column or None)
KEYS = {
    "part": ("dim_part", "time_split_part", "time_split_part"),
    "band": ("dim_risk_band", "risk_band", "risk_band"),
    "amount_band": ("dim_amount_band", "amount_band_id", "amount_band"),
    "day": ("dim_hour", "day_number", "day_label"),
    "hour_of_day": ("dim_hour", "hour_of_day_assumed", "clock_label_assumed"),
    "hour": ("dim_hour", "elapsed_hour", "day_hour_label"),
    "op": ("dim_operating_point", "op_code", "operating_point"),
    "actual": ("fact_transactions", "actual_fraud", "actual_class"),
    "dup": ("fact_transactions", "is_exact_duplicate", "copy_status"),
}


def sort_col(table, col):
    return spec.SORT_BY.get(table, {}).get(col)


def map_values(tables, table, src_col, dst_col, values):
    t = tables[table]
    return sorted(t.loc[t[src_col].isin(values), dst_col].dropna().unique().tolist(), key=str)


def dax_filters(tables, filters, cols, variant):
    out = []
    for key, values in filters.items():
        table, code, label = KEYS[key]
        # actual / dup: the twin key means the visual's LABEL filter (actual_class / copy_status rows), in both variants
        if (variant == "code" and key not in ("actual", "dup")) or label == code:
            out.append(treatas(table, code, values))
            if variant == "visual" and sort_col(table, code):
                out.append(treatas(table, sort_col(table, code), map_values(tables, table, code, sort_col(table, code), values)))
        else:
            labels = map_values(tables, table, code, label, values)
            out.append(treatas(table, label, labels))
            sc = sort_col(table, label)
            if sc:
                out.append(treatas(table, sc, map_values(tables, table, label, sc, labels)))
    for (table, col), values in cols.items():
        out.append(treatas(table, col, values))
        sc = sort_col(table, col)
        if variant == "visual" and sc:
            out.append(treatas(table, sc, map_values(tables, table, col, sc, values)))
    return out


def query(measure, flt):
    body = f"[{measure}]" if not flt else f"CALCULATE ( [{measure}], {', '.join(flt)} )"
    return f'EVALUATE ROW ( "v", {body} )'


def to_jsonable(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


GRID = [
    {}, {"part": ["test"]}, {"part": ["validation"]}, {"part": ["train"]},
    {"part": ["test"], "band": ["High"]}, {"part": ["test"], "band": ["Medium"]}, {"part": ["test"], "band": ["Low"]},
    {"part": ["validation"], "band": ["High"]}, {"band": ["Not scored"]}, {"band": ["High"]},
    {"amount_band": [8]}, {"amount_band": [1]}, {"hour_of_day": [11]}, {"day": [2]}, {"actual": [1]}, {"dup": [0]},
    {"part": ["test"], "hour": [41]}, {"part": ["test"], "band": ["High"], "hour": [41]},
    {"op": ["budget_2"]}, {"op": ["ranking"]}, {"part": ["test"], "op": ["budget_2"]},
    {"hour": [29]}, {"part": ["test"], "hour": [1]}, {"day": [1], "dup": [1]}, {"day": [1], "dup": [1], "amount_band": [8]},
    {"part": ["test"], "band": ["Medium"], "hour": [43]}, {"amount_band": [1], "actual": [1]},
]


# Look-up measures (SELECTEDVALUE of one summary-table row) are BLANK in every GRID state, because no grid state selects
# a single row - there they are only compared as BLANK = BLANK. This sweep selects every row of their tables by the
# table's own columns (in the visual variant also the sort-by columns, as an axis or legend does), so each look-up
# measure is compared on real values too. A key that is empty in a row (no review delay for a hold) is left out.
LOOKUP_SWEEP = [
    ("model_comparison_validation", ["model_label"], ["Validation PR-AUC", "Validation PR-AUC Low", "Validation PR-AUC High"]),
    ("model_metrics", ["model_label", "evaluation_set", "op_code", "metric"], ["Model Metric", "Model Metric Low", "Model Metric High"]),
    ("risk_exposure", ["part", "budget_per_1000", "action", "review_minutes"], ["Exposure Share"]),
    ("risk_queue_replay", ["part", "capacity_per_hour", "policy"], ["Queue Frauds Reviewed in 30 min"]),
]
BAND_MIX_PARTS, BAND_MIX_BANDS = ("validation", "test"), ("High", "Medium", "Low")   # Band Mix Value: metric x band x part


def make():
    tables = load_tables()
    prepared = spec.prepare(tables)
    ms = measures()
    by = {m.name: m for m in ms}
    queries, meta = {}, {}

    def add(name, m, filters, cols, variant, kind, where=""):
        try:
            expected = to_jsonable(m.oracle(spec.Ctx(prepared, cols, **filters)))
            oracle_ok = True
        except Exception as e:  # an oracle not meant for this context
            expected, oracle_ok = f"{type(e).__name__}: {e}", False
        queries[name] = query(m.name, dax_filters(tables, filters, cols, variant))
        meta[name] = dict(kind=kind, variant=variant, measure=m.name, text=m.text, fmt=m.fmt, where=where,
                          filters=filters, cols={f"{t}[{c}]": v for (t, c), v in cols.items()},
                          expected=expected, oracle_ok=oracle_ok)

    for i, ch in enumerate(spec.checks(tables)):
        for variant in ("code", "visual"):
            add(f"chk{i:02d}_{variant}", by[ch.measure], ch.filters, ch.cols, variant, "check", ch.where)
    for g, filters in enumerate(GRID):
        for j, m in enumerate(ms):
            for variant in ("code", "visual"):
                add(f"grid{variant[0]}{g:02d}_m{j:02d}", m, filters, {}, variant, "grid")
    k = 0
    for table, keys, names in LOOKUP_SWEEP:
        for _, row in tables[table].iterrows():
            cols = {(table, c): [row[c]] for c in keys if pd.notna(row[c])}
            for mname in names:
                for variant in ("code", "visual"):
                    add(f"look{variant[0]}{k:04d}", by[mname], {}, cols, variant, "lookup", f"{table} row")
                k += 1
    for part in BAND_MIX_PARTS:
        for band in BAND_MIX_BANDS:
            for metric in tables["band_mix_metric"]["metric"]:
                for variant in ("code", "visual"):
                    add(f"look{variant[0]}{k:04d}", by["Band Mix Value"], {"part": [part], "band": [band]},
                        {("band_mix_metric", "metric"): [metric]}, variant, "lookup", "band mix segment")
                k += 1
    meta = json.loads(json.dumps(meta, default=to_jsonable))
    print(f"{len(queries)} queries: {sum(v['kind'] == 'check' for v in meta.values())} CHECK, "
          f"{sum(v['kind'] == 'grid' for v in meta.values())} grid, "
          f"{sum(v['kind'] == 'lookup' for v in meta.values())} look-up rows; oracle n/a in "
          f"{sum(not v['oracle_ok'] for v in meta.values())}")
    return queries, meta




def same(a, b, text, fmt=""):
    if text:
        return (a or None) == (b or None)
    # strict: the twins now return None exactly where DAX returns BLANK
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    return abs(a - b) <= max(1e-6 * max(abs(a), abs(b)), 1e-9) or abs(a - b) <= 0.0051 and max(abs(a), abs(b)) >= 1


def compare(meta: dict, outdir):
    out = pathlib.Path(outdir)
    res = []
    for name, m in meta.items():
        err = out / f"{name}.csv.error.txt"
        if err.exists():
            res.append(dict(name=name, **m, got=None, status="DAX ERROR", detail=err.read_text()[:300]))
            continue
        df = pd.read_csv(out / f"{name}.csv", dtype=str, keep_default_na=False)
        raw = df.iloc[0, 0] if len(df) else ""
        got = (raw if m["text"] else (float(raw) if raw != "" else None)) if raw != "" else None
        if not m["oracle_ok"]:
            status = "oracle n/a"
        else:
            status = "ok" if same(got, m["expected"], m["text"], m["fmt"]) else "MISMATCH"
        res.append(dict(name=name, **m, got=got, status=status, detail=""))
    r = pd.DataFrame(res)
    for kind in ("check", "grid", "lookup"):
        sub = r[r["kind"] == kind]
        print(f"{kind:5}: {len(sub)} evaluations -> " + ", ".join(f"{k} {v}" for k, v in sub["status"].value_counts().items()))
    chk = r[r["kind"] == "check"]
    print(f"CHECK rows passing in BOTH variants: "
          f"{(chk.groupby(chk['name'].str[:5])['status'].apply(lambda s: (s == 'ok').all())).sum()} of {chk['name'].str[:5].nunique()}")
    compared = r[(r["kind"].isin(["grid", "lookup"])) & (r["status"] == "ok") & r["got"].notna()]
    blank_only = sorted(set(r["measure"]) - set(compared["measure"]))
    print(f"measures compared on a non-blank value (grid or look-up rows): {compared['measure'].nunique()} of "
          f"{r['measure'].nunique()}; non-blank comparisons: {len(compared)}"
          + (f"; compared only as BLANK = BLANK: {blank_only}" if blank_only else ""))
    bad = r[r["status"].isin(["MISMATCH", "DAX ERROR"])]
    for b in bad.itertuples():
        print(f" - {b.status} {b.name} [{b.measure}] {b.where} filters={b.filters} cols={b.cols} "
              f"expected={b.expected!r} got={b.got!r} {b.detail}")
    return r


def main(argv=None) -> int:
    import subprocess
    import tempfile
    queries, meta = make()
    with tempfile.TemporaryDirectory() as tmp:
        qfile = pathlib.Path(tmp) / "queries.json"
        qfile.write_text(json.dumps(queries), encoding="utf-8")
        run = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(RUN_DAX),
                              "-Queries", str(qfile), "-OutDir", str(pathlib.Path(tmp) / "out")], capture_output=True, text=True)
        if run.returncode != 0:
            print(run.stderr.strip() or run.stdout.strip(), file=sys.stderr)
            return 1
        print(next((line for line in run.stdout.splitlines() if line.startswith("Power BI window:")), ""))
        r = compare(meta, pathlib.Path(tmp) / "out")
    compared = r[(r["kind"] != "check") & (r["status"] == "ok") & r["got"].notna()]
    return 0 if r["status"].isin(["ok"]).all() and set(r["measure"]) <= set(compared["measure"]) else 1


if __name__ == "__main__":
    sys.exit(main())
