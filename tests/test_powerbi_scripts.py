"""
Tests for scripts/powerbi (they run WITHOUT Power BI Desktop):
* the page generator reproduces the committed report pages exactly - so the report in git and its generator never drift;
* every CHECK row is bound to the visual it names (its measure is in that visual, its data point is a field of it);
* every measure has a pandas twin value in five representative filter states of the engine grid, and every look-up
  measure has real (non-blank) values in the row sweep;
* the committed pages pass Microsoft's published schemas (skipped when the schemas cannot be downloaded or found cached);
* the comparison steps of check_report.py and check_measures.py judge saved engine results correctly (BLANK, errors,
  mismatches, and when a "read on screen" note may be kept);
* plan --out never deletes an existing folder.
"""
import filecmp
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS = PROJECT_ROOT / "scripts" / "powerbi"
PAGES = PROJECT_ROOT / "dashboard" / "fraud_dashboard.Report" / "definition" / "pages"
EXPORTS = PROJECT_ROOT / "dashboard" / "exports"

real = pytest.mark.skipif(not (EXPORTS / "fact_transactions.csv").exists() or not PAGES.exists(),
                          reason="run python -m src.dashboard_export first")


def _load(name):
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same_tree(a: Path, b: Path) -> list[str]:
    diff = filecmp.dircmp(a, b)
    out = [str(Path(a, n)) for n in diff.left_only + diff.right_only + diff.diff_files + diff.funny_files]
    for sub in diff.common_dirs:
        out += _same_tree(a / sub, b / sub)
    return out


@real
def test_the_generator_reproduces_the_committed_report_pages(tmp_path):
    build = _load("build_report_pages")
    assert build.main(["plan", "--out", str(tmp_path / "pages")]) == 0
    assert _same_tree(tmp_path / "pages", PAGES) == [], "the committed report and its generator differ"
    assert sum(len(p.visuals) for p in build.build()) == 59


@real
def test_every_check_row_is_bound_to_the_visual_it_names():
    check = _load("check_report")
    queries, meta = check.make()
    assert len(queries) == len(check.CHECKS) == 76
    assert {k: v["problems"] for k, v in meta.items() if v["problems"]} == {}
    assert all(q.startswith('EVALUATE ROW ( "v", ') for q in queries.values())


@real
def test_every_measure_has_a_twin_value_in_five_representative_grid_states(monkeypatch):
    """Five representative filter states out of the full grid (check_measures.py runs the full grid against Power BI;
    this test only guards that the pandas side has a twin value for every measure in these five): no filter, a page
    filter, a clicked band row, an hour with rows but no fraud, and an amount band with no rows at all."""
    grid = _load("check_measures")
    states = [{}, {"part": ["test"]}, {"part": ["test"], "band": ["High"]}, {"hour": [29]},
              {"day": [1], "dup": [1], "amount_band": [8]}]
    assert all(s in grid.GRID for s in states)
    monkeypatch.setattr(grid, "GRID", states)
    queries, meta = grid.make()
    kinds = [m["kind"] for m in meta.values()]
    assert kinds.count("check") == 152 and kinds.count("grid") == 80 * len(states) * 2
    assert all(m["oracle_ok"] for m in meta.values())
    # the look-up measures are BLANK in every grid state; the row sweep must give each of them real values to compare
    looked_up = {name for _, _, names in grid.LOOKUP_SWEEP for name in names} | {"Band Mix Value"}
    with_value = {m["measure"] for m in meta.values() if m["kind"] == "lookup" and m["expected"] is not None}
    assert looked_up == with_value


@real
def test_the_committed_pages_pass_the_published_schemas():
    validate = _load("validate_report_pages")
    try:
        bad = validate.main(PAGES)
    except Exception as e:                                # skip only when a file/network error is the root cause
        cause = e
        while cause is not None and not isinstance(cause, OSError):
            cause = cause.__cause__ or cause.__context__
        if cause is None:
            raise                                         # e.g. a genuinely broken $ref must fail, not skip
        pytest.skip(f"schemas not available: {e}")
    assert bad == 0


def _engine_csv(folder: Path, name: str, value):
    """A result file the way run_dax.ps1 writes it: a header row, then the value (an empty line for BLANK)."""
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.csv").write_text('"[v]"\r\n' + ("" if value is None else str(value)) + "\r\n", encoding="utf-8")


@real
def test_check_report_compare_handles_blank_errors_and_keeps_screen_notes_only_for_matches(tmp_path, monkeypatch):
    check = _load("check_report")
    note = "engine query built from the saved visual; also read on screen in Power BI on 2026-01-01 (screenshot)"
    base = {"page": "p", "measure": "Transactions", "format": "#,0", "is_text": False, "problems": [], "visual": "v1"}
    meta = {f"c{i}": dict(base, where=f"w{i}", expected=1000.0, expected_display="1,000") for i in range(6)}
    meta["c4"]["visual"] = "v2"                                         # the row now points at another visual
    prev = pd.DataFrame([{"page": "p", "where": f"w{i}", "measure": "Transactions", "expected": "1,000",
                          "how_observed": note, "report_visual": "v1"} for i in range(6)])
    prev.loc[5, "expected"] = "999"                                     # read on screen when 999 was expected
    prev.to_csv(tmp_path / "observed.csv", index=False)
    monkeypatch.setattr(check, "OBSERVED_PATH", tmp_path / "observed.csv")
    out = tmp_path / "out"
    _engine_csv(out, "c0", 1000)                                        # matches
    _engine_csv(out, "c1", 999)                                         # wrong value
    _engine_csv(out, "c2", None)                                        # BLANK
    out.joinpath("c3.csv.error.txt").write_text("measure not found")    # DAX error
    _engine_csv(out, "c4", 1000)                                        # matches, but a different visual now
    _engine_csv(out, "c5", 1000)                                        # matches, but the expected value changed
    df = check.compare(meta, out).set_index("where")
    assert list(df["match"]) == ["yes", "NO", "NO", "NO", "yes", "yes"]
    assert df.loc["w2", "observed_in_power_bi"] == "(blank)" and df.loc["w3", "observed_in_power_bi"].startswith("DAX ERROR")
    kept = df["how_observed"].str.contains("read on screen")
    assert list(kept) == [True, False, False, False, False, False]      # only for the same value on the same visual


@real
def test_check_measures_compare_is_strict_about_blank_and_values(tmp_path):
    grid = _load("check_measures")
    assert grid.same(None, None, False) and not grid.same(0.0, None, False) and not grid.same(None, 0.0, False)
    assert grid.same(1000.0, 1000.0000001, False) and not grid.same(1000.0, 1001.0, False)
    assert grid.same("", None, True) and not grid.same("High", "Low", True)
    base = {"kind": "grid", "variant": "code", "measure": "m", "text": False, "fmt": "#,0", "where": "", "filters": {},
            "cols": {}, "oracle_ok": True}
    meta = {"a": dict(base, expected=5.0), "b": dict(base, expected=5.0), "c": dict(base, expected=None),
            "d": dict(base, expected=0.0), "e": dict(base, expected=5.0), "f": dict(base, expected=1.0, oracle_ok=False)}
    out = tmp_path / "out"
    for name, value in {"a": 5, "b": 6, "c": None, "d": None, "f": 1}.items():
        _engine_csv(out, name, value)
    out.joinpath("e.csv.error.txt").write_text("syntax error")
    r = grid.compare(meta, out).set_index("name")["status"]
    assert r.to_dict() == {"a": "ok", "b": "MISMATCH", "c": "ok", "d": "MISMATCH", "e": "DAX ERROR", "f": "oracle n/a"}


@real
def test_plan_out_never_deletes_an_existing_folder(tmp_path):
    build = _load("build_report_pages")
    keep = tmp_path / "mine"
    keep.mkdir()
    (keep / "keep_me.txt").write_text("important")
    assert build.main(["plan", "--out", str(keep)]) == 2
    assert (keep / "keep_me.txt").read_text() == "important"
    inside = build.REPORT_DIR / "definition" / "pages_copy_test"         # a NEW folder inside the report
    assert build.main(["plan", "--out", str(inside)]) == 2
    assert not inside.exists()


@pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")
def test_run_dax_refuses_unless_exactly_one_power_bi_engine_runs(tmp_path):
    """Runs run_dax.ps1 with Get-CimInstance replaced by a stub (a PowerShell function wins over the cmdlet), so no Power
    BI is needed: with no engine or with two engines it must stop before connecting to anything."""
    queries = tmp_path / "q.json"
    queries.write_text('{"a": "EVALUATE ROW ( \\"v\\", 1 )"}', encoding="utf-8")
    for count in (0, 2):
        fake = ", ".join(["[pscustomobject]@{ ProcessId = 1; ParentProcessId = 2; CommandLine = 'x' }"] * count) or "@()"
        script = (f"function Get-CimInstance {{ {fake} }}; "
                  f"& '{TOOLS / 'run_dax.ps1'}' -Queries '{queries}' -OutDir '{tmp_path / 'out'}'")
        run = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                             capture_output=True, text=True, timeout=120)
        message = run.stdout + run.stderr
        assert run.returncode != 0 and not (tmp_path / "out").exists(), message
        assert ("is not running" if count == 0 else "2 Power BI files are open") in message
