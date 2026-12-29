"""
Tests for the interview guide (docs/interview_preparation.md, Phase 10).

The guide is written by hand, so these tests keep it honest:
* it has the ten parts the project brief asks for, in order, with the right number of questions in each;
* its "Numbers to know by heart" table matches the saved results in reports/*.json. If a re-run ever changes a result,
  this test fails until the guide is updated, so the guide can never quote an old number;
* every project file, module and SQL query it points to really exists.
The tests read only files that are in git, so they also run in a fresh clone before the pipeline has run.
"""
import json
import re

import pytest

from src import config

ROOT = config.PROJECT_ROOT
GUIDE = ROOT / "docs" / "interview_preparation.md"

PARTS = [  # (exact heading, question-id prefix, number of questions) - the ten items of the brief, section 14
    ("## 1. 60-second project introduction", None, 0),
    ("## 2. 3-minute technical explanation", None, 0),
    ("## 3. Project architecture", None, 0),
    ("## 4. Technical questions (30)", "T", 30),
    ("## 5. SQL questions (20)", "S", 20),
    ("## 6. Python and Pandas questions (20)", "P", 20),
    ("## 7. Machine learning questions (15)", "M", 15),
    ("## 8. Business analytics questions (15)", "B", 15),
    ("## 9. Difficult questions about this project", "D", 15),
    ("## 10. Explaining business impact without exaggerating", None, 0),
]

# Generated files that are git-ignored: the guide may point to them although a fresh clone does not have them yet.
GENERATED = ("data/processed/", "dashboard/exports/", "models/fraud_model.pkl", "dataset/creditcard.csv",
             "reports/custom/")


@pytest.fixture(scope="module")
def guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def _read(name: str) -> dict:
    return json.loads((config.REPORTS_DIR / name).read_text(encoding="utf-8"))


def _part_bodies(text: str) -> dict[str, str]:
    """The text under each of the ten headings, up to the next level-2 heading."""
    lines = text.split("\n")
    starts = {line: i for i, line in enumerate(lines) if line.startswith("## ")}
    bodies = {}
    for heading, _, _ in PARTS:
        i = starts[heading]
        nxt = next((j for j in sorted(starts.values()) if j > i), len(lines))
        bodies[heading] = "\n".join(lines[i + 1:nxt])
    return bodies


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def expected_numbers() -> dict[str, str]:
    """Every row of the guide's 'Numbers to know by heart' table, rebuilt from the saved results."""
    mr, rr, kpis = _read("model_results.json"), _read("risk_results.json"), _read("eda_summary.json")["kpis"]
    test = mr["time_split"]["test"]
    op = test["operating_points"]["budget_2"]
    ci = op["intervals"]
    val = mr["time_split"]["validation_operating_points"]["budget_2"]
    budget = mr["protocol"]["primary_budget_per_1000"]
    low = next(b for b in rr["test"]["bands"] if b["band"] == "Low")
    return {
        "Transactions in the dataset": f"{kpis['transactions']:,}",
        "Labelled (actual) frauds": f"{kpis['fraud_transactions']:,} ({kpis['fraud_rate_pct']:.3f}%)",
        "Labelled fraud value": f"{kpis['fraud_amount']:,.2f}",
        "Test window": f"{op['rows']:,} transactions, {op['actual_frauds']} labelled frauds in "
                       f"{test['scope']['bursts']} bursts",
        "Alert budget and threshold": f"{budget} per 1,000 → risk score ≥ {mr['deployed']['threshold']:.4f}",
        "Validation at that budget": f"{val['alerts']} alerts, {val['tp']} of {val['actual_frauds']} labelled frauds",
        "Test alerts": f"{op['alerts']} = {op['tp']} labelled frauds + {op['fp']} genuine payments",
        "Recall (test)": f"{_pct(ci['recall']['estimate'])} ({100 * ci['recall']['low']:.0f}–"
                         f"{_pct(ci['recall']['high'])})",
        "Precision (test)": f"{_pct(ci['precision']['estimate'])} ({100 * ci['precision']['low']:.0f}–"
                            f"{_pct(ci['precision']['high'])})",
        "PR-AUC (test)": f"{ci['pr_auc']['estimate']:.3f} ({ci['pr_auc']['low']:.3f}–{ci['pr_auc']['high']:.3f})",
        "ROC-AUC (test)": f"{ci['roc_auc']['estimate']:.3f}",
        "Accuracy of never alerting (test)": f"{100 * (1 - op['actual_frauds'] / op['rows']):.2f}%",
        "Low band (test)": f"{low['actual_frauds']} labelled frauds, the largest {low['value_largest_fraud']:,.2f}",
    }


def test_the_guide_has_the_ten_parts_of_the_brief_in_order(guide):
    lines = guide.split("\n")
    positions = [lines.index(heading) if heading in lines else -1 for heading, _, _ in PARTS]
    assert -1 not in positions, [h for (h, _, _), p in zip(PARTS, positions) if p == -1]
    assert positions == sorted(positions)


def test_each_question_part_has_the_right_questions(guide):
    bodies = _part_bodies(guide)
    titles = []
    for heading, prefix, count in PARTS:
        ids = re.findall(r"^### ([A-Z]+)(\d+)\. (.+)$", bodies[heading], re.M)
        if prefix is None:
            assert not ids, f"{heading} should hold no numbered questions"
            continue
        assert [p for p, _, _ in ids] == [prefix] * count, heading
        assert [int(n) for _, n, _ in ids] == list(range(1, count + 1)), f"{heading}: ids must run 1..{count}"
        for chunk in bodies[heading].split("\n### ")[1:]:
            assert "**Answer:**" in chunk and "**Where in the project:**" in chunk, chunk.splitlines()[0]
        titles += [title.strip().lower() for _, _, title in ids]
    assert len(titles) == 115
    assert len(set(titles)) == len(titles), "the same question is asked twice"


def test_the_numbers_to_learn_match_the_saved_results(guide):
    body = guide.split("\n## Numbers to know by heart\n", 1)[1].split("\n## ", 1)[0]
    table = {}
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) >= 2 and cells[0] != "What" and not set(cells[0]) <= set("-: "):
            table[cells[0].replace("**", "")] = cells[1].replace("**", "")
    assert table == expected_numbers()


def test_the_headline_in_the_introduction_matches_the_saved_results(guide):
    op = _read("model_results.json")["time_split"]["test"]["operating_points"]["budget_2"]
    intro = _part_bodies(guide)[PARTS[0][0]]
    caught = re.findall(r"\b(\d+) of (\d+) labelled frauds", intro)
    genuine = re.findall(r"\b(\d+) genuine payments", intro)
    assert caught and set(caught) == {(str(op["tp"]), str(op["actual_frauds"]))}, caught
    assert genuine and set(genuine) == {str(op["fp"])}, genuine


def test_every_file_module_and_query_the_guide_points_to_exists(guide):
    code_spans = re.findall(r"`([^`\n]+)`", guide)
    missing = []
    for span in code_spans:
        for path in re.findall(r"(?:[\w.-]+/)*[\w-]+\.(?:py|sql|md|json|csv|ipynb|toml|txt|ps1|pbip|png|pdf)\b", span):
            if path.startswith(GENERATED):
                continue
            if "/" in path:
                ok = (ROOT / path).exists()
            else:                                         # a bare file name: it must exist somewhere in the project
                ok = any(p for p in ROOT.rglob(path) if ".venv" not in p.parts and ".git" not in p.parts)
            if not ok:
                missing.append(path)
        for module in re.findall(r"\bsrc\.(\w+)", span):
            if not (ROOT / "src" / f"{module}.py").exists():
                missing.append(f"src.{module}")
    sql = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "sql").glob("*.sql"))
    for query in set(re.findall(r"\b[qbr]\d{2}_[a-z0-9_]+", guide)):
        if not re.search(rf"^-- name: {query}$", sql, re.M):
            missing.append(query)
    assert not sorted(set(missing))
