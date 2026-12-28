"""
Phase 5 report: reports/model_performance.md and the 05_*.png charts, generated from the results of
``src.fraud_detection.run_modelling``. Nothing in the report is typed by hand: every number and every
verdict word ("higher", "no clear difference", ...) is computed.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

from src import config
from src import model_evaluation as me
from src.plot_style import AXIS, COLORS, INK, INK_SECONDARY, apply_style, save_figure

REPORT_PATH = config.REPORTS_DIR / "model_performance.md"
GREY = "#9c9c9c"
LIGHT = "#f2f2f2"
PRIMARY, SECONDARY = "time_split", "split"


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------
def _num(x, spec: str = ".3f", none: str = "n/a") -> str:
    return none if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


def _pct(x, digits: int = 0, none: str = "n/a") -> str:
    """A share (0-1) as a percentage. Whole numbers by default: with a few dozen frauds, decimals are noise."""
    return none if x is None else f"{100 * x:.{digits}f}%"


def _ci(d: dict | None, fmt=_pct) -> str:
    if not d or d.get("low") is None:
        return "n/a"
    return f"{fmt(d['low'])}–{fmt(d['high'])}"


def _money(x) -> str:
    return "n/a" if x is None else f"{x:,.2f}"


def _int(x) -> str:
    return "n/a" if x is None else f"{int(x):,}"


def _table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _n(count, word: str, plural: str | None = None) -> str:
    """'1 alert', '2 alerts' (with thousands separators)."""
    count = int(count)
    return f"{count:,} {word if count == 1 else (plural or word + 's')}"


def _clock(elapsed_hour: float) -> str:
    """Elapsed hours -> assumed clock time (the file is ASSUMED to start at midnight). Rounded down, so the
    last second of a day shows as 23:59, not 00:00."""
    minutes = int(np.floor((elapsed_hour % 24) * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _window(s: dict) -> str:
    night = "no night rows" if s["night_rows"] == 0 else f"{s['night_rows']:,} night rows"
    d1, d2 = int(s["first_hour"] // 24) + 1, int(s["last_hour"] // 24) + 1
    days = f"day {d1}" if d1 == d2 else f"days {d1}–{d2}"
    return (f"elapsed hours {s['first_hour']:.1f}–{s['last_hour']:.1f} ({s['last_hour'] - s['first_hour']:.1f} hours; assumed "
            f"clock {_clock(s['first_hour'])}–{_clock(s['last_hour'])}, {days}), {night}")


def _scope_line(s: dict) -> str:
    approx = " Intervals are approximate and probably too narrow (fewer than 20 independent bursts)." if s["intervals_approximate"] else ""
    return (f"{s['rows']:,} transactions, {_n(s['frauds'], 'actual fraud')} in {_n(s['bursts'], 'burst')} "
            f"(effective sample size about {s['effective_n']:.0f}), fraud rate {s['fraud_rate_pct']:.3f}%, {_window(s)}.{approx}")


def _verdict_ci(low, high) -> str:
    if low is None:
        return "not computable"
    return "higher" if low > 0 else "lower" if high < 0 else "no clear difference"


def _sig(x) -> str:
    """A share with enough digits to be read next to a score: 0.025, 0.00018 (never a misleading 0.000)."""
    return "n/a" if x is None else ("0" if x == 0 else f"{x:.3f}" if x >= 0.01 else f"{x:.2g}")


MIN_BAND_ROWS = 20          # score bands with fewer transactions are too small to compare one by one
CLOSE_FACTOR = 1.5          # expected (sum of scores) within a factor 1.5 of the actual frauds counts as "close"


def _pct_sig(x) -> str:
    """A score or a rate as a percentage with 3 significant digits - the SAME unit for both, never '0.000'."""
    return "n/a" if x is None else ("0%" if x == 0 else f"{100 * x:.3g}%")


def _ratio_words(expected: float, actual: int) -> str:
    """How the frauds a probability would predict compare with the actual frauds."""
    if actual == 0:
        return "no actual frauds" if expected < 0.5 else f"{expected:.1f} predicted, none actual"
    r = expected / actual
    if 1 / CLOSE_FACTOR <= r <= CLOSE_FACTOR:
        return "close"
    return f"{1 / r:.1f}x too low" if r < 1 else f"{r:.1f}x too high"


def _weighting_clause(imbalance: str) -> str:
    """What the chosen model did about class imbalance, in words (empty when it did nothing)."""
    return "" if imbalance in ("", "none", "none (unsupervised)") else f"weights frauds up while training ({imbalance}) and "


def calibration_text(t: dict, test: dict) -> str:
    """Plain-English verdict on how close the risk score comes to a probability - computed band by band, because
    errors in opposite directions can cancel in the total."""
    text = []
    totals = t.get("score_totals", {})
    parts = [f"{tot['sum_risk_score']:.1f} on {name} (actual frauds: {tot['actual_frauds']})"
             for name, tot in ((n, totals.get(n)) for n in ("validation", "test")) if tot]
    if parts:
        text.append("If the scores were probabilities, adding them up would predict the number of frauds, in total AND in every "
                    f"score band. In total they add up to {' and '.join(parts)}.")
    lines, all_close = [], True
    for name, rel in (("validation", t["reliability_validation"]), ("test", test["reliability"])):
        small_rows = small_frauds = 0
        small_sum = 0.0
        for b in rel:
            if b["rows"] >= MIN_BAND_ROWS:
                words = _ratio_words(b["sum_risk_score"], b["actual_frauds"])
                all_close &= words in ("close", "no actual frauds")
                lines.append(f"{name}, scores {b['risk_score_band']}: {b['rows']:,} transactions, scores add up to "
                             f"{b['sum_risk_score']:.1f} vs {b['actual_frauds']} actual frauds ({words})")
            elif b["rows"]:
                small_rows += b["rows"]
                small_frauds += b["actual_frauds"]
                small_sum += b["sum_risk_score"]
        if small_rows:
            words = _ratio_words(small_sum, small_frauds)
            all_close &= words in ("close", "no actual frauds")
            lines.append(f"{name}, all smaller bands together: {small_rows:,} transactions, scores add up to {small_sum:.1f} vs "
                         f"{small_frauds} actual frauds ({words})")
    if lines:
        text.append("Band by band: " + "; ".join(lines) + ".")
        text.append("So the scores are close to probabilities band by band." if all_close else
                    "So any agreement in the total comes from errors in opposite directions cancelling out: the score is "
                    "not a probability.")
    text.append(f"The chosen model {_weighting_clause(t.get('chosen', {}).get('imbalance', ''))}had no calibration step, so only "
                "the ORDER of the score is used - to rank transactions and set alert budgets. It is never multiplied by an "
                "amount or added up (as money, or as an expected number of frauds): that would first need a calibration "
                "checked on rows that were not used to choose anything.")
    return " ".join(text)


def family_budget_sentence(t: dict, budget: int) -> str:
    """Do the family winners differ at the business operating point? (computed from the paired recall differences)"""
    rows = t.get("family_budget_comparison") or []
    if not rows:
        return ""
    caught = [r["frauds_alerted"] for r in rows]
    others = [r for r in rows if not r["chosen"]]
    unclear = all(r.get("recall_verdict") == "no clear difference" for r in others)
    span = f"{min(caught)}" if min(caught) == max(caught) else f"{min(caught)}–{max(caught)}"
    return (f"At the {budget}/1,000 review budget the family winners alerted {span} of {rows[0]['frauds']} validation frauds "
            + ("(no clear difference), so the review budget sets the alert threshold and the PR-AUC rule acted as the tie-breaker "
               "between families." if unclear else
               "and the paired differences are shown in section 6; the review budget sets the alert threshold, the PR-AUC rule "
               "chose the family."))


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def build_report(results: dict) -> str:
    p = results["protocol"]
    t = results[PRIMARY]
    sel = t["selection"]
    dep = results["deployed"]
    test = t["test"]
    budget = p["primary_budget_per_1000"]
    key = f"budget_{budget}"
    op = test["operating_points"][key]
    iv = op["intervals"]
    sc_test = results["scope"][PRIMARY]["test"]
    sc_val = results["scope"][PRIMARY]["validation"]
    base = t.get("baselines_test") or {}
    bursts_alerted = sum(1 for b in test["bursts"] if b["frauds_alerted"] > 0)
    largest = test["largest_frauds"]
    top_caught = sum(1 for f in largest if f["alerted"])
    rnd = results[SECONDARY]
    r_test = rnd["like_for_like"]["test"]
    r_op = r_test["operating_points"][key]
    chosen_row = next(r for r in t["validation_table"] if r["name"] == sel["chosen_config"])
    out: list[str] = []
    w = out.append

    w("# Model performance (Phase 5)\n")
    w(f"Generated by `python -m src.fraud_detection` on {date.today().isoformat()}. Every number below is computed from "
      "`data/processed/transactions_clean.csv`; nothing is typed by hand. "
      f"Protocol fingerprint `{p['fingerprint']}` (a hash of the rules and candidate list below).\n")

    w("## 1. Summary\n")
    w(f"- **Chosen model:** {dep['family']} (`{dep['candidate']}`), saved as `{dep['model_name']}`. "
      f"Decided by the pre-registered PR-AUC rule: {sel['decided_by']}. {family_budget_sentence(t, budget)}")
    w(f"- **Main test (chronological, scored once):** {_scope_line(sc_test)}")
    w(f"- At the main operating point (**{budget} alerts per 1,000 transactions**, threshold chosen on validation) the model "
      f"raised {_n(op['alerts'], 'alert')} ({_num(op['alerts_per_1000'], '.1f')} per 1,000). **{op['tp']} of {op['actual_frauds']} actual frauds** "
      f"were among them (recall {_pct(op['recall'])}, 95% interval {_ci(iv['recall'])}); {_n(op['fp'], 'alert')} "
      f"{'was' if op['fp'] == 1 else 'were'} legitimate (precision {_pct(op['precision'])}, interval {_ci(iv['precision'])}).")
    w(f"- Fraud bursts with at least one alert: **{bursts_alerted} of {len(test['bursts'])}**. Of the 5 largest test frauds by amount, "
      f"{top_caught} raised an alert; alerts covered {_pct((op.get('fraud_value_caught_pct') or 0) / 100)} of the "
      f"{_money(op.get('fraud_value'))} actual fraud value (currency not stated in the data).")
    w(f"- Ranking quality on test: PR-AUC {_num(test['ranking']['pr_auc'], '.2f')} "
      f"(interval {_ci(iv['pr_auc'], lambda x: _num(x, '.2f'))}; a useless model scores the fraud rate, "
      f"{_num(test['ranking']['pr_auc_baseline'] * 100, '.3f')}%), ROC-AUC {_num(test['ranking']['roc_auc'], '.3f')}.")
    if base:
        rule, same = base["rule_amount_le1_or_gt500"], base["chosen_model_at_rule_alert_rate"]
        carried = base.get("chosen_model_at_rule_rate_validation_threshold")
        carried_text = (f" (With the cut-off matched to the rule's alert rate on VALIDATION and carried over unchanged, the model "
                        f"raises {_num(carried['alerts_per_1000'], '.0f')} per 1,000 on test and catches {carried['tp']}.)"
                        if carried else "")
        w(f"- **Why not accuracy:** a model that never alerts is {_pct(base['always_legitimate']['accuracy'], 2)} accurate on these "
          f"test rows and catches 0 frauds. The simple amount rule alerts on {_num(rule['alerts_per_1000'], '.0f')} per 1,000 "
          f"transactions and catches {rule['tp']} of {rule['actual_frauds']} frauds; with the same number of alerts (cut-off "
          f"matched on the test rows from scores only, no labels) the model catches {same['tp']}.{carried_text}")
    w(f"- **Random split (optimistic upper bound):** test PR-AUC {_num(r_test['ranking']['pr_auc'], '.2f')}, recall at "
      f"{budget} per 1,000 {_pct(r_op['recall'])}. {rnd['test_frauds_sharing_a_burst_with_training_frauds']} of its "
      f"{rnd['test_frauds']} test frauds belong to an attack (burst) that also has frauds in its training rows.")
    w("- **Read with care:** risk scores rank transactions; they were not calibrated as probabilities (section 14). An alert is "
      f"a prediction for manual review, not confirmed fraud. The chronological test covers only {_window(sc_test)}, with "
      f"{_n(sc_test['bursts'], 'independent burst')} of fraud.\n")

    w("## 2. Words used in this report\n")
    w("- **Actual fraud** - the historical label in the data (`Class` = 1). **Predicted fraud / alert** - `risk_score >= threshold`; "
      "the transaction would be sent to manual review. An alert is never called fraud.")
    w(f"- **Risk score** - a number from 0 to 1 that ranks transactions (higher = more suspicious). The chosen model "
      f"{_weighting_clause(t['chosen']['imbalance'])}had no calibration step, so the score is **treated as a ranking, not as a "
      "probability** (section 14 checks how close it comes).")
    w("- **Burst** - frauds at most 10 minutes apart, probably one attack. Catching or missing one burst moves recall by many "
      "points, so every interval below resamples whole bursts and states how many bursts it rests on.\n")

    w("## 3. Rules fixed before any result was computed\n")
    w(f"1. Fitted parameters from TRAIN rows; model choice and thresholds from VALIDATION rows; TEST scored once.")
    w(f"2. Main estimate = chronological split (`time_split`). The random split is run afterwards with the frozen choice.")
    w(f"3. Main operating point = an alert budget of {budget} per 1,000 transactions (also reported: "
      f"{', '.join(str(b) for b in p['alert_budgets_per_1000'] if b != budget)} per 1,000 and the best-F1 point). "
      "The budget is an assumption about review capacity; for comparison, the training rows had "
      f"{results['scope'][PRIMARY]['train']['fraud_rate_pct'] * 10:.1f} actual frauds per 1,000.")
    w(f"4. Family choice: reference = best validation PR-AUC. A simpler family (order: {' > '.join(p['family_order'])}) is chosen "
      f"if the one-sided upper bound of its PR-AUC shortfall (paired burst bootstrap, {p['n_boot']:,} resamples, Bonferroni "
      f"level {1 - p['significance'] / max(len(p['family_order']) - 1, 1):.4f}) is at most {p['non_inferiority_margin']}. "
      "Simpler means fewer tuned parts, smoother scores and less risk of memorising bursts - not 'explainable to customers': "
      "V1-V28 are anonymised, so no model here can give business reasons for an alert.")
    w("5. Within a family: the configuration with the best validation PR-AUC. Grids are small on purpose (validation has "
      f"{sc_val['frauds']} frauds in {sc_val['bursts']} bursts).")
    w("6. Isolation Forest (unsupervised) and the baselines are yardsticks, never deployed.\n")

    w("## 4. Data used\n")
    rows = []
    for col, title in ((PRIMARY, "chronological"), (SECONDARY, "random")):
        for part, s in results["scope"][col].items():
            rows.append([title, part, f"{s['rows']:,}", s["frauds"], s["bursts"], f"{s['effective_n']:.0f}",
                         f"{s['fraud_rate_pct']:.3f}%", f"{s['first_hour']:.1f}–{s['last_hour']:.1f}", f"{s['night_rows']:,}"])
    w(_table(rows, ["Split", "Part", "Rows", "Frauds", "Bursts", "Effective n", "Fraud rate", "Elapsed hours", "Night rows"]))
    w("\nExtra exact-duplicate copies are never trained on or evaluated. Bursts are computed once on all "
      f"{p['all_bursts']} fraud bursts of the file, so an attack split across parts stays one attack.\n")

    w("## 5. Model comparison on validation (selection set - optimistic)\n")
    w(f"Chronological validation: {_scope_line(sc_val)} These rows were used to choose, so their numbers flatter the chosen "
      "model; only section 8 (test) is unbiased.\n")
    rows = []
    for r in sorted(t["validation_table"], key=lambda r: -(r["pr_auc"] or 0)):
        mark = " **(chosen)**" if r["name"] == sel["chosen_config"] else ""
        rows.append([f"`{r['name']}`{mark}", r["family"], r["role"], r["imbalance"], _num(r["pr_auc"], ".3f"),
                     f"{_num(r['pr_auc_low'], '.2f')}–{_num(r['pr_auc_high'], '.2f')}", _num(r["roc_auc"], ".3f"),
                     _pct(r["recall"]), _pct(r["precision"]), _num(r.get("f1"), ".2f"), _num(r["fit_seconds"], ".1f")])
    w(_table(rows, ["Model", "Family", "Role", "Imbalance handling", "PR-AUC", "95% interval", "ROC-AUC",
                    f"Recall at {budget}/1,000", f"Precision at {budget}/1,000", f"F1 at {budget}/1,000", "Fit (s)"]))
    warn = {n: f["warnings"] for n, f in t["fit"].items() if f["warnings"]}
    w("\nTraining warnings: " + ("none." if not warn else "; ".join(f"`{n}`: {', '.join(v)}" for n, v in warn.items())) + "\n")
    w("![Validation PR-AUC by model](figures/05_model_comparison_validation.png)\n")
    w("![Precision-recall curves on validation](figures/05_pr_curves_validation.png)\n")

    w("## 6. How the model was chosen\n")
    rows = [[f, f"`{c['config']}`", _num(c["pr_auc"], ".3f"), _num(c["difference_vs_reference"], ".3f"),
             _num(c["difference_upper_bound"], ".3f"), "yes" if c["non_inferior"] else "no",
             _pct(sel["resample_win_share"].get(f))] for f, c in sel["comparisons"].items()]
    w(_table(rows, ["Family", "Best configuration", "Validation PR-AUC", "Shortfall vs best", "Upper bound of shortfall",
                    f"Within {sel['margin']}?", "Best PR-AUC in resamples"]))
    w(f"\nReference (best validation PR-AUC): **{sel['reference_family']}**. Chosen: **{sel['chosen_family']}** - "
      f"{sel['decided_by']}.")
    if sel["chosen_family"] == sel["reference_family"]:
        w("Because the chosen family also had the best validation score, its validation numbers carry a 'winner's curse' "
          "(chosen partly for lucky noise); the test numbers in section 8 are the honest ones.")
    else:
        w(f"This does not prove the families are equally good: it shows the data rules out a PR-AUC loss larger than "
          f"{_num(sel['comparisons'][sel['chosen_family']]['difference_upper_bound'], '.3f')} for the simpler choice.")
    near = [f"{f} (upper bound {c['difference_upper_bound']:.3f} vs margin {sel['margin']})" for f, c in sel["comparisons"].items()
            if not c["non_inferior"] and c["difference_upper_bound"] <= 1.25 * sel["margin"]]
    w("'Best PR-AUC in resamples' re-ranks the families by PR-AUC in every bootstrap resample. It does not re-apply the "
      "non-inferiority rule (that would need a bootstrap inside the bootstrap), so it shows how stable the PR-AUC ranking is, "
      "not how stable the decision is." + (f" Close to the margin: {'; '.join(near)}." if near else "") + "\n")
    fb = t.get("family_budget_comparison") or []
    if fb:
        w(f"**At the business operating point ({budget} alerts per 1,000 on validation):**\n")
        rows = [[r["family"] + (" **(chosen)**" if r["chosen"] else ""), f"`{r['config']}`", f"{r['frauds_alerted']} / {r['frauds']}",
                 _pct(r["recall"]), _pct(r["precision"]), _pct((r.get("fraud_value_caught_pct") or 0) / 100),
                 "-" if r["chosen"] else f"{100 * r['recall_difference_vs_chosen']:+.0f} points "
                 f"({100 * (r.get('recall_difference_low') or 0):+.0f} to {100 * (r.get('recall_difference_high') or 0):+.0f}): "
                 f"{r.get('recall_verdict')}"] for r in fb]
        w(_table(rows, ["Family", "Configuration", "Frauds alerted", "Recall", "Precision", "Fraud value alerted",
                        "Recall vs chosen (95%, paired)"]))
        w("\n" + family_budget_sentence(t, budget) + "\n")

    w("## 7. Does class weighting or SMOTE help?\n")
    imb = t["imbalance_comparison"]
    rows = []
    for r in imb:
        pr = ("-" if r.get("is_reference") else
              f"{r['difference_vs_none']:+.3f} ({_num(r['difference_low'], '+.3f')} to {_num(r['difference_high'], '+.3f')}): {r['verdict']}")
        rc = ("-" if r.get("is_reference") or r.get("recall_difference_vs_none") is None else
              f"{100 * r['recall_difference_vs_none']:+.0f} points ({100 * (r['recall_difference_low'] or 0):+.0f} to "
              f"{100 * (r['recall_difference_high'] or 0):+.0f}): {r['recall_verdict']}")
        rows.append([r["model"], f"`{r['name']}`", _num(r["pr_auc"], ".3f"), _pct(r["recall_at_primary_budget"]),
                     _num(r.get("budget_threshold"), ".4f"), pr, rc])
    w(_table(rows, ["Model", "Version", "Validation PR-AUC", f"Recall at {budget}/1,000", f"Threshold for {budget}/1,000",
                    "PR-AUC vs no rebalancing (95%) - ranking", f"Recall at {budget}/1,000 vs no rebalancing (95%) - operating point"]))
    w("\nSame model and settings, only the imbalance method differs; thresholds are chosen the same way for all. Two separate "
      "questions: does rebalancing improve the RANKING (PR-AUC), and does it catch more frauds at the review budget (recall)?")
    shifts = []
    for r in imb:
        ref = next((x for x in imb if x["model"] == r["model"] and x.get("is_reference")), None)
        if ref and not r.get("is_reference") and r.get("budget_threshold") is not None and ref.get("budget_threshold"):
            shifts.append(f"`{r['name']}` {r['budget_threshold']:.3f} vs {ref['budget_threshold']:.3f}")
    if shifts:
        moved_up = sum(1 for r in imb if not r.get("is_reference") and r.get("budget_threshold") is not None
                       and r["budget_threshold"] > next(x["budget_threshold"] for x in imb if x["model"] == r["model"] and x.get("is_reference")))
        w(f"Rebalancing also moves the scores: the threshold that fills the same budget is {'; '.join(shifts)} (no rebalancing) - "
          f"higher in {moved_up} of {len(shifts)} cases, i.e. the same transactions get higher scores. "
          "SMOTE was tried with Logistic Regression only.\n")
    else:
        w("SMOTE was tried with Logistic Regression only.\n")

    w("## 8. Test results (chronological split, scored once)\n")
    w(f"Scope: {_scope_line(sc_test)} The model was trained on elapsed hours 0–{dep['training_period']['max_elapsed_hour']:.1f} "
      "and has never seen these hours. Validation and test differ in time of day and fraud rate, so some change between them is "
      "expected even without the model getting worse.\n")
    rows = []
    for k, m in test["operating_points"].items():
        label = f"{k.split('_')[1]} alerts per 1,000" if k.startswith("budget") else "best F1 on validation"
        f1_ci = _ci(m["intervals"].get("f1"), lambda x: _num(x, ".2f"))
        rows.append([label, _num(m["threshold"], ".4f"), _num(m.get("validation_alerts_per_1000"), ".1f"), _num(m["alerts_per_1000"], ".1f"),
                     f"{m['tp']} / {m['actual_frauds']}", f"{_pct(m['recall'])} ({_ci(m['intervals']['recall'])})",
                     f"{_pct(m['precision'])} ({_ci(m['intervals']['precision'])})", f"{_num(m['f1'], '.2f')} ({f1_ci})",
                     f"{m['fp']:,}", _num(m["false_alarms_per_caught_fraud"], ".1f"), _pct((m.get("fraud_value_caught_pct") or 0) / 100)])
    w(_table(rows, ["Operating point", "Threshold", "Alerts/1,000 (validation)", "Alerts/1,000 (test)", "Frauds alerted",
                    "Recall (95%)", "Precision (95%)", "F1 (95%)", "False alarms", "False alarms per caught fraud", "Fraud value alerted"]))
    w("\nF1 weighs a missed fraud and a false alarm equally - a statistical convention, not a business rule - which is why the "
      "main operating point is the review budget, with F1 reported alongside.")
    lobo = test["leave_one_burst_out"]
    w(f"\nRemoving any ONE burst moves recall at {budget}/1,000 between {_pct(lobo.get('recall', {}).get('min'))} and "
      f"{_pct(lobo.get('recall', {}).get('max'))}, and PR-AUC between {_num(lobo.get('pr_auc', {}).get('min'), '.2f')} and "
      f"{_num(lobo.get('pr_auc', {}).get('max'), '.2f')}.")
    w(f"Best F1 that hindsight on the test rows could reach: {_num(test['hindsight_best_f1'], '.2f')} (not achievable in "
      f"practice - it would need the test labels to set the threshold); F1 at the validation-chosen best-F1 threshold: "
      f"{_num(test['operating_points']['max_f1']['f1'], '.2f')}.\n")
    r = test["ranking"]
    w(f"Ranking: PR-AUC {_num(r['pr_auc'], '.3f')} ({_num(r['pr_auc_lift'], '.0f')}x the fraud rate), ROC-AUC {_num(r['roc_auc'], '.3f')}, "
      f"recall at a 0.05% false-alarm rate {_pct(r.get('recall_at_fpr_0.05pct'))}, at 0.1% {_pct(r.get('recall_at_fpr_0.1pct'))}.\n")
    w("![Confusion matrix on test](figures/05_confusion_matrix_test.png)\n")
    if base:
        v14, rule, same = base["logreg_v14_only"], base["rule_amount_le1_or_gt500"], base["chosen_model_at_rule_alert_rate"]
        rows = [["Always legitimate", "0", "0", _pct(base["always_legitimate"]["accuracy"], 2), "0%"],
                ["Amount rule (0 < Amount <= 1 or > 500)", _num(rule["alerts_per_1000"], ".1f"), f"{rule['tp']} / {rule['actual_frauds']}",
                 _pct(rule["accuracy"], 2), _pct((rule.get("fraud_value_caught_pct") or 0) / 100)],
                ["Chosen model, same number of alerts as the rule (cut-off matched on these rows, scores only)",
                 _num(same["alerts_per_1000"], ".1f"), f"{same['tp']} / {same['actual_frauds']}",
                 _pct(same["accuracy"], 2), _pct((same.get("fraud_value_caught_pct") or 0) / 100)]]
        carried = base.get("chosen_model_at_rule_rate_validation_threshold")
        if carried:
            rows.append(["Chosen model, cut-off matched to the rule's alert rate on validation and carried over",
                         _num(carried["alerts_per_1000"], ".1f"), f"{carried['tp']} / {carried['actual_frauds']}",
                         _pct(carried["accuracy"], 2), _pct((carried.get("fraud_value_caught_pct") or 0) / 100)])
        rows += [
                [f"V14 only (Logistic Regression), {budget}/1,000 threshold from validation", _num(v14["alerts_per_1000"], ".1f"),
                 f"{v14['tp']} / {v14['actual_frauds']}", _pct(v14["accuracy"], 2), _pct((v14.get("fraud_value_caught_pct") or 0) / 100)],
                [f"Chosen model, {budget}/1,000", _num(op["alerts_per_1000"], ".1f"), f"{op['tp']} / {op['actual_frauds']}",
                 _pct(op["accuracy"], 2), _pct((op.get("fraud_value_caught_pct") or 0) / 100)]]
        w("### Baselines on the same test rows\n")
        w(_table(rows, ["Approach", "Alerts per 1,000", "Frauds alerted", "Accuracy", "Fraud value alerted"]))
        w(f"\nV14 alone (the strongest single feature in Phase 3): test PR-AUC {_num(v14['pr_auc'], '.3f')} vs "
          f"{_num(r['pr_auc'], '.3f')} for the chosen model - what the other 28 features add.\n")
    w("### Bursts in the test window\n")
    rows = [[b["burst_id"], _num(b["first_hour"], ".1f"), b["frauds"], b["frauds_alerted"], b["frauds_before_first_alert"],
             _money(b["fraud_value"]), _money(b["fraud_value_caught"])] for b in test["bursts"]]
    w(_table(rows, ["Burst", "Starts (elapsed hour)", "Frauds", "Alerted", "Frauds before the first alert", "Fraud value", "Value alerted"]))
    w("\nA bank acts after the first alert of an attack, so 'frauds before the first alert' is the part review could not have "
      "stopped even with instant review.\n")
    vc = test["value_concentration"]
    w(f"### Largest frauds\n\n{vc['frauds_for_half_of_value']} frauds carry half of the {_money(vc['fraud_value'])} test fraud value "
      f"(the 5 largest: {_num(vc['top5_share_pct'], '.0f')}%), so value-based percentages depend on a handful of transactions.\n")
    w(_table([[f["transaction_id"], _money(f["amount"]), _num(f["risk_score"], ".4f"), "yes" if f["alerted"] else "no"] for f in largest],
             ["transaction_id", "Amount", "Risk score", f"Alert at {budget}/1,000"]))
    w("")

    w("## 9. What the four outcomes mean for a bank\n")
    rows = [["True positive", "actual fraud, alerted", f"{op['tp']} frauds", "an analyst can stop it if the review is in time"],
            ["False negative", "actual fraud, no alert", f"{op['fn']} frauds, {_money(op.get('fraud_value_missed'))} value",
             "likely loss, chargeback work, an unhappy customer"],
            ["False positive", "legitimate, alerted", f"{op['fp']:,} transactions", "analyst time; a genuine customer may be called or blocked"],
            ["True negative", "legitimate, no alert", f"{op['tn']:,} transactions", "nothing happens"]]
    w(_table(rows, ["Outcome", "Meaning", f"Test count at {budget}/1,000", "Banking consequence"]))
    w("\nThe data shows counts and amounts only. It does **not** show review cost, customer friction, chargebacks, recoveries "
      "or who bears a loss, so this report puts no money value on alerts. A few 'false positives' could also be fraud that was "
      "never detected and labelled.\n")
    w("**Break-even view (validation, selection set).** Each row raises the alert budget. To compare ANY two budgets A < B, "
      "divide the extra fraud value alerted by the extra alerts: moving from A to B pays off only if reviewing one alert costs "
      "less than that - assuming a reviewed fraud is fully prevented and a missed one fully lost. Do not stop at the first "
      "small step: the steps are uneven, because each rests on the few extra frauds shown.\n")
    rows = [[b["alerts_per_1000_budget"], _int(b["alerts"]), b["frauds_caught"], _money(b["fraud_value_caught"]), _money(b["value_per_alert"]),
             "-" if b.get("extra_frauds") is None else b["extra_frauds"], _money(b.get("largest_extra_fraud")),
             _money(b.get("extra_value_per_extra_alert"))] for b in t["break_even_validation"]]
    w(_table(rows, ["Budget (per 1,000)", "Alerts", "Frauds alerted", "Fraud value alerted", "Value per alert",
                    "Extra frauds vs previous row", "Largest extra fraud", "Extra value per extra alert"]))
    w("")

    w("## 10. Threshold choice and its stability\n")
    rows, swing = [], {}
    n_val = sc_val["frauds"]
    for k, thr in t["thresholds"].items():
        st = t["threshold_stability"][k]
        vm = t["validation_operating_points"][k]
        lo_r, hi_r = sorted([st["validation_recall_at_p05"] or 0, st["validation_recall_at_p95"] or 0])
        swing[k] = int(round((hi_r - lo_r) * n_val))
        rows.append([k.replace("_", " "), _num(thr, ".4f"), f"{_num(st['threshold_p05'], '.4f')}–{_num(st['threshold_p95'], '.4f')}",
                     _num(vm["alerts_per_1000"], ".1f"),
                     f"{_num(st['validation_alerts_per_1000_at_p95'], '.1f')}–{_num(st['validation_alerts_per_1000_at_p05'], '.1f')}",
                     f"{_pct(lo_r)}–{_pct(hi_r)} ({_n(swing[k], 'fraud')} of {n_val})", _pct(vm["recall"]), _pct(vm["precision"])])
    w(_table(rows, ["Operating point", "Threshold", "90% range (resampled validation)", "Validation alerts/1,000",
                    "Alerts/1,000 across that range", "Validation recall across that range", "Validation recall (optimistic)",
                    "Validation precision (optimistic)"]))
    primary_key, f1_key = f"budget_{budget}", "max_f1"
    if primary_key in swing and f1_key in swing:
        steadier = ("the budget threshold is the steadier one in terms of frauds caught" if swing[primary_key] < swing[f1_key]
                    else "the budget threshold is not steadier than the best-F1 one in terms of frauds caught"
                    if swing[primary_key] > swing[f1_key] else "both are equally steady in terms of frauds caught")
        w(f"\nAcross resampled validation sets the {budget}/1,000 threshold changes recall by {_n(swing[primary_key], 'fraud')} of "
          f"{n_val}, the best-F1 threshold by {_n(swing[f1_key], 'fraud')}: {steadier}. The budget threshold does move the alert "
          "volume (see the alerts column), because many of the top-scored validation rows are frauds. The main reason for the "
          "budget rule is review capacity (rule 3), not stability.\n")
    w("![Recall and precision against the number of alerts](figures/05_threshold_tradeoff_validation.png)\n")

    w("## 11. Random split - an optimistic upper bound\n")
    w(f"The chosen configuration (`{rnd['like_for_like']['config']}`) was refit on random-split training rows; its thresholds "
      "were chosen on random validation with the same rules, and its test rows were scored once. Scope: "
      f"{_scope_line(results['scope'][SECONDARY]['test'])}\n")
    w(f"{rnd['test_frauds_sharing_a_burst_with_training_frauds']} of {rnd['test_frauds']} random-test frauds belong to an attack "
      "that also has frauds among the training rows, so this split tests recognising attacks already seen. That bias is not "
      "covered by any interval.\n")
    rows = []
    for title, ev, sc in (("Chronological (main)", test, sc_test), ("Random (upper bound)", r_test, results["scope"][SECONDARY]["test"])):
        o = ev["operating_points"][key]
        rows.append([title, f"{sc['fraud_rate_pct']:.3f}%", _num(ev["ranking"]["roc_auc"], ".3f"),
                     _pct(ev["ranking"].get("recall_at_fpr_0.05pct")), _pct(ev["ranking"].get("recall_at_fpr_0.1pct")),
                     _num(ev["ranking"]["pr_auc"], ".3f"), _pct(o["recall"]), _pct(o["precision"]),
                     _pct(o.get("precision_at_reference_prevalence"))])
    w(_table(rows, ["Test set", "Fraud rate", "ROC-AUC", "Recall at 0.05% FPR", "Recall at 0.1% FPR", "PR-AUC",
                    f"Recall at {budget}/1,000", "Precision", f"Precision if fraud rate were {p['reference_prevalence'] * 100:.3f}%"]))
    w("\nPR-AUC and precision rise with the fraud rate, which differs between these test sets. ROC-AUC, recall at a fixed "
      "false-alarm rate and the re-expressed precision remove that effect, so they are the fair way to compare the two splits.\n")
    wc = rnd["would_have_chosen"]
    w(f"Robustness check: using random validation alone, the same rule would have chosen **{wc['chosen_family']}** "
      f"(`{wc['chosen_config']}`).\n")
    rows = [[k, f"{v['rows']:,}", v["frauds"], v["bursts"], _num(v["alerts_per_1000"], ".1f"), _pct(v["recall"]), _pct(v["precision"])]
            for k, v in rnd["night_day_test"].items()]
    w("Night vs day on the random test (the chronological holdouts contain no night hours, so this is the only - burst-entangled - "
      "evidence about nights):\n")
    w(_table(rows, ["Hours", "Rows", "Frauds", "Bursts", "Alerts per 1,000", "Recall", "Precision"]))
    w("")

    exp = results["time_of_day_experiment"]
    w("## 12. Does the hour of day help? (experiment)\n")
    w("Logistic Regression (class weights, alpha 10) with and without the ASSUMED hour of day (whole hours, as sine and cosine); "
      "everything else identical. Expected beforehand: with about a dozen bursts, probably no clear answer.\n")
    rows = []
    for k in ("main", "secondary"):
        e = exp[k]
        if e.get("skipped"):
            rows.append([e["label"], "-", "-", "-", e["skipped"]])
            continue
        rows.append([e["label"], f"{e['evaluate']['frauds']} / {e['evaluate']['bursts']}", _num(e["pr_auc_base"], ".3f"),
                     _num(e["pr_auc_base_plus_time"], ".3f"),
                     f"{e['difference']:+.3f} ({_num(e['difference_low'], '+.3f')} to {_num(e['difference_high'], '+.3f')}): {e['verdict']}"])
    w(_table(rows, ["Check", "Frauds / bursts evaluated", "PR-AUC without hour", "PR-AUC with hour", "Difference (95%) and verdict"]))
    w("\nThe main check uses only chronological TRAINING rows (fit on day 1, evaluate on day 2 up to hour 33), so no validation or "
      "test label was touched. The hour feature is not part of the saved model either way: the midnight start is an assumption.\n")

    imp = results["importance"]
    w("## 13. Which inputs does the model rely on?\n")
    w(f"Permutation importance on validation ({imp['repeats']} shuffles per feature): how much PR-AUC drops when a feature's values "
      "are shuffled. The Phase 3 top features are strongly correlated with each other, so they are also shuffled together as "
      "one block - shuffled one at a time, the others stand in and each looks less important than the group is.\n")
    rows = [[f"`{r['feature']}`" if not r["is_block"] else f"block: {r['feature']}", _num(r["pr_auc_drop_mean"], ".3f"),
             _num(r["pr_auc_drop_sd"], ".3f"), _pct(r["share_of_repeats_with_drop"])] for r in imp["permutation_validation"][:12]]
    w(_table(rows, ["Feature", "Mean PR-AUC drop", "SD across shuffles", "Shuffles with a drop"]))
    w("\nV1-V28 are anonymised PCA components: this shows which components the model relies on, not WHY a transaction was flagged.\n")
    if imp.get("logistic_coefficients"):
        coef = imp["logistic_coefficients"]
        disagree = [c["feature"] for c in coef if c.get("agrees_with_eda") is False]
        w(f"Logistic Regression coefficients (standardised inputs): {len(disagree)} of {len(coef)} have the opposite sign to the "
          f"Phase 3 direction{(' (' + ', '.join(disagree[:8]) + ')') if disagree else ''}. With correlated inputs a sign can flip "
          "while the model still ranks well, so these signs are not interpreted.\n")
    w("![Permutation importance](figures/05_permutation_importance.png)\n")

    w("## 14. Is the risk score a probability?\n")
    rows = []
    for title, rel in (("validation", t["reliability_validation"]), ("test", test["reliability"])):
        for b in rel:
            if b["rows"]:
                rows.append([title, b["risk_score_band"], f"{b['rows']:,}", b["actual_frauds"], _num(b.get("sum_risk_score"), ".1f"),
                             _pct_sig(b["mean_risk_score"]), _pct_sig(b["actual_fraud_rate"])])
    w(_table(rows, ["Rows", "Risk score band", "Transactions", "Actual frauds", "Scores add up to (frauds if probabilities)",
                    "Average risk score (as %)", "Actual fraud rate"]))
    w("")
    w(calibration_text(t, test))
    w("")
    w("![Average risk score vs actual fraud rate](figures/05_reliability.png)\n")
    w("![Risk score by actual class](figures/05_risk_score_distribution.png)\n")

    w("## 15. The saved model and how to use it\n")
    tp_ = dep["training_period"]
    w(f"- `models/fraud_model.pkl` (git-ignored) holds the fitted pipeline, the threshold ({_num(dep['threshold'], '.4f')}, rule: "
      f"{dep['threshold_rule']}), the feature list and library versions; `models/fraud_model_metadata.json` describes it.")
    w(f"- It is the exact model that was tested: trained on {tp_['rows']:,} chronological training rows ({tp_['frauds']} frauds, "
      f"elapsed hours 0–{tp_['max_elapsed_hour']:.1f}) and NOT refit afterwards, so its threshold and test scores belong together.")
    w("- Reusable prediction function:\n")
    w("```python\nfrom src.fraud_detection import load_model, predict_transactions\n"
      "bundle = load_model()                       # only load .pkl files you created yourself\n"
      "alerts = predict_transactions(new_rows, bundle)   # risk_score, decision_threshold, predicted_fraud\n```\n")
    w("`predicted_fraud = 1` means 'alert for manual review'. If the input has `Time`, an `in_training_period` column marks rows "
      "the model was trained on (their scores are not out-of-sample).\n")

    c = dep["phase6_contract"]
    w("## 16. Rules for Phase 6 (risk analysis and dashboard)\n")
    w(f"- Dashboard rows: {c['dashboard_rows']}.")
    w(f"- Choose bands and thresholds on {c['choose_bands_and_thresholds_on']}; report performance and exposure on {c['report_performance_and_exposure_on']}.")
    if c.get("part_in_the_database"):
        w(f"- In the CSV the `part` column says which is which; in the database {c['part_in_the_database']}.")
    w(f"- Coverage: model scores exist for {c['coverage']['rows']:,} of {c['coverage']['all_rows']:,} transactions "
      f"({c['coverage']['frauds']} of {c['coverage']['all_frauds']} actual frauds, {_money(c['coverage']['fraud_value'])} of "
      f"{_money(c['coverage']['all_fraud_value'])} fraud value) - say so wherever model-based figures appear next to all-rows KPIs.")
    w("- Allowed: " + "; ".join(c["allowed"]) + ".")
    w("- Not allowed: " + "; ".join(c["forbidden"]) + ".")
    w(f"- {c['comparison_rows']}.\n")

    w("## 17. What this report may and may not claim\n")
    w(f"- **May:** 'In the chronological test window (elapsed hours {sc_test['first_hour']:.1f}–{sc_test['last_hour']:.1f}), the model "
      f"raised {op['alerts']:,} alerts; {op['tp']} of them were actual frauds; it alerted on {op['tp']} of the {op['actual_frauds']} "
      "labelled frauds.'")
    w("- **May not:** 'detects N% of fraud' as a general claim; 'probability of fraud'; 'would have saved X'; calling a flagged "
      "transaction 'fraud'; any currency symbol (the currency is not stated).\n")

    w("## 18. Limitations\n")
    w(f"- Two days of data. The chronological test covers only {_window(sc_test)}, with {_n(sc_test['bursts'], 'independent burst')}; "
      "intervals are approximate and the result may not hold on other days, at night, or after fraudsters adapt.")
    w("- The publisher's PCA (V1-V28) was fitted on all rows, test rows included; its effect cannot be removed.")
    w("- Labels may miss undetected fraud. Amounts have no currency; recoveries and chargebacks are unknown.")
    w(f"- Scores are not calibrated probabilities; calibrating on {sc_val['frauds']} validation frauds would itself be fragile.")
    w("- The random split overstates performance because most test frauds belong to attacks seen in training.")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
def _title(fig, ax, text: str, subtitle: str) -> None:
    """Title + subtitle a fixed distance (in inches) above the plot, whatever the figure height."""
    height = fig.get_figheight()
    top = ax.get_position().y1
    fig.canvas.draw()                      # so tick labels have a size: align the title with their left edge
    left = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x0
    fig.text(left, top + 0.62 / height, text, fontsize=13, fontweight="semibold", color=INK, ha="left", va="bottom")
    fig.text(left, top + 0.34 / height, subtitle, fontsize=9.5, color=INK_SECONDARY, ha="left", va="bottom")


def _plain_numbers(axis) -> None:
    """Log-scale axes with ordinary numbers (0.1, 1, 10, 1,000) instead of powers of ten."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def plot_model_comparison(results: dict) -> plt.Figure:
    t = results[PRIMARY]
    rows = sorted(t["validation_table"], key=lambda r: r["pr_auc"] or 0)
    chosen = t["selection"]["chosen_config"]
    sc = results["scope"][PRIMARY]["validation"]
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        is_chosen = r["name"] == chosen
        color = INK if is_chosen else GREY
        if r["pr_auc_low"] is not None:
            ax.plot([r["pr_auc_low"], r["pr_auc_high"]], [i, i], color=color, lw=2 if is_chosen else 1.2, solid_capstyle="round")
        ax.plot(r["pr_auc"], i, "o", ms=8 if is_chosen else 6, color=color, mec="white", mew=1.5, zorder=3)
    labels = [f"{r['name']}  ({r['role']})" + ("  - chosen" if r["name"] == chosen else "") for r in rows]
    ax.set_yticks(range(len(rows)), labels, fontsize=8.5)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK if r["name"] == chosen else INK_SECONDARY)
        tick.set_fontweight("semibold" if r["name"] == chosen else "normal")
    prevalence = sc["fraud_rate_pct"] / 100
    ax.axvline(prevalence, color=AXIS, lw=1, ls="--")
    ax.text(prevalence + 0.01, len(rows) - 0.4, "no-skill level (fraud rate)", fontsize=8, color=INK_SECONDARY, va="top")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Validation PR-AUC (average precision) - higher ranks frauds better")
    ax.grid(axis="y", visible=False)
    _title(fig, ax, "Which model ranks actual frauds above legitimate payments best?",
           f"Chronological validation = the selection set (optimistic). {sc['frauds']} frauds in {sc['bursts']} bursts; "
           "lines = 95% burst-bootstrap interval (approximate)")
    return fig


def plot_pr_curves(results: dict, artifacts: dict) -> plt.Figure:
    t = results[PRIMARY]
    winners = t["selection"]["family_winners"]
    chosen = t["selection"]["chosen_config"]
    y = artifacts["df_parts"][PRIMARY]["validation"][config.TARGET_COLUMN].to_numpy()
    scores = artifacts["scores"][PRIMARY]["validation"]
    series = [(f"{f}: {n}", n) for f, n in winners.items()]
    for extra, label in (("logreg_v14_only", "Baseline: V14 only"), ("isolation_forest", "Isolation Forest (unsupervised)")):
        if extra in scores:
            series.append((label, extra))
    fig, ax = plt.subplots(figsize=(8, 5))
    # The chosen model is the dark line; every other line is grey with its OWN dash pattern, so each stays identifiable
    # without colour. Baselines get the loosest patterns.
    family_dashes = iter([(0, (6, 2)), (0, (6, 2, 1, 2)), (0, (2, 1.5)), (0, (8, 2, 1, 2, 1, 2))])
    styles = {"logreg_v14_only": (0, (3, 3)), "isolation_forest": (0, (1, 2))}
    for label, name in series:
        curve = me.threshold_curve(y, scores[name])
        is_chosen = name == chosen
        ls = "-" if is_chosen else styles.get(name) or next(family_dashes)
        ax.step(np.r_[0, curve["recall"]], np.r_[1, curve["precision"]], where="post",
                color=INK if is_chosen else GREY, lw=2.2 if is_chosen else 1.4, ls=ls,
                label=label + ("  (chosen)" if is_chosen else ""), zorder=3 if is_chosen else 2)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall - share of actual frauds alerted")
    ax.set_ylabel("Precision - share of alerts that are actual frauds")
    ax.legend(loc="lower left", fontsize=8.5, handlelength=3.5)
    _title(fig, ax, "How many false alarms does each model need to catch more fraud?",
           f"Validation precision-recall curves (selection set); a useless model would sit at precision {100 * y.mean():.2f}% "
           "(the fraud rate)")
    return fig


def plot_threshold_tradeoff(results: dict, artifacts: dict) -> plt.Figure:
    t = results[PRIMARY]
    chosen = t["selection"]["chosen_config"]
    y = artifacts["df_parts"][PRIMARY]["validation"][config.TARGET_COLUMN].to_numpy()
    s = artifacts["scores"][PRIMARY]["validation"][chosen]
    curve = me.threshold_curve(y, s)
    per_1000 = 1000 * curve["alerts"] / len(y)
    keep = per_1000 >= 0.1
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.step(per_1000[keep], curve["recall"][keep], where="post", color=INK, lw=2)
    ax.step(per_1000[keep], curve["precision"][keep], where="post", color=INK, lw=1.6, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 100)
    ax.set_ylim(0, 1.05)
    for budget in results["protocol"]["alert_budgets_per_1000"]:
        ax.axvline(budget, color=AXIS, lw=1)
        ax.text(budget * 1.05, 1.02, f"{budget}/1,000" + (" (main)" if budget == results["protocol"]["primary_budget_per_1000"] else ""),
                fontsize=8, color=INK_SECONDARY, va="bottom")
    label_x = 60.0                                           # direct labels inside the plot, next to each line
    at = curve[per_1000 <= label_x]
    if len(at):
        ax.text(label_x, float(at["recall"].iloc[-1]) + 0.04, "recall", ha="center", fontsize=9, color=INK)
        ax.text(label_x, float(at["precision"].iloc[-1]) + 0.04, "precision", ha="center", fontsize=9, color=INK)
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks)
    _plain_numbers(ax.xaxis)
    ax.set_xlabel("Alerts per 1,000 transactions (log scale) - the review workload")
    ax.set_ylabel("Share")
    _title(fig, ax, "More alerts catch more fraud, but a growing share of them are false",
           f"Chosen model on chronological validation (selection set); solid = recall, dashed = precision")
    return fig


def plot_confusion(results: dict) -> plt.Figure:
    budget = results["protocol"]["primary_budget_per_1000"]
    op = results[PRIMARY]["test"]["operating_points"][f"budget_{budget}"]
    cells = {(0, 0): ("True negative", op["tn"], "legitimate, no alert"), (0, 1): ("False positive", op["fp"], "legitimate, alerted"),
             (1, 0): ("False negative", op["fn"], "actual fraud, missed"), (1, 1): ("True positive", op["tp"], "actual fraud, alerted")}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (r, c), (name, count, desc) in cells.items():
        ax.add_patch(Rectangle((c, 1 - r), 1, 1, facecolor=LIGHT, edgecolor="white", lw=3))
        ax.text(c + 0.5, 1 - r + 0.62, f"{count:,}", ha="center", va="center", fontsize=18, fontweight="semibold", color=INK)
        ax.text(c + 0.5, 1 - r + 0.36, name, ha="center", va="center", fontsize=9.5, color=INK)
        ax.text(c + 0.5, 1 - r + 0.2, desc, ha="center", va="center", fontsize=8.5, color=INK_SECONDARY)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["No alert", "Alert (predicted fraud)"])
    ax.set_yticks([0.5, 1.5], ["Actual fraud", "Actual legitimate"])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _title(fig, ax, "What happened to every test transaction?",
           f"Chronological test, scored once; {budget} alerts per 1,000 threshold chosen on validation")
    return fig


def plot_score_distribution(results: dict, artifacts: dict) -> plt.Figure:
    chosen = results[PRIMARY]["selection"]["chosen_config"]
    budget = results["protocol"]["primary_budget_per_1000"]
    threshold = results[PRIMARY]["thresholds"][f"budget_{budget}"]
    y = artifacts["df_parts"][PRIMARY]["validation"][config.TARGET_COLUMN].to_numpy()
    s = artifacts["scores"][PRIMARY]["validation"][chosen]
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(s[y == 0], bins=bins, color=COLORS["legitimate"], alpha=0.85, label=f"actual legitimate ({(y == 0).sum():,})",
            edgecolor="white", linewidth=0.5)
    # Frauds as an OUTLINE on top: legitimate bars in the same bin stay visible (e.g. false alarms at the very top).
    ax.hist(s[y == 1], bins=bins, color=COLORS["fraud"], histtype="step", linewidth=2, label=f"actual fraud ({(y == 1).sum()})")
    ax.set_yscale("log")
    _plain_numbers(ax.yaxis)
    ax.axvline(threshold, color=INK, lw=1.2, ls="--")
    ax.text(threshold, ax.get_ylim()[1] * 0.6, f"  threshold ({budget}/1,000)", fontsize=8.5, color=INK, va="top")
    ax.set_xlabel("Risk score (used as a ranking, not calibrated as a probability)")
    ax.set_ylabel("Transactions (log scale)")
    ax.legend(loc="upper center", fontsize=8.5)
    _title(fig, ax, "Do actual frauds get higher risk scores?", "Chosen model, chronological validation rows")
    return fig


def plot_reliability(results: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for title, rel, color, marker in (("validation", results[PRIMARY]["reliability_validation"], INK, "o"),
                                      ("test", results[PRIMARY]["test"]["reliability"], GREY, "s")):
        pts = [(b["mean_risk_score"], b["actual_fraud_rate"], b["rows"]) for b in rel
               if b["rows"] >= MIN_BAND_ROWS and b["actual_fraud_rate"] and b["mean_risk_score"]]
        if pts:
            x, yv, n = zip(*pts)
            ax.plot(x, yv, marker=marker, color=color, lw=1.5, ms=6, label=title)
            for xi, yi, ni in zip(x, yv, n):     # validation counts below-right, test counts above-left
                ax.annotate(f"{ni:,}", (xi, yi), textcoords="offset points",
                            xytext=(-8, 6) if title == "test" else (8, -12), ha="right" if title == "test" else "left",
                            fontsize=7.5, color=INK_SECONDARY)
    ax.plot([1e-6, 1], [1e-6, 1], color=AXIS, ls="--", lw=1)
    ax.text(3e-5, 1.0e-5, "where probabilities would lie", rotation=38, fontsize=8, color=INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-6, 1.5)
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel("Average risk score in the band (log)")
    ax.set_ylabel("Actual fraud rate in the band (log)")
    ax.legend(loc="upper left", fontsize=8.5)
    _title(fig, ax, "How close does the risk score come to the actual fraud rate?",
           f"Chosen model; score bands with at least {MIN_BAND_ROWS} transactions (labels = transactions in the band)")
    return fig


def plot_importance(results: dict) -> plt.Figure:
    rows = results["importance"]["permutation_validation"][:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        color = INK if r["is_block"] else GREY
        ax.barh(i, r["pr_auc_drop_mean"], color=color, height=0.6)
        ax.plot([r["pr_auc_drop_mean"] - r["pr_auc_drop_sd"], r["pr_auc_drop_mean"] + r["pr_auc_drop_sd"]], [i, i], color=INK, lw=1)
    block_size = len(results["importance"].get("block") or [])
    labels = [(f"{block_size} top EDA features, shuffled together" if r["is_block"] else r["feature"]) for r in rows]
    ax.set_yticks(range(len(rows)), labels, fontsize=9)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel("Drop in validation PR-AUC when shuffled (mean ± SD)")
    ax.grid(axis="y", visible=False)
    _title(fig, ax, "Which inputs does the chosen model rely on?",
           "Anonymised PCA components: shows reliance, not the business reason for an alert")
    return fig


def load_artifacts(scores_path: Path | None = None, df: pd.DataFrame | None = None) -> dict:
    """Rebuild what the charts need (rows per part + every saved score array) from the files a run wrote,
    checking that the saved transaction ids line up with the processed data."""
    from src.data_loader import load_processed_data
    from src.fraud_detection import SCORES_PATH

    data = np.load(Path(scores_path or SCORES_PATH))
    df = load_processed_data() if df is None else df
    artifacts: dict = {"df_parts": {}, "scores": {}}
    for column in (PRIMARY, SECONDARY):
        parts = {p: df[df[column] == p] for p in ("validation", "test")}
        artifacts["df_parts"][column] = parts
        artifacts["scores"][column] = {}
        for part, rows in parts.items():
            saved_ids = data[f"{column}__{part}__transaction_id"]
            if not np.array_equal(saved_ids, rows["transaction_id"].to_numpy()):
                raise ValueError(f"Saved scores for {column}/{part} do not match the processed data - re-run python -m src.fraud_detection")
            prefix = f"{column}__{part}__"
            artifacts["scores"][column][part] = {k[len(prefix):]: data[k] for k in data.files
                                                 if k.startswith(prefix) and not k.endswith("__transaction_id")}
    return artifacts


def main() -> None:
    """Rebuild reports/model_performance.md and the 05_*.png charts from saved results (seconds, no retraining)."""
    import json

    from src.fraud_detection import RESULTS_PATH

    results = json.loads(Path(RESULTS_PATH).read_text(encoding="utf-8"))
    path = write_report(results, load_artifacts())
    print(f"Rebuilt {path.relative_to(config.PROJECT_ROOT)} and reports/figures/05_*.png from saved results.")


def write_report(results: dict, artifacts: dict, report_path: Path | None = None, figures_dir: Path | None = None) -> Path:
    report_path = Path(report_path or REPORT_PATH)
    figures_dir = Path(figures_dir or config.FIGURES_DIR)
    apply_style()
    figures = {"05_model_comparison_validation": plot_model_comparison(results),
               "05_pr_curves_validation": plot_pr_curves(results, artifacts),
               "05_threshold_tradeoff_validation": plot_threshold_tradeoff(results, artifacts),
               "05_confusion_matrix_test": plot_confusion(results),
               "05_risk_score_distribution": plot_score_distribution(results, artifacts),
               "05_reliability": plot_reliability(results),
               "05_permutation_importance": plot_importance(results)}
    for name, fig in figures.items():
        save_figure(fig, name, figures_dir)
        plt.close(fig)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(results), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    main()
