"""
Phase 6 reports: reports/risk_analysis.md, reports/business_insights.md and the 06_*.png charts, generated from the
results of ``src.risk_analysis.run_risk_analysis`` (plus the Phase 3 and Phase 5 results files). Every number and every
verdict word is computed; nothing is typed by hand.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src import config
from src.plot_style import AXIS, INK, INK_SECONDARY, apply_style, save_figure

GREY = "#9c9c9c"
BAND_SHADES = {"High": INK, "Medium": "#666666", "Low": "#c2c2c2"}       # one ordered (sequential) ramp, dark = riskier
EDA_SUMMARY = config.REPORTS_DIR / "eda_summary.json"
SMALL_STEP_FRAUDS = 3        # a budget step resting on this many extra frauds or fewer is "not distinguishable"


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------
def _num(x, spec=".2f", none="n/a"):
    return none if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, spec)


def _pct(x, digits=0, none="n/a"):
    return none if x is None else f"{100 * x:.{digits}f}%"


def _money(x):
    return "n/a" if x is None else f"{x:,.2f}"


def _n(count, word, plural=None):
    count = int(count)
    return f"{count:,} {word if count == 1 else (plural or word + 's')}"


def _table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _clock(h):
    m = int(np.floor((h % 24) * 60))
    return f"{m // 60:02d}:{m % 60:02d}"


def _window(s):
    night = "no night rows" if s["night_rows"] == 0 else f"{s['night_rows']:,} night rows"
    return (f"elapsed hours {s['first_hour']:.1f}–{s['last_hour']:.1f} (assumed clock {_clock(s['first_hour'])}–"
            f"{_clock(s['last_hour'])}), {night}")


def _coverage_line(results, part):
    s = results["scope"][part]
    whole = results["whole_file"]["deduplicated"]
    return (f"*{part.capitalize()} rows only: {s['rows']:,} transactions, {_n(s['frauds'], 'labelled fraud')} in "
            f"{_n(s['bursts'], 'burst')}, labelled fraud value {_money(s['fraud_value'])} "
            f"({_pct(s['fraud_value'] / whole['fraud_value'], 1)} of the de-duplicated file's), {_window(s)}.*")


def _band(results, part, name):
    return next(b for b in results[part]["bands"] if b["band"] == name)


def _scenario(results, part, budget):
    return next(s for s in results[part]["scenarios"] if s["budget_per_1000"] == float(budget))


def _queue(results, part, capacity, policy):
    return next(r for r in results["queue"]["table"][part] if r["capacity_per_hour"] == capacity and r["policy"] == policy)


def false_positive_text(fp: dict) -> str:
    """The stricter best-F1 cut-off versus the High band: validation (in-sample for best-F1) and test afterwards."""
    d, h, f = fp["difference"], fp["high_band"], fp["max_f1"]
    text = (f"On validation, Phase 5's stricter best-F1 cut-off would have raised {f['alerts']} alerts instead of {h['alerts']}: "
            f"{d['false_alarms_removed']} fewer false alarms for {_n(d['frauds_lost'], 'fewer labelled fraud')} "
            f"({_money(d['fraud_value_lost'])} labelled value). That comparison flatters the best-F1 cut-off, because it was FITTED "
            "on these same validation labels.")
    if f.get("recall_swing_frauds") is not None and h.get("recall_swing_frauds") is not None:
        text += (f" It is also unstable: across resampled validation sets its recall moves by {f['recall_swing_frauds']} frauds, "
                 f"against {h['recall_swing_frauds']} for the budget cut-off.")
    after = fp.get("test_after_the_choice")
    if after:
        share = (after["fraud_value_lost"] / after["fraud_value"]) if after.get("fraud_value") else None
        text += (f" What happened on test afterwards (Phase 5's single test scoring - reported, not used to choose): "
                 f"{after['false_alarms_removed']} fewer false alarms, {_n(after['frauds_lost'], 'fewer labelled fraud')}, and "
                 f"{_money(after['fraud_value_lost'])} less labelled fraud value alerted"
                 + (f" ({_pct(share)} of the test window's fraud value)" if share is not None else "") + ".")
    return text + (" Levers that usually cut false alarms most - customer history, device, merchant, allow-lists - are not "
                   "in this data.")


def drift_verdict(score: dict) -> str:
    """What the score-PSI comparison can and cannot say (computed)."""
    v, null, day = score["validation_to_test"], score["null_95th_percentile"], score.get("within_daytime_reference")
    above_chance = v > null
    text = ("larger than chance alone (random samples reach " + f"{null:.4f})" if above_chance
            else f"within what chance alone produces ({null:.4f})")
    if day is not None:
        text += (f" and larger than the shift inside the daytime validation window ({day:.4f})" if v > day else
                 f" and no larger than the shift inside the daytime validation window ({day:.4f})")
    text += ("; validation is daytime and test is evening, so with these two windows a time-of-day effect cannot be "
             "separated from real drift")
    if score.get("alert_region_share") is not None:
        text += f". Only {_pct(score['alert_region_share'])} of it comes from the score range where alerts happen"
    return text


# ---------------------------------------------------------------------------
# reports/risk_analysis.md
# ---------------------------------------------------------------------------
def build_risk_report(results: dict, artifacts: dict | None = None) -> str:
    c = results["config"]
    high, med = c["high_per_1000"], c["medium_per_1000"]
    primary_budget = float(high)
    th_v, th_t = _band(results, "validation", "High"), _band(results, "test", "High")
    sc_t = _scenario(results, "test", primary_budget)
    sc_v = _scenario(results, "validation", primary_budget)
    q = results["queue"]
    chosen, cap = q["chosen_policy"], q["primary_capacity"]
    qt, qf = _queue(results, "test", cap, chosen), _queue(results, "test", cap, c["default_policy"])
    names = q.get("policy_names", {})
    ex = results["explanations"]
    mon = results["monitoring"]
    out: list[str] = []
    w = out.append

    w("# Financial risk analysis (Phase 6)\n")
    w(f"Generated by `python -m src.risk_analysis` on {date.today().isoformat()} for model `{results['model_name']}`. "
      f"Configuration fingerprint `{c['fingerprint']}`{'' if c['is_default'] else ' - a WHAT-IF run, not the pre-registered one'}. "
      "Every number is computed from the data, the saved model and its out-of-sample scores; nothing is typed by hand.\n")
    w("**Rules:** every cut-off and every choice below comes from VALIDATION rows; TEST rows are only reported ('what happened "
      "after the choice'). The risk score is used only for its ORDER - never multiplied by an amount or added up. An alert is a "
      "prediction sent to review, never confirmed fraud. Fraud values are LABELLED values, gross (before any recovery); the "
      "currency is not stated in the data.\n")

    w("## 1. Summary\n")
    w(f"- **Risk bands** (cut-offs chosen on validation): **High** = top {high:g} per 1,000 transactions (score ≥ "
      f"{c['high_cut_off']:.4f}, send to manual review); **Medium** = next {med - high:g} per 1,000 (score ≥ {c['medium_cut_off']:.4f}, "
      "watch list, descriptive); **Low** = the rest (not alerted - which is not the same as safe).")
    w(f"- **Test window** ({_window(results['scope']['test'])}): the High band held {th_t['rows']:,} transactions "
      f"({th_t['per_1000']:.1f} per 1,000) and {th_t['actual_frauds']} of {results['scope']['test']['frauds']} labelled frauds "
      f"(lift {_num(th_t['lift'], '.0f')}x, {th_t['verdict']}); {_n(th_t['genuine_payments'], 'genuine payment')} were alerted "
      f"({_num(th_t['genuine_per_hour'], '.1f')} per hour).")
    r_t = sc_t["review_after_latency"]
    lobo0 = r_t["0"].get("leave_one_burst_out") or [None, None]
    drop = sc_t.get("drop_5_to_15_minutes") or {}
    w(f"- **Labelled fraud value touched by alerts** (test, High band): {_pct(sc_t['hold']['share'])} of {_money(results['scope']['test']['fraud_value'])} "
      f"- reachable only if those payments were HELD in real time ({_n(sc_t['genuine_held'], 'genuine payment')} would be held too). "
      f"With a manual review AFTER the payment, only later attempts in the same burst arrive after the review: "
      f"{_pct(r_t['0']['share'])} of the labelled value with instant review (between {_pct(lobo0[0])} and {_pct(lobo0[-1])} if any one "
      f"burst is left out), {_pct(r_t['15']['share'])} if the review ends 15 minutes after the first alert, {_pct(r_t['60']['share'])} "
      "after 60 minutes - assuming a burst is one attacker who can be identified."
      + (f" {_pct(drop.get('largest_burst_share'))} of the drop between 5 and 15 minutes comes from a single burst." if drop.get("largest_burst_share") else ""))
    w(f"- **Alert queue:** at {cap} reviews per hour the policy chosen on validation is **{names.get(chosen, chosen)}** "
      f"({q['reason']}). On test - replayed straight after validation, so {qt['carried_over_backlog']} validation alerts were still "
      f"waiting when the window opened - it finished {qt['frauds_reviewed_within_30']} fraud reviews within 30 minutes of the alert, "
      f"against {qf['frauds_reviewed_within_30']} for first-come-first-served.")
    if ex:
        w(f"- **Explanations:** every alert is explained against a typical validation transaction (the score at the average "
          f"validation margin, {ex['reference_score']:.2e}, close to the median validation score {_num(ex.get('median_validation_score'), '.2e')}). "
          f"Checked against the model itself: the explained margins match the model's own to {ex['max_margin_error_vs_model']:.1e} and "
          f"give back each alert's stored score to {ex['max_score_error_vs_stored']:.1e}. V1-V28 are anonymised, so an explanation "
          "names components, not business reasons.")
    hc = results["test"]["alert_rate_control"]["High"]
    mc = results["test"]["alert_rate_control"]["Medium"]
    w(f"- **Monitoring:** in {hc['hours_outside']} of {hc['hours_checked']} test hours the High-band alert count left its hourly 99% "
      f"range; over the whole window the High band raised {hc['window']['alerts']} alerts against {hc['window']['expected']:.0f} "
      f"expected ({'outside' if hc['window']['outside'] else 'inside'} its range) and the Medium band {mc['window']['alerts']} against "
      f"{mc['window']['expected']:.0f} ({'outside' if mc['window']['outside'] else 'inside'}). Score drift (PSI) validation → test "
      f"{mon['score']['validation_to_test']:.4f}: {drift_verdict(mon['score'])}.\n")

    w("## 2. Words used\n")
    w("- **Labelled fraud value** - the amounts of transactions labelled fraud in the data (gross: chargebacks and recoveries are "
      "unknown). Never called 'loss avoided' or 'saved'.")
    w("- **Alert / High band** - sent to manual review. **Hold** - stopping the payment before it completes (a different, "
      "real-time action). **Burst** - labelled frauds at most 10 minutes apart, treated as one attack: an assumption, because "
      "the data has no card or customer identifiers.\n")

    w("## 3. Risk threshold configuration\n")
    rows = [["High", f"top {high:g} per 1,000", _num(c["high_cut_off"], ".6f"), f"score ≥ cut-off", "manual review (alert)"],
            ["Medium", f"next {med - high:g} per 1,000", _num(c["medium_cut_off"], ".6f"), "between the two cut-offs", "watch list (an assumed action, see section 5)"],
            ["Low", "the rest", "-", "below the Medium cut-off", "no action"]]
    w(_table(rows, ["Band", "Budget (on validation)", "Score cut-off", "Rule", "Action"]))
    w(f"\nCut-offs are found on validation scores only (no labels): the score that fills each budget. Pre-declared scenario budgets "
      f"(per 1,000): {', '.join(f'{b:g}' for b in c['scenario_budgets'])}. A what-if configuration can be run with "
      "`python -m src.risk_analysis --high 3 --medium 12`; it writes to `reports/custom/` and never changes these results, the "
      "business insights or the database.\n")

    w("## 4. Coverage\n")
    wp, wd, cov = results["whole_file"]["as_published"], results["whole_file"]["deduplicated"], results["coverage"]
    w(f"- Whole file: {wp['rows']:,} transactions, {wp['frauds']} labelled frauds, labelled fraud value {_money(wp['fraud_value'])} "
      f"(as published); without the extra duplicate copies {wd['rows']:,} / {wd['frauds']} / {_money(wd['fraud_value'])}.")
    w(f"- Model scores exist only for validation + test rows: {cov['rows']:,} transactions ({_pct(cov['rows'] / wd['rows'], 1)} of the "
      f"de-duplicated file), {cov['frauds']} frauds ({_pct(cov['frauds'] / wd['frauds'], 1)}), {_money(cov['fraud_value'])} fraud value "
      f"({_pct(cov['fraud_value'] / wd['fraud_value'], 1)}).")
    w(f"- Test rows alone: {cov['test_rows']:,} transactions ({_pct(cov['test_rows'] / wd['rows'], 1)} of the de-duplicated file), "
      f"{cov['test_frauds']} frauds ({_pct(cov['test_frauds'] / wd['frauds'], 1)}), {_money(cov['test_fraud_value'])} fraud value "
      f"({_pct(cov['test_fraud_value'] / wd['fraud_value'], 1)}).")
    w("- Test results below cover only those test rows and are never multiplied up to the whole file.\n")

    w("## 5. Risk bands\n")
    for part, label in (("validation", "Validation (selection set - optimistic)"), ("test", "Test (reported once)")):
        w(f"### {label}\n\n{_coverage_line(results, part)}\n")
        rows = []
        for b in results[part]["bands"]:
            lift = "n/a" if b["lift"] is None else f"{b['lift']:.1f}x ({_num(b['lift_low'], '.1f')}–{_num(b['lift_high'], '.1f')})"
            rows.append([b["band"], f"{b['rows']:,}", f"{b['per_1000']:.1f}" + ("" if b["budget_per_1000"] is None else f" (budget {b['budget_per_1000']:g})"),
                         f"{b['per_hour']:.1f} (peak {b['peak_60_min']}/h, {b['peak_10_min']}/10 min)",
                         f"{b['actual_frauds']} ({b['fraud_bursts']} bursts)", _pct(b["fraud_rate"], 3), lift, b["interval_method"],
                         b["verdict"], _pct(b["share_of_part_frauds"]), _money(b["value_fraud_value"]),
                         f"{_pct(b['value_share'])} (without largest: {_pct(b.get('value_share_without_largest'))})",
                         f"{b['genuine_payments']:,} ({_num(b['genuine_per_hour'], '.1f')}/h)"])
        w(_table(rows, ["Band", "Transactions", "Per 1,000", "Per hour (peaks)", "Labelled frauds", "Fraud rate", "Lift (95%)",
                        "Interval", "Verdict", "Share of this part's frauds", "Labelled fraud value", "Share of this part's fraud value",
                        "Genuine payments"]))
        w("")
    tm, tl = _band(results, "test", "Medium"), _band(results, "test", "Low")
    w(f"A band is called 'elevated' only with at least {c['min_frauds_verdict']} labelled frauds and a lift interval above 1 (the Phase 3 "
      f"rule); with fewer than {c.get('min_bursts_bootstrap', 5)} bursts the interval is an exact Poisson interval on the count. "
      "The **Medium** band is descriptive: "
      f"on test it held {tm['actual_frauds']} labelled frauds against {tm['genuine_payments']:,} genuine payments "
      f"({_num(tm['genuine_per_fraud'], '.0f')} genuine per fraud) - any action on it (e.g. step-up authentication) is an "
      "assumption with that customer cost. The **Low** band is not 'safe': on test it held "
      f"{tl['actual_frauds']} labelled frauds worth {_money(tl['value_fraud_value'])} (largest {_money(tl['value_largest_fraud'])}).\n")
    w("![Where transactions, frauds and fraud value sit by band](figures/06_risk_bands_test.png)\n")

    w("## 6. Exposure and potential loss (labelled values, gross)\n")
    w("Two different actions, reported separately because they protect different money:\n")
    w("- **A. Real-time hold** (upper bound): the alerted payment itself is stopped - and every alerted genuine payment is held too.")
    w("- **B. Manual review after the payment** (what an alert queue does): the alerted payment has already gone through; the review "
      "can only stop LATER attempts of the same burst, and only if the bank can tell they come from the same attacker (the data "
      "has no card ids, so this is an assumption). Shown as the labelled value arriving after a review that ends 0, 5, 15, 30 or 60 "
      "minutes after the burst's first alerted fraud.\n")
    step_rule = c.get("step_min_extra_frauds", SMALL_STEP_FRAUDS)
    for part, label in (("test", "Test (reported once - not used to choose a budget)"), ("validation", "Validation (selection set)")):
        w(f"### {label}\n\n{_coverage_line(results, part)}\n")
        rows, prev = [], None
        for s in results[part]["scenarios"]:
            r = s["review_after_latency"]
            step = ("-" if prev is None else f"{s['frauds_alerted'] - prev:+d} frauds"
                    + (" (not distinguishable)" if s["frauds_alerted"] - prev <= step_rule else ""))
            prev = s["frauds_alerted"]
            rows.append([f"{s['budget_per_1000']:g}", step, f"{s['alerts']:,} ({s['alerts_per_1000']:.1f}/1,000)", s["frauds_alerted"],
                         f"{_pct(s['hold']['share'])} (w/o largest {_pct(s['hold'].get('share_without_largest'))}; one burst out "
                         f"{_pct((s['hold']['leave_one_burst_out'] or [None])[0])}–{_pct((s['hold']['leave_one_burst_out'] or [None, None])[-1])})",
                         f"{s['genuine_held']:,} / {_money(s['genuine_held_value'])}",
                         " / ".join(_pct(r[str(L)]["share"]) for L in c["latencies_min"]),
                         f"{_pct(r['0'].get('share_without_largest'))}; one burst out {_pct((r['0'].get('leave_one_burst_out') or [None])[0])}–"
                         f"{_pct((r['0'].get('leave_one_burst_out') or [None, None])[-1])}",
                         f"{r['0'].get('alerted_frauds')} / {r['0'].get('not_alerted_frauds')}",
                         f"{s['not_alerted_frauds']} / {_money(s['not_alerted_value'])} (largest {_money(s['largest_not_alerted'])})"])
        w(_table(rows, ["Budget per 1,000", "Step from previous budget", "Alerts", "Frauds alerted", "A. Fraud value alerted (share)",
                        "A. Genuine payments held / value",
                        f"B. Labelled value arriving after a review ending {'/'.join(str(L) for L in c['latencies_min'])} min",
                        "B at 0 min: without largest fraud; one burst out", "B at 0 min: later attempts alerted / not alerted",
                        "Not alerted: frauds / value"]))
        w("")
    bt = sc_t["burst_timing"]
    w(f"On test at {high:g} per 1,000, {bt['bursts_alerted']} of {bt['bursts']} fraud bursts got an alert; the median time from a "
      f"burst's first fraud to its first alert was {_num(bt['median_minutes_to_first_alert'], '.1f')} minutes (worst "
      f"{_num(bt['worst_minutes_to_first_alert'], '.1f')}). A step marked 'not distinguishable' adds {step_rule} or fewer "
      "frauds to the previous budget - too few to tell the two budgets apart. One transaction or one burst can move a value share a "
      "lot, so shares are shown without the largest fraud and with the range from leaving one burst out.")
    if sc_t.get("drop_5_to_15_minutes", {}).get("largest_burst_share") is not None:
        w(f"The fall in B between a 5- and a 15-minute review comes {_pct(sc_t['drop_5_to_15_minutes']['largest_burst_share'])} from a "
          "single burst, so it describes one attack's timing more than a general rule.")
    w(f"B cannot reach beyond the end of an attack: bursts end at the first gap over 10 minutes, and the longest test burst lasted "
      f"{_num(sc_t.get('longest_burst_minutes'), '.0f')} minutes, so a slower review catches nothing by construction. 'Not alerted' "
      "later attempts count only if the bank links them to the alerted one.\n")
    w("![Fraud value reachable by holding versus reviewing](figures/06_exposure_actions_test.png)\n")

    w("## 7. Suspicious transactions: the alert queue\n")
    w(f"Alerts arrive at their own time; a team reviews a fixed number per hour (assumed {', '.join(str(x) for x in c['capacities_per_hour'])}); "
      "the next alert is picked among those already waiting by one of three policies: first come first served (FIFO), highest risk "
      "score first, or largest amount first (ties: arrival time, then transaction id). A review counts when it is finished. "
      f"The choice is made on validation at {cap} reviews per hour: another policy replaces FIFO only if it finishes at least "
      f"{c['policy_min_extra_frauds']} more fraud reviews within 30 minutes and reaches no fewer bursts.\n")
    for part in ("validation", "test"):
        rows = [[r["capacity_per_hour"], names.get(r["policy"], r["policy"]), r["frauds_reviewed_within_30"], r["frauds_reviewed_within_60"],
                 r["bursts_reviewed_within_30"], _money(r["fraud_value_reviewed_within_30"]), _num(r["median_wait_minutes"], ".0f"),
                 _num(r["p95_wait_minutes"], ".0f"), _num(r.get("max_wait_minutes"), ".0f"), r["max_backlog"],
                 r.get("carried_over_backlog", 0), r.get("not_reviewed_by_end_of_data", 0), _money(r["fraud_value_after_first_review"])]
                for r in results["queue"]["table"][part]]
        how = ("selection set, replayed on its own" if part == "validation" else
               "reported once, replayed straight after validation so waiting validation alerts carry over")
        w(f"**{part.capitalize()}** ({how}):\n")
        w(_table(rows, ["Reviews per hour", "Policy", "Frauds reviewed ≤30 min", "≤60 min", "Bursts reached ≤30 min",
                        "Fraud value reviewed ≤30 min", "Median minutes to review end", "95th percentile", "Longest wait",
                        "Largest backlog", "Carried over at window start", "Not started by the window's last transaction",
                        "Labelled value after first review (B)"]))
        w("")
    need = q.get("capacity_needed_validation")
    w(f"Chosen: **{names.get(chosen, chosen)}** - {q['reason']}. When the team can review more alerts per hour than arrive, the "
      "policies converge. "
      + (f"To keep 95% of alerts reviewed within {c.get('target_p95_minutes', 30)} minutes of arriving on validation, the team "
         f"needs about {need:g} reviews per hour with this policy (smallest replayed capacity that achieves it"
         + (("; " + ", ".join(f"{names.get(p, p)}: {'none of the replayed capacities' if v is None else f'{v:g}'}"
                              for p, v in q["capacity_needed_validation_by_policy"].items() if p != chosen))
            if q.get("capacity_needed_validation_by_policy") else "") + "). " if need else
         f"No replayed capacity kept 95% of validation alerts within {c.get('target_p95_minutes', 30)} minutes. ")
      + "Highest-score-first can leave low-score alerts waiting for a long time (see 'Longest wait'). The test-window queue with "
      "explanations is in `reports/risk_alert_queue_test.csv`; its historical label sits in a separate column and was used for "
      "nothing above.\n")
    w("![Frauds reviewed within 30 minutes by policy and capacity](figures/06_queue_replay.png)\n")

    if ex:
        w("## 8. Why was a transaction alerted? (explanations)\n")
        w(f"Contributions come from the model's built-in exact attribution (TreeSHAP for XGBoost) and are measured against a "
          f"**typical validation transaction**: the score at the average validation margin, {ex['reference_score']:.2e} (close to the "
          f"median validation score {_num(ex.get('median_validation_score'), '.2e')}; the mean score, {_num(ex.get('mean_validation_score'), '.4f')}, "
          "is pulled up by a few high scores). For each alert they add up to how far its MARGIN sits above that typical one. Checked "
          f"against the model itself: the contributions' margins match the model's own margins to {ex['max_margin_error_vs_model']:.1e}, "
          f"and rebuild each alert's stored risk score to {ex['max_score_error_vs_stored']:.1e}. Units: {ex['units']}. The {len(ex['block'])} "
          "strongest Phase 3 components move together, so they are shown as one group; Amount is shown on its own because it is "
          "the only input a person can read; the rest is 'other components'. Raw values are shown, never the scaled ones.\n")
        per = (artifacts or {}).get("explanation", {}).get("per_row") if artifacts else None
        if per:
            block = np.array([p["block"] for p in per])
            amount = np.array([p["amount"] for p in per])
            other = np.array([p["other"] for p in per])
            net = np.array([p["net"] for p in per])
            w(f"Across the {len(per)} test alerts: median net push above typical {np.median(net):.1f}; the component group "
              f"contributed a median {np.median(block):.1f}, Amount {np.median(amount):+.2f}, other components {np.median(other):+.1f}. "
              f"The top 3 single features carry a median {_pct(np.median([p['top3_share_of_total'] for p in per]))} of the total "
              "contribution, so a top-3 list is never the whole story.\n")
        rows = [[g["feature"], _num(g["mean_abs_contribution"], ".2f")] for g in ex["global_validation_alerts"][:8]]
        rows_all = [[g["feature"], _num(g["mean_abs_contribution"], ".2f")] for g in ex["global_all_validation"][:8]]
        w("Average size of each contribution: on validation **alerts** (what drives alerts) and on **all** validation rows (mostly "
          "what keeps ordinary transactions low) - two different questions:\n")
        w(_table([a + b for a, b in zip(rows, rows_all)], ["Feature (alerts)", "Mean |contribution|", "Feature (all rows)", "Mean |contribution|"]))
        w("\nThese components are anonymised: an explanation says which components lifted the score, not a business reason.\n")
        w("![Which inputs lift alerts above a typical transaction](figures/06_explanations.png)\n")

    w("## 9. Monitoring\n")
    w("- **Main check, no labels needed:** alerts against what the budget predicts, with 99% Poisson ranges - per hour and over the "
      "whole window (a sustained shift can hide inside wide hourly ranges).")
    rows = []
    for band in ("High", "Medium"):
        ctl = results["test"]["alert_rate_control"][band]
        rows.append([band, f"{ctl['hours_outside']} of {ctl['hours_checked']}", f"{ctl['hours_below_expected']} of {ctl['hours_checked']}",
                     f"{ctl['window']['alerts']:,} vs {ctl['window']['expected']:.0f} (range {ctl['window']['low']}–{ctl['window']['high']})",
                     "outside" if ctl["window"]["outside"] else "inside"])
    w("\n" + _table(rows, ["Band (test)", "Hours outside their range", "Hours below expected", "Whole window: alerts vs expected", "Whole window"]))
    s = mon["score"]
    w(f"\n- **Score drift (PSI), bins frozen on validation:** validation → test {s['validation_to_test']:.4f} - {drift_verdict(s)}. "
      f"{s['convention']}.")
    rows = [[f, _num(v["day1_same_clock_vs_validation"], ".3f"), _num(v["day1_same_clock_vs_test"], ".3f"), _num(v["validation_vs_test"], ".3f")]
            for f, v in mon["features"].items()]
    w("- **Input drift (PSI)** next to the same clock hours of day 1 (a reference that removes time of day):\n")
    w(_table(rows, ["Input", "Day 1 vs validation (same clock)", "Day 1 vs test (same clock)", "Validation vs test"]))
    day_effect = [f for f, v in mon["features"].items()
                  if v["validation_vs_test"] is not None and v["day1_same_clock_vs_test"] is not None
                  and v["validation_vs_test"] > 2 * max(v["day1_same_clock_vs_test"], 1e-9)]
    day_shift = [f for f, v in mon["features"].items()
                 if v["day1_same_clock_vs_test"] is not None and v["day1_same_clock_vs_validation"] is not None
                 and min(v["day1_same_clock_vs_test"], v["day1_same_clock_vs_validation"]) > max(0.1, v["validation_vs_test"] or 0)]
    if day_effect:
        w(f"\nFor {', '.join(day_effect)} the change from validation to test is much larger than between the same clock hours of two "
          "days - a time-of-day pattern, not drift.")
    if day_shift:
        w(f"For {', '.join(day_shift)} the same clock hours differ between day 1 and day 2 by more than the 0.1 rule of thumb - the "
          "two days themselves differ, which a bank would investigate.")
    w("\nTwo days of data cannot calibrate a drift alarm; these numbers show the method. Once labels arrive (weeks later in a "
      "bank), track: recall by count and by value, false alarms per alerted fraud, and minutes from a burst's first fraud to its "
      "first alert.\n")
    w("![Alerts per hour against the budget's control range](figures/06_alert_rate_control_test.png)\n")

    fp = results["false_positives_validation"]
    w("## 10. Reducing false positives\n")
    w(false_positive_text(fp) + "\n")

    w("## 11. Limitations of risk scoring here\n")
    st = results["scope"]["test"]
    w(f"- Two days of data; the test window is {_window(st)}, with {_n(st['bursts'], 'fraud burst')} - results may not hold at "
      "night, on other days, or after fraudsters adapt.")
    w(f"- Model scores cover {_pct(cov['rows'] / wd['rows'], 1)} of transactions; nothing here is extrapolated to the whole file.")
    w("- The risk score is a ranking, not a calibrated probability, so it is never turned into money.")
    w("- Labels may miss undetected fraud; recoveries, chargebacks and who bears a loss are unknown; the currency is not stated.")
    w("- No card or customer identifiers: no per-customer exposure, no card-level blocking logic; bursts stand in for attacks.")
    w("- V1-V28 are anonymised PCA components, so explanations cannot give business reasons; fairness across customer groups "
      "cannot be assessed (no customer attributes).")
    w("- Feedback loops: in real use, alerts change which frauds get confirmed, so future labels are not independent of the model.")
    w("- Analyst capacity, latency and the actions are assumptions; the replay shows their effect, it does not measure a real team.")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# reports/business_insights.md
# ---------------------------------------------------------------------------
def build_insights(results: dict, eda: dict | None) -> str:
    c = results["config"]
    high = c["high_per_1000"]
    q = results["queue"]
    cap, chosen = q["primary_capacity"], q["chosen_policy"]
    th_t = _band(results, "test", "High")
    sc_t = _scenario(results, "test", float(high))
    be = results["model_results_refs"]["break_even_validation"]
    fp = results["false_positives_validation"]
    out: list[str] = []
    w = out.append
    w("# Business insights\n")
    w(f"Generated on {date.today().isoformat()} from `reports/eda_summary.json` (Phase 3), `reports/model_results.json` (Phase 5) "
      "and `reports/risk_results.json` (Phase 6). Each answer gives its evidence, where the number comes from, and what it cannot "
      "show. Validation numbers were used to CHOOSE; test numbers only report what happened afterwards.\n")

    w("## 1. Which transaction patterns need extra monitoring?\n")
    segs = [s for s in (eda or {}).get("segments_training_rows", [])
            if s.get("kind") == "monitoring" and s.get("significantly_higher")]
    if segs:
        w("Segments that were riskier than average on **training rows** (Phase 3, robust intervals):\n")
        for s in segs:
            w(f"- {s['segment']}: lift {_num(s.get('lift'), '.1f')}x (robust 95% {_num(s.get('lift_robust_low'), '.1f')}–"
              f"{_num(s.get('lift_robust_high'), '.1f')}x), {s.get('frauds')} frauds in {s.get('transactions', 0):,} transactions, "
              f"{_num(s.get('share_of_fraud_value_pct'), '.1f')}% of training fraud value.")
    th_v = _band(results, "validation", "High")
    w(f"\nThe model's High band concentrates far more. On validation (where the bands were set) it held {th_v['rows']:,} transactions "
      f"with {th_v['actual_frauds']} of {results['scope']['validation']['frauds']} labelled frauds (lift {_num(th_v['lift'], '.0f')}x); "
      f"on test afterwards {th_t['rows']:,} transactions with {th_t['actual_frauds']} of {results['scope']['test']['frauds']} "
      f"(lift {_num(th_t['lift'], '.0f')}x). So the model's alerts, not the amount segments alone, are the monitoring list; the "
      "segments explain WHERE fraud clusters.\n")
    tl, vl = _band(results, "test", "Low"), _band(results, "validation", "Low")
    w(f"**Watch-out:** the Low band (not alerted) is not safe - it held {vl['actual_frauds']} labelled frauds on validation (largest "
      f"{_money(vl['value_largest_fraud'])}) and {tl['actual_frauds']} on test (largest {_money(tl['value_largest_fraud'])}). Large "
      "payments with low scores exist; a separate high-amount review rule would have to be evaluated on validation before use.\n")
    w("*Cannot show:* customer- or merchant-level patterns (no identifiers); night-time behaviour on the chronological test (no night rows).\n")

    w("## 2. How can false positives be reduced?\n")
    w("- " + false_positive_text(fp).replace(" Levers that usually", "\n- Levers that usually"))
    tm, vm = _band(results, "test", "Medium"), _band(results, "validation", "Medium")
    w(f"- Do not act on the Medium band without measuring the cost: it held {vm['genuine_payments']:,} genuine payments for "
      f"{vm['actual_frauds']} labelled frauds on validation, and {tm['genuine_payments']:,} for {tm['actual_frauds']} on test afterwards.\n")

    w("## 3. What threshold is appropriate?\n")
    origin = "Phase 5, decided before any result" if c["is_default"] else "a what-if configuration, NOT the pre-registered one"
    step_rule = c.get("step_min_extra_frauds", SMALL_STEP_FRAUDS)
    need = q.get("capacity_needed_validation")
    fifo_need = (q.get("capacity_needed_validation_by_policy") or {}).get(c["default_policy"])
    capacity_text = ""
    if need:
        capacity_text = (f"On validation, reviewing 95% of these alerts within {c.get('target_p95_minutes', 30)} minutes needs "
                         f"about {need:g} reviews per hour with the chosen order (queue replay)")
        if chosen != c["default_policy"] and fifo_need is not None and fifo_need != need:
            at_cap = {p: _queue(results, "validation", cap, p)["frauds_reviewed_within_30"] for p in (chosen, c["default_policy"])}
            capacity_text += (f"; with first come, first served {fifo_need:g} would do, because no alert is pushed back - but at "
                              f"{cap} per hour it finished {at_cap[c['default_policy']]} fraud reviews within 30 minutes against "
                              f"{at_cap[chosen]} (section 4)")
        capacity_text += ". "
    w(f"The operating point is set by **review capacity**: {high:g} alerts per 1,000 transactions ({origin}). "
      + capacity_text
      + "On validation, raising the budget adds few frauds per step:\n")
    rows = [[b["alerts_per_1000_budget"], b["frauds_caught"], "-" if b.get("extra_frauds") is None else b["extra_frauds"],
             _money(b.get("extra_value_per_extra_alert"))] for b in be]
    w(_table(rows, ["Budget per 1,000 (validation)", "Frauds alerted", "Extra frauds vs previous",
                    "Extra labelled fraud value per extra alert IF HELD (upper bound)"]))
    solid = [b for b in be if (b.get("extra_frauds") or 0) > step_rule]
    edge = [b for b in be if (b.get("extra_frauds") or 0) == step_rule]
    w("\nThe value column assumes an alerted payment can be HELD; with a review after the payment (section 6 of the risk report) "
      "the extra alerts reach far less. Raise the budget only if one review costs less than that value, and only for steps resting "
      f"on more than {step_rule} extra frauds. "
      + (f"No validation step does ({max((b.get('extra_frauds') or 0) for b in be)} extra frauds at most), so the data gives no "
         "reason to move away from the capacity-based budget. " if not solid else
         f"{len(solid)} step(s) do: {', '.join(str(b['alerts_per_1000_budget']) for b in solid)} per 1,000. ")
      + (f"Note: this rule was fixed after Phase 5's validation table was visible, and the {', '.join(str(b['alerts_per_1000_budget']) for b in edge)} "
         "per 1,000 step sits exactly on it. " if edge else "")
      + f"What happened on test after the choice: at {high:g} per 1,000, "
      f"{sc_t['frauds_alerted']} of {results['scope']['test']['frauds']} labelled frauds were alerted with "
      f"{sc_t['genuine_held']} genuine payments alerted.\n")

    w("## 4. How should suspicious transactions be prioritised?\n")
    vb, vf = _queue(results, "validation", cap, chosen), _queue(results, "validation", cap, c["default_policy"])
    tb, tf = _queue(results, "test", cap, chosen), _queue(results, "test", cap, c["default_policy"])
    names = q.get("policy_names", {})
    if chosen != c["default_policy"]:
        w(f"- When alerts arrive faster than the team can review them, use **{names.get(chosen, chosen)}**. Chosen on validation "
          f"({cap} reviews per hour): {vb['frauds_reviewed_within_30']} fraud reviews finished within 30 minutes vs "
          f"{vf['frauds_reviewed_within_30']} for first-come-first-served; on test afterwards (with the validation backlog carried "
          f"over): {tb['frauds_reviewed_within_30']} vs {tf['frauds_reviewed_within_30']}. The cost: the longest wait on test was "
          f"{_num(tb.get('max_wait_minutes'), '.0f')} minutes, against {_num(tf.get('max_wait_minutes'), '.0f')} for first-come-first-served.")
    else:
        w(f"- Keep **{names.get(chosen, chosen)}**: on validation ({cap} reviews per hour) no other order finished at least "
          f"{c['policy_min_extra_frauds']} more fraud reviews within 30 minutes without reaching fewer bursts ({q['reason']}). "
          f"On test afterwards it finished {tf['frauds_reviewed_within_30']} fraud reviews within 30 minutes.")
    r = sc_t["review_after_latency"]
    drop = sc_t.get("drop_5_to_15_minutes") or {}
    w(f"- Speed matters as well as order: on test, if a review ends right after the first alert of an attack, "
      f"{_pct(r['0']['share'])} of the labelled fraud value arrives later and could be stopped - if the bank can link those attempts "
      f"to the same attacker; at 15 minutes {_pct(r['15']['share'])}, at 60 minutes {_pct(r['60']['share'])}."
      + (f" {_pct(drop.get('largest_burst_share'))} of the fall between 5 and 15 minutes is one burst, so the exact numbers describe "
         "one attack's timing." if drop.get("largest_burst_share") is not None else ""))
    w(f"- Real-time holds reach more ({_pct(sc_t['hold']['share'])} of test fraud value was in alerted payments) but hold "
      f"{sc_t['genuine_held']} genuine payments too.\n")

    w("## 5. How should monitoring performance be measured?\n")
    w("- **Daily, no labels needed:** alerts against the budget, per hour AND over the whole day (a sustained shift can hide inside "
      "wide hourly limits), the backlog and time to review, and score/input drift against a same-clock reference.")
    hc = results["test"]["alert_rate_control"]["High"]
    w(f"  On the test window the High band raised {hc['window']['alerts']} alerts against {hc['window']['expected']:.0f} expected "
      f"({'outside' if hc['window']['outside'] else 'inside'} the 99% range {hc['window']['low']}–{hc['window']['high']}); "
      f"{hc['hours_outside']} of {hc['hours_checked']} single hours left their own range.")
    w("- **Once labels arrive:** recall by count AND by value (they differ: a few large frauds carry most value), false alarms per "
      "alerted fraud, minutes from an attack's first fraud to its first alert, and attempts before the first alert.")
    acc = results["model_results_refs"].get("always_legitimate_accuracy_test")
    w(f"- **Never** accuracy alone: on the test window a system that never alerts is {_pct(acc, 2)} accurate and catches no fraud.\n")
    w("## What these insights cannot claim\n")
    w("- No money 'saved': values are labelled, gross and in an unstated currency; recoveries are unknown.")
    w(f"- No result for nights, other days or the whole file: the model-based test covers only {_window(results['scope']['test'])}.")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
def _title(fig, ax, text, subtitle):
    h = fig.get_figheight()
    top = ax.get_position().y1
    fig.canvas.draw()
    left = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x0
    fig.text(left, top + 0.62 / h, text, fontsize=13, fontweight="semibold", color=INK, ha="left", va="bottom")
    fig.text(left, top + 0.34 / h, subtitle, fontsize=9.5, color=INK_SECONDARY, ha="left", va="bottom")


def plot_bands(results):
    bands = results["test"]["bands"]
    measures = [("Transactions", [b["share_of_rows"] for b in bands]),
                ("Labelled frauds", [b["share_of_part_frauds"] or 0 for b in bands]),
                ("Labelled fraud value", [b["value_share"] or 0 for b in bands])]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    for i, (label, shares) in enumerate(measures):
        left = 0.0
        for b, share in zip(bands, shares):
            ax.barh(i, share, left=left, color=BAND_SHADES[b["band"]], height=0.55, edgecolor="white", linewidth=2)
            if share >= 0.12:                       # only label segments wide enough to hold their text
                ax.text(left + share / 2, i, f"{b['band']} {100 * share:.1f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if b["band"] != "Low" else INK)
            left += share
    ax.set_yticks(range(3), [m[0] for m in measures])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    small = "; ".join(f"{label}: {', '.join(f'{b['band']} {100 * s:.1f}%' for b, s in zip(bands, shares) if s < 0.12)}"
                      for label, shares in measures if any(s < 0.12 for s in shares))
    high = next(b for b in bands if b["band"] == "High")
    fraud_share = high["share_of_part_frauds"] or 0
    _title(fig, ax, f"{100 * high['share_of_rows']:.1f}% of transactions (High band) hold {100 * fraud_share:.0f}% of labelled frauds",
           f"Test window (reported once); dark = High, grey = Medium, light = Low."
           + (f" Too narrow to label - {small}" if small else ""))
    return fig


def plot_exposure(results):
    c = results["config"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for budget, style in ((c["high_per_1000"], "-"), (c["medium_per_1000"], "--")):
        s = _scenario(results, "test", float(budget))
        lat = c["latencies_min"]
        ax.plot(lat, [s["review_after_latency"][str(L)]["share"] for L in lat], color=INK, ls=style, marker="o", ms=5,
                label=f"B. review, {budget:g} per 1,000")
        ax.axhline(s["hold"]["share"], color=GREY, ls=style, lw=1.2)
        ax.text(lat[-1], s["hold"]["share"] + 0.015, f"A. real-time hold, {budget:g} per 1,000", ha="right", fontsize=8, color=INK_SECONDARY)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Minutes from an attack's first alerted fraud to the end of its review")
    ax.set_ylabel("Share of labelled fraud value")
    ax.legend(loc="center right", fontsize=8.5)
    s = _scenario(results, "test", float(c["high_per_1000"]))
    hold, review0 = s["hold"]["share"] or 0, s["review_after_latency"]["0"]["share"] or 0
    _title(fig, ax, f"At {c['high_per_1000']:g} per 1,000: holding reaches {100 * hold:.0f}% of labelled fraud value, "
                    f"an instant review after payment {100 * review0:.0f}%",
           "Test window; B assumes a burst is one attacker whose later attempts stop once reviewed")
    return fig


def plot_queue(results):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    styles = {"fifo": (GREY, ":"), "score_first": (INK, "-"), "amount_first": (INK_SECONDARY, "--")}
    for ax, part in zip(axes, ("validation", "test")):
        for policy, (color, ls) in styles.items():
            rows = [r for r in results["queue"]["table"][part] if r["policy"] == policy]
            ax.plot([r["capacity_per_hour"] for r in rows], [r["frauds_reviewed_within_30"] for r in rows], color=color, ls=ls,
                    marker="o", ms=5, label=results["queue"].get("policy_names", {}).get(policy, policy))
        ax.set_title(f"{part.capitalize()} ({results['scope'][part]['frauds']} labelled frauds)", fontsize=10, loc="left")
        ax.set_xlabel("Reviews per hour (assumed capacity)")
    axes[0].set_ylabel("Fraud reviews finished within 30 minutes")
    axes[0].legend(fontsize=8.5)
    q = results["queue"]
    chosen = q.get("policy_names", {}).get(q["chosen_policy"], q["chosen_policy"])
    _title(fig, axes[0], f"Policy chosen on validation at {q['primary_capacity']} reviews per hour: {chosen}",
           "Time-ordered replay of the High-band queue; validation chose the policy, test only reports")
    return fig


def plot_explanations(results):
    ex = results["explanations"]
    rows = ex["global_validation_alerts"][:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        ax.barh(i, r["mean_abs_contribution"], color=INK if r["feature"] in ex["block"] else GREY, height=0.6)
    ax.set_yticks(range(len(rows)), [r["feature"] for r in rows])
    ax.set_xlabel("Mean |contribution| on validation alerts (model's internal scale, not probability)")
    ax.grid(axis="y", visible=False)
    _title(fig, ax, "What lifts alerts above a typical transaction", "Dark = the correlated Phase 3 component group; anonymised components, not business reasons")
    return fig


def plot_control(results):
    rows = results["test"]["alert_rate_control"]["High"]["hours"]
    fig, ax = plt.subplots(figsize=(8, 4))
    h = [r["elapsed_hour"] for r in rows]
    ax.fill_between(h, [r["low"] for r in rows], [r["high"] for r in rows], step="mid", color="#e7e7e7", label="99% control range")
    ax.step(h, [r["expected"] for r in rows], where="mid", color=GREY, lw=1.2, label="expected from the budget")
    ax.plot(h, [r["alerts"] for r in rows], "o-", color=INK, ms=5, label="High-band alerts")
    ax.set_xlabel("Elapsed hour (test window)")
    ax.set_ylabel("Alerts in the hour")
    ax.legend(fontsize=8.5)
    ctl = results["test"]["alert_rate_control"]["High"]
    _title(fig, ax, f"Daily check without labels: {ctl['hours_outside']} of {ctl['hours_checked']} hours outside the budget's range",
           f"Test window; Poisson 99% limits around the {results['config']['high_per_1000']:g}-per-1,000 budget")
    return fig


def write_reports(results: dict, artifacts: dict, out_dir: Path, figures_dir: Path, main_run: bool) -> None:
    apply_style()
    figures = {"06_risk_bands_test": plot_bands(results), "06_exposure_actions_test": plot_exposure(results),
               "06_queue_replay": plot_queue(results), "06_alert_rate_control_test": plot_control(results)}
    if results.get("explanations"):
        figures["06_explanations"] = plot_explanations(results)
    for name, fig in figures.items():
        save_figure(fig, name, Path(figures_dir))
        plt.close(fig)
    Path(out_dir, "risk_analysis.md").write_text(build_risk_report(results, artifacts), encoding="utf-8")
    eda = json.loads(EDA_SUMMARY.read_text(encoding="utf-8")) if EDA_SUMMARY.exists() else None
    name = "business_insights.md" if main_run else "business_insights_custom.md"
    Path(out_dir, name).write_text(build_insights(results, eda), encoding="utf-8")
