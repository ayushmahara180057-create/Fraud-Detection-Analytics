"""
Phase 7: Python MOCK-UPS of the planned Power BI pages (dashboard/mockups/mockup_p*.png).

Why: Power BI Desktop was not available, so these images show the planned layout drawn from the SAME exported tables
and the same measure oracles - a check that every planned visual has the data it needs. They are not Power BI
screenshots and say so twice inside the image (banner and footer) and in the PNG metadata, so a crop cannot remove
the notice.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from src import config
from src import dashboard_docs as dd
from src import dashboard_spec as ds

MOCKUP_DIR = config.PROJECT_ROOT / "dashboard" / "mockups"
NOTICE = "PYTHON MOCK-UP of the planned Power BI page, drawn from dashboard/exports - NOT a Power BI screenshot"
W, H = 16, 9          # inches at 100 dpi -> 1600 x 900 px (16:9 like the Power BI canvas)


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------
def _page(title: str, scope: str):
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]      # Power BI's default font where available
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=dd.PAGE)
    fig.text(0.5, 0.985, NOTICE, ha="center", va="top", fontsize=10, color=dd.PAGE, fontweight="bold",
             bbox={"boxstyle": "square,pad=0.35", "facecolor": dd.SERIES[2], "edgecolor": "none"})
    fig.text(0.5, 0.012, NOTICE, ha="center", va="bottom", fontsize=9, color=dd.INK_2)
    fig.text(0.02, 0.925, title, ha="left", va="center", fontsize=18, color=dd.INK, fontweight="semibold")
    fig.text(0.02, 0.892, scope, ha="left", va="center", fontsize=10.5, color=dd.INK_2)
    return fig


def _panel(fig, rect, title: str = "", subtitle: str = "", border: str | None = None):
    """A card surface with a title; returns the inner rect for content."""
    x, y, w, h = rect
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                      facecolor=dd.CARD, edgecolor=border or dd.GRID, linewidth=1.2 if border else 0.8,
                                      zorder=-2))                       # below the chart axes (zorder 0)
    top = y + h
    if title:
        fig.text(x + 0.008, top - 0.022, title, fontsize=10.5, color=dd.INK, fontweight="semibold", va="center")
    if subtitle:
        fig.text(x + 0.008, top - 0.045, subtitle, fontsize=8.5, color=dd.INK_2, va="center")
    inner_top = top - (0.065 if subtitle else (0.045 if title else 0.01))
    return (x + 0.012, y + 0.02, w - 0.024, inner_top - y - 0.025)


def _card(fig, rect, label: str, value: str, note: str = "", border: str | None = None):
    x, y, w, h = rect
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                      facecolor=dd.CARD, edgecolor=border or dd.GRID, linewidth=0.8, zorder=-1))
    fig.text(x + 0.01, y + h - 0.022, label, fontsize=9, color=dd.INK_2, va="center")
    fig.text(x + 0.01, y + h * 0.42, value, fontsize=21, color=dd.INK, va="center", fontweight="semibold")
    if note:
        fig.text(x + 0.01, y + 0.016, note, fontsize=7.8, color=dd.INK_2, va="center")


def _axes(fig, rect):
    ax = fig.add_axes(rect, facecolor=dd.CARD)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(dd.GRID)
    ax.tick_params(colors=dd.INK_2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=dd.GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(dd.INK_2)
    ax.yaxis.label.set_color(dd.INK_2)
    return ax


def _text_table(fig, rect, header: list[str], rows: list[list[str]], widths: list[float], font: float = 8.5,
                colours: list[str | None] | None = None):
    x, y, w, h = rect
    n = len(rows) + 1
    row_h = min(h / n, 0.032)
    xs = x + np.r_[0, np.cumsum(widths)[:-1]] * w
    top = y + h
    fig.patches.append(Rectangle((x, top - row_h), w, row_h, transform=fig.transFigure, facecolor=dd.CARD_ALT,
                                 edgecolor="none", zorder=1))
    for cx, text in zip(xs, header):
        fig.text(cx + 0.004, top - row_h / 2, text, fontsize=font, color=dd.INK, va="center", fontweight="semibold", zorder=2)
    for i, row in enumerate(rows, start=1):
        cy = top - row_h * (i + 0.5)
        for j, (cx, text) in enumerate(zip(xs, row)):
            colour = (colours[j] if colours and colours[j] else dd.INK) if text else dd.INK
            fig.text(cx + 0.004, cy, text, fontsize=font, color=colour, va="center", zorder=2)
        fig.lines.append(plt.Line2D([x, x + w], [top - row_h * (i + 1)] * 2, transform=fig.transFigure, color=dd.GRID,
                                    linewidth=0.5))


def _save(fig, name: str, title: str) -> Path:
    MOCKUP_DIR.mkdir(parents=True, exist_ok=True)
    path = MOCKUP_DIR / name
    fig.savefig(path, dpi=100, facecolor=dd.PAGE, metadata={"Title": title, "Description": NOTICE, "Software": "matplotlib"})
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def page1(tables, v: dd.Values, facts: dict) -> Path:
    fig = _page("Executive overview", "Historical labels for the whole file (2 days), and the model's alerts in the test window only")
    _panel(fig, (0.02, 0.62, 0.47, 0.245), "Whole file, 2 days - ACTUAL labels (historical)")
    cards = [("Transactions", v("Transactions")), ("Actual frauds", v("Actual Fraud Transactions")),
             ("Fraud rate", v("Fraud Rate")), ("Labelled fraud value", v("Labelled Fraud Value"))]
    for i, (label, value) in enumerate(cards):
        _card(fig, (0.03 + i * 0.115, 0.675, 0.108, 0.13), label, value)
    dup = (f"Includes {v('Duplicate Copies')} exact duplicate copies ({v('Actual Fraud Transactions', dup=[1])} labelled frauds); "
           f"without them {v('Actual Fraud Transactions', dup=[0])} labelled frauds")
    fig.text(0.03, 0.645, dup, fontsize=8, color=dd.INK_2)
    _panel(fig, (0.51, 0.62, 0.47, 0.245), "Model - TEST WINDOW ONLY - predictions for review", border=dd.SERIES[0])
    fig.text(0.52, 0.825, f"Elapsed hours {facts['test_start']:.1f}-{facts['test_end']:.1f}, {v('Test Transactions')} transactions, "
                          f"{v('Test Actual Frauds')} labelled frauds", fontsize=8.5, color=dd.INK_2)
    for i, (label, value, note) in enumerate([
            ("Alerts - High band (predicted)", v("Test Alerts"),
             f"{v('Test Alerts Labelled Fraud')} of {v('Test Actual Frauds')} labelled frauds alerted"),
            ("Alerts labelled fraud", v("Test Alerts Labelled Fraud"), "historical label of the alerts"),
            ("Genuine payments alerted", v("Test Genuine Payments Alerted"), "false alarms")]):
        _card(fig, (0.52 + i * 0.153, 0.648, 0.146, 0.16), label, value, note)

    hours = tables["dim_hour"]["elapsed_hour"].to_numpy()
    prepared = v.prepared
    per_hour = prepared["_fact_with_dims"].groupby("elapsed_hour").agg(tx=("transaction_id", "size"), fr=("actual_fraud", "sum"),
                                                                        bursts=("fraud_burst_id", "nunique"))
    inner = _panel(fig, (0.02, 0.05, 0.62, 0.55), "Hourly pattern over the 2 days (not a trend)",
                   "Elapsed hours from the first transaction; dashed lines: validation and test windows start")
    top = _axes(fig, (inner[0] + 0.03, inner[1] + inner[3] * 0.55, inner[2] - 0.035, inner[3] * 0.42))
    top.plot(hours, per_hour.reindex(hours)["tx"], color=dd.CONTEXT, linewidth=2)
    top.set_ylabel("Transactions", fontsize=8.5)
    top.set_xticklabels([])
    bottom = _axes(fig, (inner[0] + 0.03, inner[1] + 0.03, inner[2] - 0.035, inner[3] * 0.45))
    bottom.plot(hours, per_hour.reindex(hours)["fr"], color=dd.FRAUD, linewidth=2)
    bottom.set_ylabel("Labelled frauds", fontsize=8.5)
    bottom.set_xlabel("Elapsed hour", fontsize=8.5)
    for ax in (top, bottom):
        for x0, label in ((facts["val_start"], "validation starts"), (facts["test_start"], "test starts")):
            ax.axvline(x0, color=dd.INK_2, linestyle="--", linewidth=1)
        ax.set_xlim(hours.min(), hours.max())
    peak = per_hour["fr"].idxmax()
    bottom.annotate(f"hour {peak}: {int(per_hour.loc[peak, 'fr'])} frauds in {int(per_hour.loc[peak, 'bursts'])} burst(s)",
                    (peak, per_hour.loc[peak, "fr"]), xytext=(8, -4), textcoords="offset points", fontsize=8, color=dd.INK)
    top.text(facts["val_start"], top.get_ylim()[1] * 0.95, " validation", fontsize=7.5, color=dd.INK_2, va="top")
    top.text(facts["test_start"], top.get_ylim()[1] * 0.95, " test", fontsize=7.5, color=dd.INK_2, va="top")

    inner = _panel(fig, (0.66, 0.05, 0.32, 0.55), "Fraud vs legitimate amounts",
                   "A few large frauds pull the average up; the median is the typical amount")
    rows = [[label, v("Transactions", actual=[k]), v("Median Amount", actual=[k]), v("Average Amount", actual=[k])]
            for label, k in (("Fraud (actual label)", 1), ("Legitimate (actual label)", 0))]
    _text_table(fig, (inner[0], inner[1] + inner[3] - 0.12, inner[2], 0.1), ["Actual label", "Transactions", "Median", "Average"],
                rows, [0.4, 0.22, 0.18, 0.2], font=9)
    fig.text(inner[0], inner[1] + 0.12, "Amounts are labelled values (gross);\nthe data does not state the currency.",
             fontsize=8.5, color=dd.INK_2, va="top")
    return _save(fig, "mockup_p1_executive.png", "Executive overview (mock-up)")


def page2(tables, v: dd.Values, facts: dict) -> Path:
    fig = _page("Transaction analysis", "All rows, historical labels; amount bands have unequal widths; hours use an assumed clock")
    bands = tables["dim_amount_band"]
    labels = bands["amount_band"].tolist()
    ids = bands["amount_band_id"].tolist()
    share_f = [v.raw("Share of Labelled Frauds", amount_band=[i]) or 0 for i in ids]
    share_v = [v.raw("Share of Labelled Fraud Value", amount_band=[i]) or 0 for i in ids]
    inner = _panel(fig, (0.02, 0.45, 0.47, 0.42), "Where the frauds are vs where the money is",
                   "Share of labelled frauds and of labelled fraud value by amount band")
    ax = _axes(fig, (inner[0] + 0.07, inner[1] + 0.02, inner[2] - 0.08, inner[3] - 0.02))
    y = np.arange(len(labels))
    ax.barh(y - 0.19, share_f, height=0.36, color=dd.SERIES[0], label="Share of labelled frauds")
    ax.barh(y + 0.19, share_v, height=0.36, color=dd.SERIES[1], label="Share of labelled fraud value")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", color=dd.GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, facecolor=dd.CARD, edgecolor=dd.GRID, labelcolor=dd.INK_2, loc="lower right")

    inner = _panel(fig, (0.51, 0.45, 0.47, 0.42), "Fraud rate by amount band",
                   "Tooltips show frauds and bursts behind each bar - few frauds = unstable rate")
    ax = _axes(fig, (inner[0] + 0.04, inner[1] + 0.05, inner[2] - 0.05, inner[3] - 0.06))
    rates = [v.raw("Fraud Rate", amount_band=[i]) or 0 for i in ids]
    ax.bar(np.arange(len(labels)), rates, color=dd.FRAUD, width=0.6)
    for i, (r, k) in enumerate(zip(rates, ids)):
        ax.text(i, r, f"{v('Actual Fraud Transactions', amount_band=[k])} fr.\n{v('Fraud Bursts', amount_band=[k])} bursts",
                ha="center", va="bottom", fontsize=7, color=dd.INK_2)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=20, fontsize=7.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
    ax.set_ylim(0, max(rates) * 1.3)

    inner = _panel(fig, (0.02, 0.05, 0.47, 0.38), "Labelled frauds and fraud bursts by hour of day (assumed clock)",
                   "Many frauds in one hour can be a single attack")
    ax = _axes(fig, (inner[0] + 0.03, inner[1] + 0.03, inner[2] - 0.035, inner[3] - 0.03))
    hours = range(24)
    fr = [v.raw("Actual Fraud Transactions", hour_of_day=[h]) for h in hours]
    bu = [v.raw("Fraud Bursts", hour_of_day=[h]) for h in hours]
    xs = np.arange(24)
    ax.bar(xs - 0.2, fr, width=0.4, color=dd.SERIES[0], label="Labelled frauds")
    ax.bar(xs + 0.2, bu, width=0.4, color=dd.SERIES[1], label="Fraud bursts")
    ax.set_xticks(xs[::2], [f"{h:02d}" for h in xs[::2]])
    ax.legend(fontsize=8, facecolor=dd.CARD, edgecolor=dd.GRID, labelcolor=dd.INK_2)

    inner = _panel(fig, (0.51, 0.05, 0.47, 0.38), "Phase 3 segments - training rows only, not affected by slicers",
                   "Lift with robust 95% interval; verdict needs 5+ frauds and an interval above 1")
    seg = tables["eda_segments_training"]
    def x_(value):
        return "n/a" if value != value else f"{value:.1f}x"          # NaN (a segment with no training rows) -> n/a
    rows = [[r.segment if len(r.segment) <= 42 else r.segment[:41] + "...", f"{int(r.transactions):,}", f"{int(r.frauds)}",
             x_(r.lift), "n/a" if r.lift_robust_low != r.lift_robust_low else f"{r.lift_robust_low:.1f}-{r.lift_robust_high:.1f}x",
             r.verdict] for r in seg.itertuples()]
    _text_table(fig, inner, ["Segment", "Transactions", "Frauds", "Lift", "Robust 95%", "Verdict"], rows,
                [0.40, 0.13, 0.08, 0.08, 0.14, 0.17], font=8)
    return _save(fig, "mockup_p2_transactions.png", "Transaction analysis (mock-up)")


def page3(tables, v: dd.Values, facts: dict) -> Path:
    t = {"part": ["test"]}
    fig = _page("Financial risk analysis - test window", f"Page filter: test window (elapsed hours {facts['test_start']:.1f}-"
                f"{facts['test_end']:.1f}). Bands are PREDICTIONS set on validation; amounts are labelled values, gross")
    band_hex = dict(zip(tables["dim_risk_band"]["risk_band"], tables["dim_risk_band"]["colour_hex"]))
    inner = _panel(fig, (0.02, 0.5, 0.47, 0.37), "Risk bands (test window)", "Medium is a descriptive watch list - no verdict")
    rows = []
    for b in ds.SCORED_BANDS:
        f = {**t, "band": [b]}
        rows.append([b, v("Transactions", **f), v("Band per 1000 Scored", **f), v("Actual Fraud Transactions", **f),
                     v("Fraud Bursts", **f), v("Labelled Fraud Value", **f), v("Legitimate Transactions", **f)])
    _text_table(fig, inner, ["Band", "Transactions", "Per 1,000", "Frauds (label)", "Bursts", "Fraud value (label)", "Genuine"],
                rows, [0.1, 0.15, 0.12, 0.16, 0.1, 0.22, 0.13], font=9, colours=[None] * 7)
    for i, b in enumerate(ds.SCORED_BANDS):
        fig.patches.append(Rectangle((inner[0] - 0.008, inner[1] + inner[3] - min(inner[3] / 4, 0.032) * (i + 1.85)), 0.005,
                                     0.018, transform=fig.transFigure, facecolor=band_hex[b], edgecolor="none"))

    inner = _panel(fig, (0.51, 0.5, 0.47, 0.37), "What each band holds", v("High Band Takeaway", **t))
    ax = _axes(fig, (inner[0] + 0.09, inner[1] + 0.07, inner[2] - 0.1, inner[3] - 0.08))
    metrics = [("Transactions", "Transactions"), ("Labelled frauds", "Actual Fraud Transactions"),
               ("Labelled fraud value", "Labelled Fraud Value")]
    for j, (label, measure) in enumerate(metrics):
        vals = [v.raw(measure, **t, band=[b]) for b in ds.SCORED_BANDS]
        total = sum(vals)
        left = 0.0
        for b, val in zip(ds.SCORED_BANDS, vals):
            share = val / total
            ax.barh(j, share, left=left, color=band_hex[b], edgecolor=dd.CARD, linewidth=2, height=0.55,
                    label=b if j == 0 else None)
            if share > 0.1:
                ax.text(left + share / 2, j, f"{b} {100 * share:.1f}%", ha="center", va="center", fontsize=8,
                        color=dd.PAGE if b != "Low" else dd.INK)
            left += share
    ax.set_yticks(range(3), [m[0] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(visible=False)
    ax.legend(fontsize=8, facecolor=dd.CARD, edgecolor=dd.GRID, labelcolor=dd.INK_2, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.12))

    for i, (label, measure, note) in enumerate([
            ("Labelled fraud value in alerts", "Share of Labelled Fraud Value Alerted", "reachable only if held"),
            ("Genuine payments per alerted fraud", "Genuine Payments per Alerted Fraud", "false alarms per fraud found"),
            ("Alerts per 1,000 scored", "Alerts per 1000 Scored", "budget set on validation")]):
        _card(fig, (0.02 + i * 0.158, 0.27, 0.15, 0.2), label, v(measure, **t), note)

    ex = tables["risk_exposure"]
    b_rows = ex[(ex["part"] == "test") & (ex["action_code"] == "B") & (ex["is_high_band_budget"] == 1)].sort_values("review_minutes")
    line_cols = {("risk_exposure", "action"): [b_rows["action"].iloc[0]],
                 ("risk_exposure", "budget_per_1000"): [b_rows["budget_per_1000"].iloc[0]]}
    inner = _panel(fig, (0.51, 0.05, 0.47, 0.42), "Labelled fraud value reachable: hold vs review after the payment",
                   v("Exposure Range Text", cols=line_cols, **t))
    a_share = v.raw("Hold Share (A)", {**line_cols, ("risk_exposure", "review_minutes"): [0]}, **t)
    ax = _axes(fig, (inner[0] + 0.04, inner[1] + 0.05, inner[2] - 0.05, inner[3] - 0.06))
    xs = np.arange(len(b_rows))
    ax.plot(xs, b_rows["share"], color=dd.SERIES[0], marker="o", linewidth=2, label="B. Review after the payment")
    ax.axhline(a_share, color=dd.CONTEXT, linestyle="--", linewidth=1.5, label="A. Real-time hold (upper bound)")
    ax.set_xticks(xs, [f"{int(m)} min" for m in b_rows["review_minutes"]])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Review ends this long after the attack's first alert", fontsize=8.5)
    ax.legend(fontsize=8, facecolor=dd.CARD, edgecolor=dd.GRID, labelcolor=dd.INK_2, loc="upper right")
    fig.text(0.02, 0.07, f"Scope: the {v('Test Alerts')} High-band alerts are model PREDICTIONS; the historical label is used "
             "only to evaluate them.", fontsize=8.5, color=dd.INK_2)
    return _save(fig, "mockup_p3_risk.png", "Financial risk analysis (mock-up)")


def page4(tables, v: dd.Values, facts: dict) -> Path:
    fig = _page("Model performance", "Chosen model on the chronological test window (reported once); candidates compared on "
                "validation, where the choice was made")
    _panel(fig, (0.02, 0.66, 0.37, 0.21), "Ranking (all thresholds) - test")
    _card(fig, (0.03, 0.68, 0.115, 0.15), "PR-AUC", v("Test PR-AUC"), f"95%: {v('Test PR-AUC Low')}-{v('Test PR-AUC High')}")
    _card(fig, (0.15, 0.68, 0.115, 0.15), "No-skill PR-AUC", v("Test No-Skill PR-AUC"), "= test fraud rate")
    _card(fig, (0.27, 0.68, 0.11, 0.15), "ROC-AUC", v("Test ROC-AUC"), f"95%: {v('Test ROC-AUC Low')}-{v('Test ROC-AUC High')}")
    _panel(fig, (0.41, 0.66, 0.37, 0.21), "At the High band (2 per 1,000) - test")
    mm = tables["model_metrics"]
    for i, (label, measure, code) in enumerate((("Precision", "Test Precision", "precision"), ("Recall", "Test Recall", "recall"),
                                                ("F1", "Test F1", "f1"))):
        row = mm[(mm["eval_code"] == "test_time") & (mm["op_code"] == "budget_2") & (mm["metric_code"] == code)
                 & (mm["family"] != "Baseline")].iloc[0]
        _card(fig, (0.42 + i * 0.12, 0.68, 0.11, 0.15), label, v(measure), f"95%: {row.ci_low_95:.3f}-{row.ci_high_95:.3f}")
    fig.text(0.80, 0.80, f"Intervals are approximate:\nthe test window holds\n{v('Test Fraud Bursts')} attack bursts.",
             fontsize=9, color=dd.INK_2, va="center")

    inner = _panel(fig, (0.02, 0.05, 0.3, 0.58), "Confusion matrix (test, 2 per 1,000)", "Rows: actual label; columns: model alert")
    cm = tables["confusion_matrix_test"]
    cm = cm[cm["op_code"] == "budget_2"]
    get = dict(zip(cm["cell"], cm["count"]))
    rows = [["Fraud (actual)", f"{get['TP']:,} ({get['TP'] / (get['TP'] + get['FN']):.0%})", f"{get['FN']:,} ({get['FN'] / (get['TP'] + get['FN']):.0%})"],
            ["Legitimate (actual)", f"{get['FP']:,} ({get['FP'] / (get['FP'] + get['TN']):.2%})", f"{get['TN']:,}"]]
    _text_table(fig, (inner[0], inner[1] + inner[3] - 0.12, inner[2], 0.1), ["", "Alert (predicted)", "No alert"], rows,
                [0.4, 0.32, 0.28], font=9.5)
    fig.text(inner[0], inner[1] + inner[3] - 0.17, "No accuracy card: a system that never alerts\n"
             f"is {100 * facts['acc_never']:.2f}% accurate here (model {100 * facts['acc_model']:.2f}%).", fontsize=8.5,
             color=dd.INK_2, va="top")

    inner = _panel(fig, (0.34, 0.05, 0.34, 0.58), "Validation PR-AUC by candidate (chose the model)",
                   "Overlapping intervals - a rule fixed in advance made the choice")
    comp = tables["model_comparison_validation"]
    comp = comp[comp["is_baseline"] == 0].sort_values("rank_sort").head(10)
    ax = _axes(fig, (inner[0] + 0.17, inner[1] + 0.02, inner[2] - 0.18, inner[3] - 0.02))
    y = np.arange(len(comp))
    colours = [dd.SERIES[0] if c else dd.CONTEXT for c in comp["is_chosen"]]
    ax.hlines(y, comp["pr_auc_low"], comp["pr_auc_high"], color=colours, linewidth=1.5)
    ax.scatter(comp["pr_auc"], y, color=colours, s=30, zorder=3)
    ax.set_yticks(y, [label if len(label) <= 36 else label[:35] + "..." for label in comp["model_label"]], fontsize=7.5)
    ax.invert_yaxis()
    ax.grid(axis="x", color=dd.GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)

    inner = _panel(fig, (0.70, 0.05, 0.28, 0.58), "Precision-recall curve", "Interpolated precision; card shows average precision")
    ax = _axes(fig, (inner[0] + 0.035, inner[1] + 0.05, inner[2] - 0.04, inner[3] - 0.06))
    cp = tables["curve_points"]
    for code, colour in (("validation", dd.SERIES[1]), ("test_time", dd.SERIES[0])):
        rows_ = cp[(cp["curve_code"] == "pr") & (cp["eval_code"] == code)].sort_values("x")
        ax.plot(rows_["x"], rows_["y"], color=colour, linewidth=2, label=rows_["evaluation_set"].iloc[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall", fontsize=8.5)
    ax.set_ylabel("Precision", fontsize=8.5)
    ax.legend(fontsize=7.5, facecolor=dd.CARD, edgecolor=dd.GRID, labelcolor=dd.INK_2, loc="lower left")
    return _save(fig, "mockup_p4_model.png", "Model performance (mock-up)")


def page5(tables, v: dd.Values, facts: dict) -> Path:
    fig = _page("Alert operations - test window", "Alerts are predictions; the historical label is shown for evaluation only")
    fact = tables["fact_transactions"].set_index("transaction_id")
    q = tables["alert_queue_test"].join(fact[["amount", "risk_score", "actual_class"]], on="transaction_id")
    q = q.sort_values("risk_score", ascending=False).head(12)
    inner = _panel(fig, (0.02, 0.37, 0.55, 0.5), "Alert list (top 12 of the test-window alerts by risk score)",
                   "Risk score = ranking only, not a probability; reasons are anonymised components")
    rows = [[str(r.arrival_order), str(r.transaction_id), f"{r.amount:,.2f}", f"{r.risk_score:.6f}",
             f"{r.minutes_to_review_end_chosen_policy:.0f}", r.top_reasons.split(";")[0][:30],
             "Fraud" if r.actual_class.startswith("Fraud") else "Legitimate"] for r in q.itertuples()]
    _text_table(fig, inner, ["#", "Transaction", "Amount", "Risk score", "Min to review", "Top reason", "Label (eval. only)"],
                rows, [0.06, 0.13, 0.11, 0.13, 0.12, 0.3, 0.15], font=8)

    rq = tables["risk_queue_replay"]
    rq = rq[rq["part"] == "test"]
    chosen = rq.loc[rq["is_chosen_policy"] == 1, "policy"].iloc[0]
    inner = _panel(fig, (0.02, 0.05, 0.55, 0.3), f"Fraud reviews finished within 30 minutes (chosen on validation: {chosen})",
                   v("Queue Denominator Text", **{"part": ["test"]}))
    ax = _axes(fig, (inner[0] + 0.03, inner[1] + 0.03, inner[2] - 0.035, inner[3] - 0.03))
    for colour, (policy, rows_) in zip(dd.SERIES, rq.sort_values("policy_sort").groupby("policy_sort")):
        rows_ = rows_.sort_values("capacity_per_hour")
        xs = np.arange(len(rows_))
        ax.plot(xs, rows_["frauds_reviewed_within_30_min"], color=colour, marker="o", linewidth=2, label=rows_["policy"].iloc[0])
        ax.set_xticks(xs, [f"{c} per hour" for c in rows_["capacity_per_hour"]])
    ax.legend(fontsize=8, facecolor=dd.CARD, edgecolor=dd.GRID, labelcolor=dd.INK_2, loc="lower right")
    ctl = tables["alert_rate_control"]
    for i, band in enumerate(("High", "Medium")):
        title = ("High band: alerts per hour vs the budget's 99% range" if band == "High" else
                 "Medium band (watch list, not alerts): transactions per hour")
        inner = _panel(fig, (0.59, 0.47 - i * 0.42 + 0.0, 0.39, 0.4), title,
                       "Grey: expected and 99% limits; no labels needed for this check")
        rows_ = ctl[(ctl["part"] == "test") & (ctl["risk_band"] == band)].sort_values("elapsed_hour")
        ax = _axes(fig, (inner[0] + 0.035, inner[1] + 0.04, inner[2] - 0.04, inner[3] - 0.05))
        ax.plot(rows_["elapsed_hour"], rows_["alerts"], color=dd.SERIES[0], marker="o", linewidth=2)
        ax.plot(rows_["elapsed_hour"], rows_["expected_from_budget"], color=dd.CONTEXT, linewidth=1.2)
        ax.plot(rows_["elapsed_hour"], rows_["control_low_99"], color=dd.CONTEXT, linewidth=1, linestyle="--")
        ax.plot(rows_["elapsed_hour"], rows_["control_high_99"], color=dd.CONTEXT, linewidth=1, linestyle="--")
        ax.set_xlabel("Elapsed hour", fontsize=8)
    return _save(fig, "mockup_p5_operations.png", "Alert operations (mock-up)")


def write_previews(tables: dict, src: dict) -> list[Path]:
    measures = ds.build_measures(src["model_results"]["deployed"]["model_name"])
    v = dd.Values(tables, measures)
    facts = dd._facts(tables, src, v)
    return [page(tables, v, facts) for page in (page1, page2, page3, page4, page5)]
