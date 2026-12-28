"""Tests for src/model_evaluation.py: every metric is checked against a hand calculation or scikit-learn."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src import model_evaluation as me


# ---------------------------------------------------------------- decision metrics
def test_threshold_metrics_hand_example():
    y = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    s = [0.9, 0.8, 0.2, 0.85, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    a = [100, 10, 1, 5, 5, 5, 5, 5, 5, 5]
    m = me.threshold_metrics(y, s, 0.5, a)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 6)
    assert m["alerts"] == 3 and m["actual_frauds"] == 3
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["accuracy"] == pytest.approx(0.8)
    assert m["specificity"] == pytest.approx(6 / 7)
    assert m["alerts_per_1000"] == pytest.approx(300)
    assert m["false_alarms_per_caught_fraud"] == pytest.approx(0.5)
    assert m["fraud_value"] == 111 and m["fraud_value_caught"] == 110 and m["fraud_value_missed"] == 1
    assert m["fraud_value_caught_pct"] == pytest.approx(100 * 110 / 111)


def test_threshold_metrics_matches_sklearn_on_random_data():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.random(500)
    m = me.threshold_metrics(y, s, 0.7)
    pred = (s >= 0.7).astype(int)
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred))
    assert m["f1"] == pytest.approx(f1_score(y, pred))


def test_threshold_is_inclusive_and_undefined_ratios_are_none():
    m = me.threshold_metrics([1, 0], [0.5, 0.2], 0.5)
    assert m["tp"] == 1                                   # score == threshold raises an alert
    none = me.threshold_metrics([1, 0], [0.1, 0.2], 0.9)  # no alerts at all
    assert none["precision"] is None and none["false_alarms_per_caught_fraud"] is None
    assert none["recall"] == 0


@pytest.mark.parametrize("y, s, a, message", [
    ([1, 0], [0.1], None, "has 2 values"),
    ([2, 0], [0.1, 0.2], None, "only 0"),
    ([1, 0], [np.nan, 0.2], None, "NaN"),
    ([1, 0], [0.1, 0.2], [1, -1], "not negative"),
    ([], [], None, "No rows"),
])
def test_bad_inputs_are_rejected(y, s, a, message):
    with pytest.raises(ValueError, match=message):
        me.threshold_metrics(y, s, 0.5, a)


def test_ranking_metrics_match_sklearn_and_baseline_is_fraud_rate():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.2).astype(int)
    s = rng.random(300) + y * 0.3
    r = me.ranking_metrics(y, s)
    assert r["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert r["pr_auc"] == pytest.approx(average_precision_score(y, s))
    assert r["pr_auc_baseline"] == pytest.approx(y.mean())
    assert me.ranking_metrics([0, 0], [0.1, 0.2])["roc_auc"] is None     # one class only


# ---------------------------------------------------------------- the threshold curve
def test_threshold_curve_matches_brute_force_with_ties():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(5, 60))
        y = (rng.random(n) < 0.3).astype(int)
        s = np.round(rng.random(n), 1)
        a = np.round(rng.random(n) * 100, 2)
        curve = me.threshold_curve(y, s, a)
        assert curve["score"].is_monotonic_decreasing and curve["alerts"].is_monotonic_increasing
        for _, row in curve.iterrows():
            m = me.threshold_metrics(y, s, row["score"], a)
            assert (m["tp"], m["fp"], m["fn"], m["tn"], m["alerts"]) == (row.tp, row.fp, row.fn, row.tn, row.alerts)
            assert m["fraud_value_caught"] == pytest.approx(row.fraud_value_caught)


# ---------------------------------------------------------------- choosing thresholds
def test_budget_threshold_never_exceeds_budget_and_keeps_ties_together():
    rng = np.random.default_rng(3)
    for _ in range(100):
        s = np.round(rng.random(int(rng.integers(10, 3000))), int(rng.integers(1, 4)))
        for budget in (1, 2, 5, 50, 500):
            t = me.threshold_for_budget(s, budget)
            alerts = int((s >= t).sum())
            assert alerts <= budget * s.size / 1000 + 1e-9
            # the next distinct score below would break the budget (so the budget is used as fully as ties allow)
            below = s[s < t]
            if below.size:
                assert (s >= below.max()).sum() > budget * s.size / 1000


def test_budget_threshold_sits_between_scores_and_handles_impossible_budgets():
    s = np.array([0.9, 0.8, 0.5, 0.1] + [0.0] * 996)
    t = me.threshold_for_budget(s, 2)               # 2 alerts allowed
    assert 0.5 < t < 0.8 and t == pytest.approx(0.65)
    tied = np.zeros(1000)
    assert (tied >= me.threshold_for_budget(tied, 2)).sum() == 0   # 1,000 tied scores cannot fit 2 alerts
    with pytest.raises(ValueError):
        me.threshold_for_budget(s, 0)


def test_max_f1_threshold_reaches_the_best_f1_and_prefers_fewer_alerts_on_ties():
    rng = np.random.default_rng(4)
    for _ in range(50):
        y = (rng.random(200) < 0.2).astype(int)
        if y.sum() == 0:
            continue
        s = np.round(rng.random(200) + 0.3 * y, 2)
        t = me.threshold_max_f1(y, s)
        assert me.threshold_metrics(y, s, t)["f1"] == pytest.approx(me.threshold_curve(y, s)["f1"].max())
    # Two thresholds tie on F1 (alert {a} or {a, b, c, d} with b a fraud...): the stricter one wins.
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])       # F1 at >=0.9: 2/3 ; at >=0.7: 2*2/(4+1) = 0.8 ; take the best
    assert me.threshold_metrics(y, s, me.threshold_max_f1(y, s))["f1"] == pytest.approx(0.8)
    y2, s2 = np.array([1, 0, 0, 1]), np.array([0.9, 0.5, 0.4, 0.3])   # F1 2/3 at >=0.9 and 2/3 at >=0.3
    assert me.threshold_max_f1(y2, s2) > 0.5


def test_recall_at_fpr_and_precision_at_prevalence():
    y = np.array([1, 1, 1, 1] + [0] * 1000)
    s = np.r_[[0.9, 0.8, 0.3, 0.2], np.linspace(0, 0.85, 1000)]
    # legit scores above 0.8: those > 0.8 -> about 59 of 1000; FPR 0.1% allows 1 false alarm -> only the 0.9 fraud
    assert me.recall_at_fpr(y, s, 0.001) == pytest.approx(0.25)
    assert me.precision_at_prevalence(0.5, 0.01, 0.01) == pytest.approx(0.005 / (0.005 + 0.0099))
    # re-expressing at the set's own prevalence gives the set's own precision
    m = me.threshold_metrics(y, s, 0.5)
    fpr = m["fp"] / 1000
    assert me.precision_at_prevalence(m["recall"], fpr, 4 / 1004) == pytest.approx(m["precision"])


# ---------------------------------------------------------------- bursts and the bootstrap
def test_global_burst_ids_span_the_whole_file_and_skip_duplicates():
    df = pd.DataFrame({"Time": [0, 300, 900, 1501, 5000, 5000, 9000],
                       "Class": [1, 1, 1, 1, 1, 0, 1],
                       "is_exact_duplicate": [False, False, False, False, False, False, True]})
    ids = me.global_burst_ids(df)
    # 0, 300, 900 (gaps 300 and 600 -> same burst), 1501 (gap 601 -> new), 5000 new; legit and duplicate -> -1
    assert ids.tolist() == [0, 0, 0, 1, 2, -1, -1]
    # a holdout that only sees the rows at 0 and 900 still treats them as ONE attack
    assert ids.iloc[0] == ids.iloc[2]


def test_kish_effective_n():
    assert me.kish_effective_n([3, 3, 3]) == pytest.approx(3)
    assert me.kish_effective_n([100, 1]) == pytest.approx(101 ** 2 / 10001)
    assert me.burst_summary([1, 1, 0, 1], [0, 0, -1, 1])["bursts"] == 2


def test_burst_bootstrap_resamples_whole_bursts_reproducibly():
    y = np.array([0] * 50 + [1] * 6)
    bursts = np.array([-1] * 50 + [7, 7, 7, 9, 9, 12])
    plan = me.BurstBootstrap(y, bursts, n_boot=30, seed=5)
    for b in range(30):
        w = plan.counts(b)
        assert w[:50].sum() == 50                                   # as many legit draws as legit rows
        assert len(set(w[50:53])) == 1 and len(set(w[53:55])) == 1  # members of a burst move together
        assert (w[50:53][0] + w[53] + w[55]) == 3                   # 3 bursts drawn
    assert np.array_equal(plan.counts(4), me.BurstBootstrap(y, bursts, n_boot=30, seed=5).counts(4))
    assert not np.array_equal(plan.counts(4), plan.counts(5))
    jack = plan.leave_one_burst_out()
    assert len(jack) == 3 and all(w.sum() == len(y) - k for w, k in zip(jack, (3, 2, 1)))
    with pytest.raises(ValueError):
        me.BurstBootstrap([1, 0], [-1, -1])


def test_sorted_scores_weighted_metrics_match_sklearn():
    rng = np.random.default_rng(6)
    for _ in range(100):
        n = int(rng.integers(20, 300))
        y = (rng.random(n) < 0.2).astype(int)
        s = np.round(rng.random(n), int(rng.integers(1, 4)))
        w = rng.integers(0, 4, n).astype(float)
        if not (0 < (w * y).sum() and (w * (1 - y)).sum() > 0):
            continue
        ss = me.SortedScores(y, s)
        ap, roc = ss.ap_roc(w)
        assert ap == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-12)
        assert roc == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)
        assert ss.budget_threshold(5) == me.threshold_for_budget(s, 5)
        if y.sum():
            assert ss.f1_threshold() == me.threshold_max_f1(y, s)
            t = ss.f1_threshold()
            assert ss.at_threshold(t)["f1"] == pytest.approx(me.threshold_metrics(y, s, t)["f1"])


def test_bootstrap_intervals_bracket_point_estimates_and_shrink_with_more_bursts():
    def width(n_bursts):
        rng = np.random.default_rng(7)
        y = np.r_[np.zeros(5000), np.ones(n_bursts * 3)].astype(int)
        bursts = np.r_[np.full(5000, -1), np.repeat(np.arange(n_bursts), 3)]
        # members of a burst look alike (same attacker): one score per burst, repeated
        s = np.r_[rng.random(5000), np.repeat(rng.random(n_bursts), 3) * 0.5 + 0.4]
        out = me.bootstrap_threshold_metrics(me.SortedScores(y, s), 0.65, me.BurstBootstrap(y, bursts, n_boot=300, seed=1))
        for key in ("recall", "pr_auc", "roc_auc"):
            assert out[key]["low"] <= out[key]["estimate"] <= out[key]["high"], key
        return out["recall"]["high"] - out["recall"]["low"]     # recall does not depend on the fraud rate

    assert width(60) < width(6)


# ---------------------------------------------------------------- descriptive tables
def test_burst_table_counts_frauds_before_the_first_alert():
    y = np.array([1, 1, 1, 0, 1, 1])
    s = np.array([0.1, 0.9, 0.2, 0.95, 0.1, 0.2])
    bursts = np.array([0, 0, 0, -1, 1, 1])
    times = np.array([10, 20, 30, 40, 5000, 5010])
    a = np.array([1, 2, 3, 99, 4, 5])
    t = me.burst_table(y, s, 0.5, bursts, times, a)
    assert t["frauds"].tolist() == [3, 2]
    assert t["frauds_alerted"].tolist() == [1, 0]
    assert t["frauds_before_first_alert"].tolist() == [1, 2]       # burst 1 never alerted: all 2 came first
    assert t["fraud_value_caught"].tolist() == [2.0, 0.0]


def test_reliability_largest_frauds_and_value_concentration():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.0, 0.02, 0.6, 0.995, 0.3, 0.2])
    rel = me.reliability_table(y, s)
    assert rel["rows"].sum() == 6 and rel["actual_frauds"].sum() == 3
    top = me.largest_frauds(y, s, 0.5, [1, 2, 50, 10, 3, 20], [11, 12, 13, 14, 15, 16], top=2)
    assert top["transaction_id"].tolist() == [13, 16] and top["alerted"].tolist() == [True, False]
    vc = me.value_concentration([1, 1, 1, 0], [60, 30, 10, 1000])
    assert vc["fraud_value"] == 100 and vc["frauds_for_half_of_value"] == 1 and vc["top5_share_pct"] == pytest.approx(100)
