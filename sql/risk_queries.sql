-- =====================================================================================
-- Risk queries (Phase 6) on the stored model predictions.
--
-- Rules (the Phase 5 / Phase 6 contract):
--   * Every query uses split_column = 'split_time' (the saved model) and the TEST part only: test rows are
--     REPORTED here; every cut-off was chosen earlier on validation rows and is read from risk_thresholds.
--   * risk_score is used only to rank and to compare with a cut-off - never multiplied or added up.
--   * actual_fraud is the historical label. An alert (High band) is a prediction sent to review, not fraud.
--   * Results cover only the test window (one part of day 2), never the whole file.
-- =====================================================================================

-- name: r01_risk_band_summary_test
-- question: How do transactions, labelled frauds and labelled fraud value split across the risk bands in the test window?
-- concepts: VIEW, GROUP BY, CASE, window function over groups (share of total), NULLIF
SELECT risk_band,
       COUNT(*) AS transactions,
       ROUND(CAST(1000.0 * COUNT(*) / SUM(COUNT(*)) OVER () AS NUMERIC), 2) AS per_1000_transactions,
       SUM(actual_fraud) AS labelled_frauds,
       ROUND(CAST(100.0 * SUM(actual_fraud) / NULLIF(COUNT(*), 0) AS NUMERIC), 3) AS fraud_rate_pct,
       ROUND(CAST(100.0 * SUM(actual_fraud) / NULLIF(SUM(SUM(actual_fraud)) OVER (), 0) AS NUMERIC), 1) AS share_of_test_frauds_pct,
       ROUND(CAST(SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END) AS NUMERIC), 2) AS labelled_fraud_value,
       COUNT(*) - SUM(actual_fraud) AS genuine_payments
FROM v_risk_scored
WHERE split_column = 'split_time'
  AND part = 'test'
GROUP BY risk_band
ORDER BY CASE risk_band WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- name: r02_alert_queue_test
-- question: Which 25 test-window alerts have the highest risk scores? (A hindsight ranking of the whole window - a live queue only sees alerts that have already arrived; see the queue replay in reports/risk_analysis.md.)
-- concepts: VIEW, INNER JOIN (dim_hour, dim_amount_band), ROW_NUMBER window function, deterministic tie-break, LIMIT
SELECT ROW_NUMBER() OVER (ORDER BY r.risk_score DESC, r.transaction_id ASC) AS priority_rank,
       r.transaction_id,
       r.elapsed_hour,
       h.hour_of_day_assumed,
       r.amount,
       b.band_label AS amount_band,
       r.risk_score,
       r.actual_fraud AS actual_fraud_label_historical
FROM v_risk_scored AS r
INNER JOIN dim_hour        AS h ON h.elapsed_hour = r.elapsed_hour
INNER JOIN dim_amount_band AS b ON b.band_id      = r.amount_band_id
WHERE r.split_column = 'split_time'
  AND r.part = 'test'
  AND r.risk_band = 'High'
ORDER BY priority_rank
LIMIT 25;

-- name: r03_risk_band_by_amount_band_test
-- question: In which amount ranges do the test-window alerts fall, and where are the labelled frauds they miss?
-- concepts: VIEW, INNER JOIN, conditional aggregation (SUM of CASE), GROUP BY, ORDER BY
SELECT b.band_id AS amount_band_id,
       b.band_label AS amount_band,
       COUNT(*) AS transactions,
       SUM(CASE WHEN r.risk_band = 'High' THEN 1 ELSE 0 END) AS high_alerts,
       SUM(CASE WHEN r.risk_band = 'Medium' THEN 1 ELSE 0 END) AS medium_watch,
       SUM(r.actual_fraud) AS labelled_frauds,
       SUM(CASE WHEN r.risk_band = 'High' AND r.actual_fraud = 1 THEN 1 ELSE 0 END) AS labelled_frauds_alerted,
       ROUND(CAST(SUM(CASE WHEN r.risk_band <> 'High' AND r.actual_fraud = 1 THEN r.amount ELSE 0 END) AS NUMERIC), 2) AS labelled_fraud_value_not_alerted
FROM v_risk_scored AS r
INNER JOIN dim_amount_band AS b ON b.band_id = r.amount_band_id
WHERE r.split_column = 'split_time'
  AND r.part = 'test'
GROUP BY b.band_id, b.band_label
ORDER BY b.band_id;

-- name: r04_alerts_by_hour_test
-- question: Hour by hour in the test window, how many alerts were raised compared with what the budget predicts?
-- concepts: CTE, VIEW, INNER JOIN (only the hours the test window covers - no zero-filled hours), scalar subquery
WITH budget AS (
    SELECT MIN(budget_per_1000) AS high_budget_per_1000
    FROM risk_thresholds
    WHERE split_column = 'split_time'
      AND kind = 'band'
)
SELECT r.elapsed_hour,
       h.hour_of_day_assumed,
       COUNT(*) AS transactions,
       SUM(CASE WHEN r.risk_band = 'High' THEN 1 ELSE 0 END) AS high_alerts,
       ROUND(CAST((SELECT high_budget_per_1000 FROM budget) * COUNT(*) / 1000.0 AS NUMERIC), 2) AS expected_high_alerts,
       SUM(CASE WHEN r.risk_band = 'High' AND r.actual_fraud = 1 THEN 1 ELSE 0 END) AS labelled_frauds_alerted
FROM v_risk_scored AS r
INNER JOIN dim_hour AS h ON h.elapsed_hour = r.elapsed_hour
WHERE r.split_column = 'split_time'
  AND r.part = 'test'
GROUP BY r.elapsed_hour, h.hour_of_day_assumed
ORDER BY r.elapsed_hour;

-- name: r05_scenario_budgets_test
-- question: For each pre-declared alert budget (cut-off chosen on validation), what would alerting have touched in the test window?
-- concepts: non-equi JOIN (score >= cut-off), GROUP BY, conditional aggregation, ORDER BY
SELECT s.budget_per_1000,
       s.cut_off,
       COUNT(*) AS alerts,
       SUM(r.actual_fraud) AS labelled_frauds_alerted,
       ROUND(CAST(SUM(CASE WHEN r.actual_fraud = 1 THEN r.amount ELSE 0 END) AS NUMERIC), 2) AS labelled_fraud_value_alerted,
       COUNT(*) - SUM(r.actual_fraud) AS genuine_payments_alerted,
       ROUND(CAST(SUM(CASE WHEN r.actual_fraud = 0 THEN r.amount ELSE 0 END) AS NUMERIC), 2) AS genuine_value_alerted
FROM risk_thresholds AS s
INNER JOIN v_risk_scored AS r
        ON r.model_name   = s.model_name
       AND r.split_column = s.split_column
       AND r.risk_score  >= s.cut_off
WHERE s.split_column = 'split_time'
  AND s.kind = 'scenario'
  AND r.part = 'test'
GROUP BY s.budget_per_1000, s.cut_off
ORDER BY s.budget_per_1000;
