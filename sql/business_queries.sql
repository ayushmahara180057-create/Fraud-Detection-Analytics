-- =====================================================================================
-- Business queries: dashboard KPIs, exposure, monitoring segments and evaluation coverage
--
-- Run them all with:  python -m src.database run   (results: reports/sql_results.md)
-- Portable SQL: written in the subset shared by PostgreSQL and SQLite; the test suite runs every query
-- on each configured database (README states which databases have been verified).
--
-- About customer-level analysis
--   The brief asks for customer-level analysis "where customer identifiers are available".
--   They are NOT available: the dataset has no customer, card, merchant or location column.
--   Queries such as "spend per customer" or "riskiest merchants" are therefore deliberately
--   not written - they would need invented data. There is no honest customer proxy either:
--   feature_group_id groups rows with identical features (e.g. a repeated payment); it is not a
--   customer and is used only for duplicate and leakage checks.
--
-- Segment rates below are POINT estimates on historical labels (descriptive). Their uncertainty
-- (hour-level bootstrap intervals) is computed in Python - see reports/eda_findings.md.
-- =====================================================================================


-- name: b01_kpi_dashboard
-- question: Which headline numbers should the dashboard show (with and without duplicate copies)?
-- concepts: aggregates, CASE inside aggregates, NOT on a boolean
SELECT COUNT(*)                                                                  AS transactions,
       SUM(actual_fraud)                                                         AS actual_frauds,
       ROUND(CAST(100.0 * SUM(actual_fraud) / COUNT(*) AS NUMERIC), 4)           AS actual_fraud_rate_pct,
       ROUND(CAST(SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END) AS NUMERIC), 2) AS actual_fraud_value,
       SUM(CASE WHEN actual_fraud = 1 AND NOT is_exact_duplicate THEN 1 ELSE 0 END)      AS actual_frauds_without_copies,
       ROUND(CAST(SUM(CASE WHEN actual_fraud = 1 AND NOT is_exact_duplicate THEN amount ELSE 0 END)
                  AS NUMERIC), 2)                                                AS actual_fraud_value_without_copies,
       ROUND(CAST(AVG(CASE WHEN actual_fraud = 1 THEN amount END) AS NUMERIC), 2) AS average_fraud_amount
FROM transactions;


-- name: b02_exposure_by_fraud_decile
-- question: How concentrated is fraud exposure? Split the frauds into 10 near-equal groups (NTILE: sizes differ by at most one) from largest to smallest amount.
-- concepts: CTE, window functions (NTILE, SUM OVER, running share), GROUP BY
WITH ranked AS (
    SELECT amount,
           NTILE(10) OVER (ORDER BY amount DESC, transaction_id) AS decile
    FROM transactions
    WHERE actual_fraud = 1
)
SELECT decile,
       COUNT(*)                                                                  AS frauds,
       MIN(amount)                                                               AS smallest_amount,
       MAX(amount)                                                               AS largest_amount,
       ROUND(CAST(SUM(amount) AS NUMERIC), 2)                                    AS fraud_value,
       ROUND(CAST(100.0 * SUM(amount) / NULLIF(SUM(SUM(amount)) OVER (), 0) AS NUMERIC), 2) AS share_of_fraud_value_pct,
       ROUND(CAST(100.0 * SUM(SUM(amount)) OVER (ORDER BY decile ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                  / NULLIF(SUM(SUM(amount)) OVER (), 0) AS NUMERIC), 2)          AS cumulative_share_pct
FROM ranked
GROUP BY decile
ORDER BY decile;


-- name: b03_monitoring_segments_all_rows
-- question: Which predefined monitoring segments have a higher fraud rate than average? (business view, all rows)
-- concepts: CTE, CASE flags, UNION ALL, CROSS JOIN with a one-row CTE, aggregates
WITH flagged AS (
    SELECT t.actual_fraud,
           CASE WHEN t.amount = 0 THEN 1 ELSE 0 END                      AS seg_zero,
           CASE WHEN t.amount > 0 AND t.amount <= 1 THEN 1 ELSE 0 END    AS seg_small,
           CASE WHEN t.amount > 500 THEN 1 ELSE 0 END                    AS seg_large,
           CASE WHEN h.is_assumed_night THEN 1 ELSE 0 END                AS seg_night
    FROM transactions AS t
    INNER JOIN dim_hour AS h ON h.elapsed_hour = t.elapsed_hour
),
overall AS (
    SELECT 1.0 * SUM(actual_fraud) / COUNT(*) AS rate FROM flagged
),
segments AS (
    SELECT 'Amount = 0' AS segment, COUNT(*) AS transactions, SUM(actual_fraud) AS frauds FROM flagged WHERE seg_zero = 1
    UNION ALL
    SELECT 'Amount > 0 and <= 1', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_small = 1
    UNION ALL
    SELECT 'Amount > 500', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_large = 1
    UNION ALL
    SELECT 'Night 00:00-05:59 (assumed clock)', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_night = 1
    UNION ALL
    SELECT 'Day 06:00-23:59 (assumed clock)', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_night = 0
)
SELECT s.segment,
       s.transactions,
       s.frauds,
       ROUND(CAST(100.0 * s.frauds / s.transactions AS NUMERIC), 4)              AS fraud_rate_pct,
       ROUND(CAST((1.0 * s.frauds / s.transactions) / NULLIF(o.rate, 0) AS NUMERIC), 2)     AS lift
FROM segments AS s
CROSS JOIN overall AS o
ORDER BY lift DESC;


-- name: b04_monitoring_segments_training_rows
-- question: What are the segment lifts on training rows only - the evidence later phases may use? These are point estimates; whether a segment robustly holds is decided by the bootstrap intervals in reports/eda_findings.md (e.g. 'Amount = 0' has few training frauds).
-- concepts: view (v_modelling_sample), CTE, CASE, UNION ALL, CROSS JOIN
WITH flagged AS (
    SELECT actual_fraud,
           CASE WHEN amount = 0 THEN 1 ELSE 0 END                        AS seg_zero,
           CASE WHEN amount > 0 AND amount <= 1 THEN 1 ELSE 0 END        AS seg_small,
           CASE WHEN amount > 500 THEN 1 ELSE 0 END                      AS seg_large,
           CASE WHEN is_assumed_night THEN 1 ELSE 0 END                  AS seg_night
    FROM v_modelling_sample
),
overall AS (
    SELECT 1.0 * SUM(actual_fraud) / COUNT(*) AS rate FROM flagged
),
segments AS (
    SELECT 'Amount = 0' AS segment, COUNT(*) AS transactions, SUM(actual_fraud) AS frauds FROM flagged WHERE seg_zero = 1
    UNION ALL
    SELECT 'Amount > 0 and <= 1', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_small = 1
    UNION ALL
    SELECT 'Amount > 500', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_large = 1
    UNION ALL
    SELECT 'Night 00:00-05:59 (assumed clock)', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_night = 1
    UNION ALL
    SELECT 'Day 06:00-23:59 (assumed clock)', COUNT(*), SUM(actual_fraud) FROM flagged WHERE seg_night = 0
)
SELECT s.segment,
       s.transactions,
       s.frauds,
       ROUND(CAST(100.0 * s.frauds / s.transactions AS NUMERIC), 4)              AS fraud_rate_pct,
       ROUND(CAST((1.0 * s.frauds / s.transactions) / NULLIF(o.rate, 0) AS NUMERIC), 2)     AS lift
FROM segments AS s
CROSS JOIN overall AS o
ORDER BY lift DESC;


-- name: b05_count_risk_vs_money_risk
-- question: Are the riskiest amount bands (per transaction) also the ones that carry the most fraud value?
-- concepts: CTE, INNER JOIN, two window rankings (RANK) side by side
WITH bands AS (
    SELECT b.band_id,
           b.band_label,
           1.0 * SUM(t.actual_fraud) / COUNT(*)                          AS fraud_rate,
           SUM(CASE WHEN t.actual_fraud = 1 THEN t.amount ELSE 0 END)    AS fraud_value
    FROM transactions AS t
    INNER JOIN dim_amount_band AS b ON b.band_id = t.amount_band_id
    GROUP BY b.band_id, b.band_label
)
SELECT band_label,
       ROUND(CAST(100.0 * fraud_rate AS NUMERIC), 4)                             AS fraud_rate_pct,
       RANK() OVER (ORDER BY fraud_rate DESC)                                    AS rank_by_fraud_rate,
       ROUND(CAST(fraud_value AS NUMERIC), 2)                                    AS fraud_value,
       RANK() OVER (ORDER BY fraud_value DESC)                                   AS rank_by_fraud_value
FROM bands
ORDER BY band_id;


-- name: b06_exact_one_amounts
-- question: Inside the '>0 to 1' band, are amounts of exactly 1.00 riskier than smaller amounts? (post-hoc observation from Phase 3)
-- concepts: CASE, WHERE, GROUP BY, aggregates
SELECT CASE WHEN amount = 1 THEN 'exactly 1.00' ELSE 'more than 0, less than 1' END AS amount_group,
       COUNT(*)                                                                  AS transactions,
       SUM(actual_fraud)                                                         AS frauds,
       ROUND(CAST(100.0 * SUM(actual_fraud) / COUNT(*) AS NUMERIC), 4)           AS fraud_rate_pct
FROM transactions
WHERE amount > 0 AND amount <= 1
GROUP BY CASE WHEN amount = 1 THEN 'exactly 1.00' ELSE 'more than 0, less than 1' END
ORDER BY fraud_rate_pct DESC;


-- name: b07_day_comparison
-- question: Did day 1 and day 2 look alike in volume, fraud and fraud value?
-- concepts: INNER JOIN to a dimension, GROUP BY, aggregates, CASE
SELECT h.day_number,
       COUNT(*)                                                                  AS transactions,
       SUM(t.actual_fraud)                                                       AS frauds,
       ROUND(CAST(100.0 * SUM(t.actual_fraud) / COUNT(*) AS NUMERIC), 4)         AS fraud_rate_pct,
       ROUND(CAST(SUM(CASE WHEN t.actual_fraud = 1 THEN t.amount ELSE 0 END) AS NUMERIC), 2) AS fraud_value
FROM transactions AS t
INNER JOIN dim_hour AS h ON h.elapsed_hour = t.elapsed_hour
GROUP BY h.day_number
ORDER BY h.day_number;


-- name: b08_holdout_night_coverage
-- question: Can each evaluation set test a night-time effect? (How many assumed-night rows are in each validation and test set?)
-- concepts: INNER JOIN, WHERE ... IN, CASE, GROUP BY, UNION ALL
SELECT 'random'                                                                  AS split_method,
       t.split_random                                                            AS part,
       COUNT(*)                                                                  AS transactions,
       SUM(CASE WHEN h.is_assumed_night THEN 1 ELSE 0 END)                       AS night_rows,
       SUM(CASE WHEN h.is_assumed_night THEN t.actual_fraud ELSE 0 END)          AS night_frauds
FROM transactions AS t
INNER JOIN dim_hour AS h ON h.elapsed_hour = t.elapsed_hour
WHERE t.split_random IN ('validation', 'test')
GROUP BY t.split_random
UNION ALL
SELECT 'chronological',
       t.split_time,
       COUNT(*),
       SUM(CASE WHEN h.is_assumed_night THEN 1 ELSE 0 END),
       SUM(CASE WHEN h.is_assumed_night THEN t.actual_fraud ELSE 0 END)
FROM transactions AS t
INNER JOIN dim_hour AS h ON h.elapsed_hour = t.elapsed_hour
WHERE t.split_time IN ('validation', 'test')
GROUP BY t.split_time
ORDER BY split_method, part;
