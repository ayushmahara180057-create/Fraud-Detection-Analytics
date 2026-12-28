-- =====================================================================================
-- Fraud analysis queries
--
-- Run them all with:  python -m src.database run   (results: reports/sql_results.md)
-- Portable SQL: written in the subset shared by PostgreSQL and SQLite; the test suite runs every query
-- on each configured database (README states which databases have been verified).
--
-- Conventions
--   * actual_fraud = the HISTORICAL label (1 = fraud). Nothing here is a prediction.
--   * Percentages are computed as 100.0 * part / whole. The 100.0 (not 100) forces decimal division:
--     in SQL, integer / integer would drop the decimals (3 / 4 = 0).
--   * ROUND(CAST(x AS NUMERIC), n): PostgreSQL only rounds NUMERIC values, so the CAST keeps the query portable.
--   * Rates here are point estimates. Uncertainty (bootstrap intervals) is handled in Python (Phase 3).
-- =====================================================================================


-- name: q01_overview
-- question: How many transactions and frauds are there, and how much money is involved?
-- concepts: SELECT, aggregate functions (COUNT, SUM), CASE, fraud percentage
SELECT COUNT(*)                                                                  AS transactions,
       SUM(actual_fraud)                                                         AS frauds,
       ROUND(CAST(100.0 * SUM(actual_fraud) / COUNT(*) AS NUMERIC), 4)           AS fraud_rate_pct,
       ROUND(CAST(SUM(amount) AS NUMERIC), 2)                                    AS total_amount,
       ROUND(CAST(SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END) AS NUMERIC), 2) AS fraud_amount,
       ROUND(CAST(100.0 * SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END) / NULLIF(SUM(amount), 0)
                  AS NUMERIC), 4)                                                AS fraud_share_of_value_pct
FROM transactions;


-- name: q02_class_distribution
-- question: How imbalanced are the classes, and how do the AVERAGE (mean) amounts differ? Means are pulled up by a few large amounts - for the typical (median) amount see q10, which points the other way.
-- concepts: GROUP BY, CASE, aggregates, window function over a grouped result (SUM(COUNT(*)) OVER ())
SELECT CASE WHEN actual_fraud = 1 THEN 'fraud' ELSE 'legitimate' END             AS actual_class,
       COUNT(*)                                                                  AS transactions,
       ROUND(CAST(100.0 * COUNT(*) / SUM(COUNT(*)) OVER () AS NUMERIC), 4)       AS share_pct,
       ROUND(CAST(AVG(amount) AS NUMERIC), 2)                                    AS mean_amount,
       CAST(MIN(amount) AS DOUBLE PRECISION)                                     AS min_amount,
       CAST(MAX(amount) AS DOUBLE PRECISION)                                     AS max_amount
FROM transactions
GROUP BY actual_fraud
ORDER BY actual_fraud;


-- name: q03_largest_frauds
-- question: Which are the ten largest frauds, and when did they happen?
-- concepts: SELECT, WHERE, ORDER BY, LIMIT, INNER JOIN
SELECT t.transaction_id,
       t.elapsed_hour,
       t.amount,
       b.band_label,
       t.split_random
FROM transactions AS t
INNER JOIN dim_amount_band AS b ON b.band_id = t.amount_band_id
WHERE t.actual_fraud = 1
ORDER BY t.amount DESC, t.transaction_id
LIMIT 10;


-- name: q04_fraud_by_amount_band
-- question: Which amount ranges are riskiest per transaction, and where is the fraud money?
-- concepts: INNER JOIN, GROUP BY, aggregates, CASE, window function (share of a total)
SELECT b.band_id,
       b.band_label,
       COUNT(t.transaction_id)                                                   AS transactions,
       SUM(t.actual_fraud)                                                       AS frauds,
       ROUND(CAST(100.0 * SUM(t.actual_fraud) / COUNT(t.transaction_id) AS NUMERIC), 4) AS fraud_rate_pct,
       ROUND(CAST(SUM(CASE WHEN t.actual_fraud = 1 THEN t.amount ELSE 0 END) AS NUMERIC), 2) AS fraud_amount,
       ROUND(CAST(100.0 * SUM(CASE WHEN t.actual_fraud = 1 THEN t.amount ELSE 0 END)
                  / NULLIF(SUM(SUM(CASE WHEN t.actual_fraud = 1 THEN t.amount ELSE 0 END)) OVER (), 0)
                  AS NUMERIC), 2)                                                AS share_of_fraud_value_pct
FROM dim_amount_band AS b
INNER JOIN transactions AS t ON t.amount_band_id = b.band_id
GROUP BY b.band_id, b.band_label
ORDER BY b.band_id;


-- name: q05_bands_above_overall_rate
-- question: Which amount bands have a fraud rate above the overall fraud rate?
-- concepts: GROUP BY, HAVING, scalar subquery, INNER JOIN
SELECT b.band_label,
       COUNT(*)                                                                  AS transactions,
       SUM(t.actual_fraud)                                                       AS frauds,
       ROUND(CAST(100.0 * SUM(t.actual_fraud) / COUNT(*) AS NUMERIC), 4)         AS fraud_rate_pct
FROM transactions AS t
INNER JOIN dim_amount_band AS b ON b.band_id = t.amount_band_id
GROUP BY b.band_id, b.band_label
HAVING 1.0 * SUM(t.actual_fraud) / COUNT(*) > (SELECT 1.0 * SUM(actual_fraud) / COUNT(*) FROM transactions)
ORDER BY fraud_rate_pct DESC;


-- name: q06_hourly_profile
-- question: For each of the 48 hours, what are the volume, frauds and fraud rate? Hours without any fraud must still appear.
-- concepts: CTE, LEFT JOIN (keeps hours with no frauds), COALESCE, CASE
WITH hourly_volume AS (
    SELECT elapsed_hour, COUNT(*) AS transactions
    FROM transactions
    GROUP BY elapsed_hour
),
hourly_frauds AS (
    SELECT elapsed_hour, COUNT(*) AS frauds, SUM(amount) AS fraud_amount
    FROM transactions
    WHERE actual_fraud = 1
    GROUP BY elapsed_hour
)
SELECT h.elapsed_hour,
       h.day_number,
       h.hour_of_day_assumed,
       COALESCE(v.transactions, 0)                                               AS transactions,
       COALESCE(f.frauds, 0)                                                     AS frauds,
       ROUND(CAST(COALESCE(f.fraud_amount, 0) AS NUMERIC), 2)                    AS fraud_amount,
       CASE WHEN COALESCE(v.transactions, 0) = 0 THEN NULL
            ELSE ROUND(CAST(100.0 * COALESCE(f.frauds, 0) / v.transactions AS NUMERIC), 4)
       END                                                                       AS fraud_rate_pct
FROM dim_hour AS h
LEFT JOIN hourly_volume AS v ON v.elapsed_hour = h.elapsed_hour
LEFT JOIN hourly_frauds AS f ON f.elapsed_hour = h.elapsed_hour
ORDER BY h.elapsed_hour;


-- name: q07_night_vs_day
-- question: Is the fraud rate higher in the assumed night hours (00:00-05:59) than during the day?
-- concepts: INNER JOIN, CASE, GROUP BY, aggregates
SELECT CASE WHEN h.is_assumed_night THEN 'night 00:00-05:59 (assumed clock)'
            ELSE 'day 06:00-23:59 (assumed clock)' END                          AS period,
       COUNT(*)                                                                  AS transactions,
       SUM(t.actual_fraud)                                                       AS frauds,
       ROUND(CAST(100.0 * SUM(t.actual_fraud) / COUNT(*) AS NUMERIC), 4)         AS fraud_rate_pct
FROM transactions AS t
INNER JOIN dim_hour AS h ON h.elapsed_hour = t.elapsed_hour
GROUP BY h.is_assumed_night
ORDER BY period DESC;


-- name: q08_hourly_running_totals
-- question: How does fraud exposure accumulate over the 48 hours, and how does each hour compare with the one before?
-- concepts: CTE, window functions (running SUM, LAG, RANK)
WITH hourly AS (
    SELECT elapsed_hour,
           COUNT(*)                                                  AS transactions,
           SUM(actual_fraud)                                         AS frauds,
           SUM(CASE WHEN actual_fraud = 1 THEN amount ELSE 0 END)    AS fraud_amount
    FROM transactions
    GROUP BY elapsed_hour
)
SELECT elapsed_hour,
       transactions,
       frauds,
       ROUND(CAST(fraud_amount AS NUMERIC), 2)                                   AS fraud_amount,
       ROUND(CAST(SUM(fraud_amount) OVER (ORDER BY elapsed_hour
                  ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS NUMERIC), 2) AS cumulative_fraud_amount,
       frauds - LAG(frauds) OVER (ORDER BY elapsed_hour)                         AS change_in_frauds_vs_previous_hour,
       RANK() OVER (ORDER BY 1.0 * frauds / transactions DESC)                   AS fraud_rate_rank
FROM hourly
ORDER BY elapsed_hour;


-- name: q09_top_hours_by_fraud_rate
-- question: Which three hours have the highest fraud rate, and how busy were they? (Exact duplicate copies are included, as in all business figures; the count without them is shown alongside.)
-- concepts: CTE chain, window function (DENSE_RANK), filtering on a window result, CASE inside an aggregate
WITH hourly AS (
    SELECT elapsed_hour,
           COUNT(*)                                       AS transactions,
           SUM(actual_fraud)                              AS frauds,
           SUM(CASE WHEN actual_fraud = 1 AND NOT is_exact_duplicate THEN 1 ELSE 0 END) AS frauds_excluding_copies,
           1.0 * SUM(actual_fraud) / COUNT(*)             AS fraud_rate
    FROM transactions
    GROUP BY elapsed_hour
),
ranked AS (
    SELECT elapsed_hour, transactions, frauds, frauds_excluding_copies, fraud_rate,
           DENSE_RANK() OVER (ORDER BY fraud_rate DESC)   AS rate_rank,
           DENSE_RANK() OVER (ORDER BY transactions ASC)  AS volume_rank_quietest_first
    FROM hourly
)
SELECT rate_rank,
       elapsed_hour,
       transactions,
       frauds,
       frauds_excluding_copies,
       ROUND(CAST(100.0 * fraud_rate AS NUMERIC), 4)                             AS fraud_rate_pct,
       volume_rank_quietest_first
FROM ranked
WHERE rate_rank <= 3
ORDER BY rate_rank, elapsed_hour;


-- name: q10_median_amount_by_class
-- question: What is the median (typical) amount of a fraud compared with a legitimate transaction?
-- concepts: CTE, window functions (ROW_NUMBER, COUNT OVER PARTITION BY), a median without PERCENTILE_CONT
WITH ordered AS (
    SELECT actual_fraud,
           amount,
           ROW_NUMBER() OVER (PARTITION BY actual_fraud ORDER BY amount) AS position,
           COUNT(*)     OVER (PARTITION BY actual_fraud)                 AS class_size
    FROM transactions
)
SELECT CASE WHEN actual_fraud = 1 THEN 'fraud' ELSE 'legitimate' END             AS actual_class,
       ROUND(CAST(AVG(amount) AS NUMERIC), 2)                                    AS median_amount
FROM ordered
WHERE position IN ((class_size + 1) / 2, (class_size + 2) / 2)  -- middle value(s); integer division
GROUP BY actual_fraud
ORDER BY actual_fraud;


-- name: q11_frauds_above_average_legit_amount
-- question: How many frauds are larger than the average legitimate transaction, and what share of fraud value do they carry?
-- concepts: scalar subqueries (in WHERE and SELECT), aggregates
SELECT COUNT(*)                                                                  AS frauds_above_average,
       ROUND(CAST(SUM(amount) AS NUMERIC), 2)                                    AS their_amount,
       ROUND(CAST(100.0 * SUM(amount)
                  / NULLIF((SELECT SUM(amount) FROM transactions WHERE actual_fraud = 1), 0) AS NUMERIC), 2) AS share_of_fraud_value_pct,
       (SELECT ROUND(CAST(AVG(amount) AS NUMERIC), 2) FROM transactions WHERE actual_fraud = 0) AS average_legit_amount
FROM transactions
WHERE actual_fraud = 1
  AND amount > (SELECT AVG(amount) FROM transactions WHERE actual_fraud = 0);


-- name: q12_duplicate_records
-- question: Data quality - which records are exact duplicates, and does an independent SQL check flag exactly the same rows as Phase 2? (All 31 original columns are compared directly; Phase 2's feature_group_id is not used.)
-- concepts: CTE, INNER JOIN, named WINDOW with ROW_NUMBER and COUNT over a 31-column PARTITION BY, CASE
WITH numbered AS (
    SELECT t.actual_fraud,
           t.is_exact_duplicate,
           ROW_NUMBER() OVER (same_record ORDER BY t.transaction_id)             AS copy_number,
           COUNT(*)     OVER same_record                                         AS record_size
    FROM transactions AS t
    INNER JOIN transaction_features AS f ON f.transaction_id = t.transaction_id
    WINDOW same_record AS (PARTITION BY t.time_seconds, t.amount, t.actual_fraud,
                                        f.v1, f.v2, f.v3, f.v4, f.v5, f.v6, f.v7, f.v8, f.v9, f.v10, f.v11, f.v12, f.v13, f.v14, f.v15, f.v16, f.v17, f.v18, f.v19, f.v20, f.v21, f.v22, f.v23, f.v24, f.v25, f.v26, f.v27, f.v28)
)
SELECT SUM(CASE WHEN copy_number = 2 THEN 1 ELSE 0 END)                          AS duplicated_records,
       SUM(CASE WHEN record_size > 1 THEN 1 ELSE 0 END)                          AS rows_involved,
       SUM(CASE WHEN copy_number > 1 THEN 1 ELSE 0 END)                          AS extra_copies,
       SUM(CASE WHEN copy_number = 2 AND actual_fraud = 1 THEN 1 ELSE 0 END)     AS duplicated_fraud_records,
       SUM(CASE WHEN copy_number > 1 AND actual_fraud = 1 THEN 1 ELSE 0 END)     AS extra_fraud_copies,
       SUM(CASE WHEN copy_number > 1 AND is_exact_duplicate THEN 1 ELSE 0 END)   AS flagged_by_both,
       SUM(CASE WHEN copy_number > 1 AND NOT is_exact_duplicate THEN 1 ELSE 0 END) AS found_only_by_sql,
       SUM(CASE WHEN copy_number = 1 AND is_exact_duplicate THEN 1 ELSE 0 END)   AS flagged_only_by_phase_2
FROM numbered;


-- name: q13_split_balance
-- question: Do both Phase 2 splits keep the fraud share balanced across train, validation and test?
-- concepts: UNION ALL, GROUP BY, aggregates
SELECT 'random'                                                                  AS split_method,
       split_random                                                              AS part,
       COUNT(*)                                                                  AS transactions,
       SUM(actual_fraud)                                                         AS frauds,
       ROUND(CAST(100.0 * SUM(actual_fraud) / COUNT(*) AS NUMERIC), 4)           AS fraud_rate_pct
FROM transactions
GROUP BY split_random
UNION ALL
SELECT 'chronological',
       split_time,
       COUNT(*),
       SUM(actual_fraud),
       ROUND(CAST(100.0 * SUM(actual_fraud) / COUNT(*) AS NUMERIC), 4)
FROM transactions
GROUP BY split_time
ORDER BY split_method, part;


-- name: q14_feature_profile_by_class
-- question: On training rows only, how do the strongest anonymised features differ between fraud and legitimate transactions?
-- concepts: view, INNER JOIN (fact table to its 1:1 feature table), GROUP BY, aggregates
SELECT CASE WHEN m.actual_fraud = 1 THEN 'fraud' ELSE 'legitimate' END           AS actual_class,
       COUNT(*)                                                                  AS transactions,
       ROUND(CAST(AVG(f.v14) AS NUMERIC), 3)                                     AS avg_v14,
       ROUND(CAST(AVG(f.v10) AS NUMERIC), 3)                                     AS avg_v10,
       ROUND(CAST(AVG(f.v12) AS NUMERIC), 3)                                     AS avg_v12,
       ROUND(CAST(AVG(f.v4)  AS NUMERIC), 3)                                     AS avg_v4,
       ROUND(CAST(AVG(f.v17) AS NUMERIC), 3)                                     AS avg_v17
FROM v_modelling_sample AS m
INNER JOIN transaction_features AS f ON f.transaction_id = m.transaction_id
GROUP BY m.actual_fraud
ORDER BY m.actual_fraud;


-- name: q15_fraud_burst_summary
-- question: Do frauds arrive in bursts? A burst is a chain of frauds in which each comes at most 10 minutes after the previous one (so a burst can last longer than 10 minutes); a single fraud is a burst of size 1. Exact duplicate copies are included and counted separately.
-- concepts: CTE chain, window functions (LAG, running SUM to number groups), CASE, aggregates
WITH frauds AS (
    SELECT transaction_id, time_seconds, amount, is_exact_duplicate,
           time_seconds - LAG(time_seconds) OVER (ORDER BY time_seconds, transaction_id) AS gap_seconds
    FROM transactions
    WHERE actual_fraud = 1
),
numbered AS (
    SELECT transaction_id, time_seconds, amount, is_exact_duplicate,
           SUM(CASE WHEN gap_seconds IS NULL OR gap_seconds > 600 THEN 1 ELSE 0 END)
               OVER (ORDER BY time_seconds, transaction_id
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)                AS burst_id
    FROM frauds
),
bursts AS (
    SELECT burst_id,
           COUNT(*)                                             AS frauds_in_burst,
           SUM(CASE WHEN is_exact_duplicate THEN 1 ELSE 0 END)  AS copies_in_burst
    FROM numbered
    GROUP BY burst_id
)
SELECT COUNT(*)                                                                  AS bursts_including_single_frauds,
       SUM(CASE WHEN frauds_in_burst >= 2 THEN 1 ELSE 0 END)                     AS bursts_of_2_or_more,
       SUM(CASE WHEN frauds_in_burst = 1 THEN 1 ELSE 0 END)                      AS isolated_frauds,
       MAX(frauds_in_burst)                                                      AS largest_burst,
       SUM(CASE WHEN frauds_in_burst >= 5 THEN frauds_in_burst ELSE 0 END)       AS frauds_in_bursts_of_5_or_more,
       ROUND(CAST(100.0 * SUM(CASE WHEN frauds_in_burst >= 5 THEN frauds_in_burst ELSE 0 END)
                  / NULLIF(SUM(frauds_in_burst), 0) AS NUMERIC), 1)              AS pct_frauds_in_bursts_of_5_or_more,
       SUM(copies_in_burst)                                                      AS frauds_that_are_duplicate_copies
FROM bursts;


-- name: q16_largest_fraud_bursts
-- question: What do the five largest fraud bursts look like (when, how long, how much money)? Same burst definition as q15; exact duplicate copies are included and counted in their own column.
-- concepts: CTE chain, window functions (LAG, running SUM, ROW_NUMBER), GROUP BY, ORDER BY
WITH frauds AS (
    SELECT transaction_id, time_seconds, amount, is_exact_duplicate,
           time_seconds - LAG(time_seconds) OVER (ORDER BY time_seconds, transaction_id) AS gap_seconds
    FROM transactions
    WHERE actual_fraud = 1
),
numbered AS (
    SELECT transaction_id, time_seconds, amount, is_exact_duplicate,
           SUM(CASE WHEN gap_seconds IS NULL OR gap_seconds > 600 THEN 1 ELSE 0 END)
               OVER (ORDER BY time_seconds, transaction_id
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)                AS burst_id
    FROM frauds
),
bursts AS (
    SELECT burst_id,
           COUNT(*)                                       AS frauds_in_burst,
           SUM(CASE WHEN is_exact_duplicate THEN 1 ELSE 0 END) AS duplicate_copies_in_burst,
           MIN(time_seconds) / 3600                       AS starts_in_elapsed_hour,
           MAX(time_seconds) - MIN(time_seconds)          AS duration_seconds,
           SUM(amount)                                    AS burst_amount,
           SUM(CASE WHEN amount = 1 THEN 1 ELSE 0 END)    AS frauds_of_exactly_1
    FROM numbered
    GROUP BY burst_id
)
SELECT ROW_NUMBER() OVER (ORDER BY frauds_in_burst DESC, burst_id)              AS size_rank,
       frauds_in_burst,
       duplicate_copies_in_burst,
       starts_in_elapsed_hour,
       duration_seconds,
       ROUND(CAST(burst_amount AS NUMERIC), 2)                                   AS burst_amount,
       frauds_of_exactly_1
FROM bursts
ORDER BY size_rank
LIMIT 5;
