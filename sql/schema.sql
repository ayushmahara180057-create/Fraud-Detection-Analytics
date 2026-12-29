-- =====================================================================================
-- Fraud Detection & Financial Risk Analytics - relational schema
--
-- Written in the subset of SQL shared by PostgreSQL and SQLite. The test suite creates it and runs
-- every query on each configured database (README states which databases have been verified).
-- src/database.py creates it with:  python -m src.database load
--
-- Design (star schema):
--   transactions          FACT  - one row per transaction: business fields + ACTUAL label + quality flags
--   transaction_features  1:1   - the 28 anonymised PCA features, kept apart (wide, not business-readable)
--   dim_hour              DIM   - the 48 elapsed hours, with an ASSUMED clock hour (no real clock in the data)
--   dim_amount_band       DIM   - the fixed amount bands used throughout the project
--   model_predictions     FACT  - model risk scores (out-of-sample rows only), loaded after Phase 5
--   risk_thresholds       DIM   - risk-band and scenario cut-offs, all chosen on VALIDATION scores (Phase 6)
--   v_risk_scored         VIEW  - predictions + transactions + the part (validation/test) + the risk band
--
-- Honesty rules built into the schema:
--   * actual_fraud is the HISTORICAL label. Predictions live in a different table and never overwrite it.
--   * The data has no customer, card, merchant or location identifiers, so there is no customer table:
--     inventing one would fabricate insights.
-- =====================================================================================

-- Views first, then tables that others depend on (PostgreSQL refuses to drop a table a view still uses)
DROP VIEW IF EXISTS v_risk_scored;
DROP VIEW IF EXISTS v_modelling_sample;
DROP VIEW IF EXISTS v_transactions;
DROP TABLE IF EXISTS risk_thresholds;
DROP TABLE IF EXISTS model_predictions;
DROP TABLE IF EXISTS transaction_features;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS dim_amount_band;
DROP TABLE IF EXISTS dim_hour;

-- -------------------------------------------------------------------------------------
-- Dimension: elapsed hours since the first transaction (0-47)
-- -------------------------------------------------------------------------------------
CREATE TABLE dim_hour (
    elapsed_hour         INTEGER     NOT NULL PRIMARY KEY CHECK (elapsed_hour BETWEEN 0 AND 47),
    day_number           INTEGER     NOT NULL CHECK (day_number IN (1, 2)),
    hour_of_day_assumed  INTEGER     NOT NULL CHECK (hour_of_day_assumed BETWEEN 0 AND 23),
    is_assumed_night     BOOLEAN     NOT NULL,   -- 00:00-05:59 IF the file started at midnight (assumption)
    CHECK (day_number = elapsed_hour / 24 + 1),
    CHECK (hour_of_day_assumed = elapsed_hour - 24 * (elapsed_hour / 24)),
    CHECK (is_assumed_night = (hour_of_day_assumed < 6))
);

-- -------------------------------------------------------------------------------------
-- Dimension: amount bands (right-closed: (1, 10] means "more than 1, up to 10")
-- -------------------------------------------------------------------------------------
CREATE TABLE dim_amount_band (
    band_id          INTEGER       NOT NULL PRIMARY KEY,
    band_label       VARCHAR(20)   NOT NULL UNIQUE,
    lower_exclusive  NUMERIC(12,2),             -- NULL = no lower limit
    upper_inclusive  NUMERIC(12,2)              -- NULL = no upper limit
);

-- -------------------------------------------------------------------------------------
-- Fact: transactions
-- -------------------------------------------------------------------------------------
CREATE TABLE transactions (
    transaction_id      INTEGER       NOT NULL PRIMARY KEY,   -- row position in the original file
    time_seconds        INTEGER       NOT NULL CHECK (time_seconds >= 0),
    elapsed_hour        INTEGER       NOT NULL REFERENCES dim_hour (elapsed_hour),
    amount              NUMERIC(12,2) NOT NULL CHECK (amount >= 0),
    amount_band_id      INTEGER       NOT NULL REFERENCES dim_amount_band (band_id),
    actual_fraud        SMALLINT      NOT NULL CHECK (actual_fraud IN (0, 1)),   -- historical label (Class)
    is_exact_duplicate  BOOLEAN       NOT NULL,   -- extra copy of an identical record (Phase 2)
    feature_group_id    INTEGER       NOT NULL,   -- rows with identical V1-V28 + Amount share an id
    is_amount_outlier   BOOLEAN       NOT NULL,   -- descriptive IQR flag (not a model feature)
    is_zero_amount      BOOLEAN       NOT NULL,
    split_random        VARCHAR(20)   NOT NULL
        CHECK (split_random IN ('train', 'validation', 'test', 'excluded_duplicate')),
    split_time          VARCHAR(20)   NOT NULL
        CHECK (split_time IN ('train', 'validation', 'test', 'excluded_duplicate')),
    -- derived columns must agree with the columns they come from
    CHECK (elapsed_hour = time_seconds / 3600),          -- integer division on both databases
    CHECK (is_zero_amount = (amount = 0))
);

CREATE INDEX idx_transactions_hour   ON transactions (elapsed_hour);
CREATE INDEX idx_transactions_band   ON transactions (amount_band_id);
CREATE INDEX idx_transactions_fraud  ON transactions (actual_fraud);
CREATE INDEX idx_transactions_splits ON transactions (split_random, split_time);

-- -------------------------------------------------------------------------------------
-- Anonymised PCA features, one row per transaction
-- -------------------------------------------------------------------------------------
CREATE TABLE transaction_features (
    transaction_id  INTEGER NOT NULL PRIMARY KEY REFERENCES transactions (transaction_id),
    v1  DOUBLE PRECISION NOT NULL, v2  DOUBLE PRECISION NOT NULL, v3  DOUBLE PRECISION NOT NULL,
    v4  DOUBLE PRECISION NOT NULL, v5  DOUBLE PRECISION NOT NULL, v6  DOUBLE PRECISION NOT NULL,
    v7  DOUBLE PRECISION NOT NULL, v8  DOUBLE PRECISION NOT NULL, v9  DOUBLE PRECISION NOT NULL,
    v10 DOUBLE PRECISION NOT NULL, v11 DOUBLE PRECISION NOT NULL, v12 DOUBLE PRECISION NOT NULL,
    v13 DOUBLE PRECISION NOT NULL, v14 DOUBLE PRECISION NOT NULL, v15 DOUBLE PRECISION NOT NULL,
    v16 DOUBLE PRECISION NOT NULL, v17 DOUBLE PRECISION NOT NULL, v18 DOUBLE PRECISION NOT NULL,
    v19 DOUBLE PRECISION NOT NULL, v20 DOUBLE PRECISION NOT NULL, v21 DOUBLE PRECISION NOT NULL,
    v22 DOUBLE PRECISION NOT NULL, v23 DOUBLE PRECISION NOT NULL, v24 DOUBLE PRECISION NOT NULL,
    v25 DOUBLE PRECISION NOT NULL, v26 DOUBLE PRECISION NOT NULL, v27 DOUBLE PRECISION NOT NULL,
    v28 DOUBLE PRECISION NOT NULL
);

-- -------------------------------------------------------------------------------------
-- Model output (Phases 5-6). PREDICTED risk is stored here, never in transactions.
-- -------------------------------------------------------------------------------------
CREATE TABLE model_predictions (
    model_name       VARCHAR(50)       NOT NULL,
    split_column     VARCHAR(20)       NOT NULL CHECK (split_column IN ('split_random', 'split_time')),
    transaction_id   INTEGER           NOT NULL REFERENCES transactions (transaction_id),
    risk_score       DOUBLE PRECISION  NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
    decision_threshold DOUBLE PRECISION NOT NULL CHECK (decision_threshold >= 0 AND decision_threshold <= 1),
    predicted_fraud  SMALLINT          NOT NULL CHECK (predicted_fraud IN (0, 1)),
    PRIMARY KEY (model_name, split_column, transaction_id),
    CHECK (predicted_fraud = CASE WHEN risk_score >= decision_threshold THEN 1 ELSE 0 END)
);

-- -------------------------------------------------------------------------------------
-- Risk cut-offs (Phase 6). Each is the score that fills an alert BUDGET (alerts per 1,000 transactions) on
-- VALIDATION scores - never on test rows. kind = 'band': the two cut-offs that define High / Medium / Low;
-- kind = 'scenario': the pre-declared what-if budgets.
-- -------------------------------------------------------------------------------------
CREATE TABLE risk_thresholds (
    model_name        VARCHAR(50)       NOT NULL,
    split_column      VARCHAR(20)       NOT NULL CHECK (split_column IN ('split_random', 'split_time')),
    kind              VARCHAR(10)       NOT NULL CHECK (kind IN ('band', 'scenario')),
    budget_per_1000   DOUBLE PRECISION  NOT NULL CHECK (budget_per_1000 > 0 AND budget_per_1000 < 1000),
    cut_off           DOUBLE PRECISION  NOT NULL CHECK (cut_off >= 0 AND cut_off <= 1),
    chosen_on         VARCHAR(12)       NOT NULL CHECK (chosen_on = 'validation'),
    validation_rows   INTEGER           NOT NULL CHECK (validation_rows > 0),
    validation_alerts INTEGER           NOT NULL CHECK (validation_alerts >= 0 AND validation_alerts <= validation_rows),
    PRIMARY KEY (model_name, split_column, kind, budget_per_1000)
);

-- -------------------------------------------------------------------------------------
-- Views
-- -------------------------------------------------------------------------------------
-- Everything a report or dashboard needs about a transaction, in one place
CREATE VIEW v_transactions AS
SELECT t.transaction_id,
       t.time_seconds,
       t.elapsed_hour,
       h.day_number,
       h.hour_of_day_assumed,
       h.is_assumed_night,
       t.amount,
       b.band_id,
       b.band_label,
       t.actual_fraud,
       t.is_exact_duplicate,
       t.feature_group_id,
       t.is_amount_outlier,
       t.is_zero_amount,
       t.split_random,
       t.split_time
FROM transactions AS t
INNER JOIN dim_hour        AS h ON h.elapsed_hour = t.elapsed_hour
INNER JOIN dim_amount_band AS b ON b.band_id      = t.amount_band_id;

-- Rows that are training rows in BOTH Phase 2 splits: the only rows allowed to guide model design
CREATE VIEW v_modelling_sample AS
SELECT *
FROM v_transactions
WHERE split_random = 'train'
  AND split_time   = 'train';

-- Every stored prediction with its transaction, the part of ITS OWN split (validation / test) and its risk band.
-- High: score >= the higher band cut-off (the smaller budget); Medium: >= the lower one; Low: the rest.
-- Queries must filter split_column: the two models score some of the same transactions.
CREATE VIEW v_risk_scored AS
WITH band_cuts AS (
    SELECT model_name,
           split_column,
           MAX(cut_off) AS high_cut,
           MIN(cut_off) AS medium_cut
    FROM risk_thresholds
    WHERE kind = 'band'
    GROUP BY model_name, split_column
)
SELECT p.model_name,
       p.split_column,
       p.transaction_id,
       CASE p.split_column WHEN 'split_time' THEN t.split_time ELSE t.split_random END AS part,
       p.risk_score,
       p.decision_threshold,
       p.predicted_fraud,
       CASE WHEN p.risk_score >= c.high_cut   THEN 'High'
            WHEN p.risk_score >= c.medium_cut THEN 'Medium'
            ELSE 'Low' END AS risk_band,
       t.time_seconds,
       t.elapsed_hour,
       t.amount,
       t.amount_band_id,
       t.actual_fraud
FROM model_predictions AS p
INNER JOIN transactions AS t ON t.transaction_id = p.transaction_id
INNER JOIN band_cuts    AS c ON c.model_name = p.model_name AND c.split_column = p.split_column;
