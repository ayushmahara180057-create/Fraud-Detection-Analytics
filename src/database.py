"""
Database layer: create the schema, load the processed data, run the SQL analyses.

    python -m src.database load      # create tables + load data/processed/transactions_clean.csv
    python -m src.database run       # reconcile, then run every query in sql/*.sql -> reports/sql_results.md
    python -m src.database all       # both
    (add --force to 'load'/'all' to reload even if model predictions are stored - they would be deleted)

Which database?
    * If FRAUD_DB_URL is set (environment variable or the git-ignored .env file), that one -
      normally the local PostgreSQL database created by scripts/setup_database.py.
    * Otherwise a local SQLite file, data/processed/fraud_analytics.db (no server needed).
The SQL is written in the subset shared by both, and the tests run every query on each
configured database.

Beginner notes
--------------
* A query file holds many queries. Each starts with header comments:
      -- name: q04_fraud_by_amount_band
      -- question: Which amount ranges are riskiest, and where is the money?
      -- concepts: INNER JOIN, GROUP BY, aggregates, window function
  so the code (and the tests) can run them one by one and the results report can explain them.
* Loading is ATOMIC: schema creation, inserts and checks happen in one database transaction.
  If anything fails, the transaction is rolled back and the previous data is untouched.
* After loading, the database is RECONCILED against the source data: not just row counts and
  totals (those survive values being moved between rows), but a checksum of EVERY column
  weighted by transaction_id (so moving a value to another row changes it), compared exactly
  for whole-number columns (amounts in cents), plus consistency rules between columns.
"""
from __future__ import annotations

import csv
import io
import os
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import URL, create_engine, event, inspect, text
from sqlalchemy.engine import Connection, Engine

from src import config
from src.data_loader import V_COLUMNS, load_processed_data

SQL_DIR = config.SQL_DIR
SCHEMA_PATH = SQL_DIR / "schema.sql"
QUERY_FILES = (SQL_DIR / "fraud_analysis.sql", SQL_DIR / "business_queries.sql")
SQLITE_PATH = config.PROCESSED_DIR / "fraud_analytics.db"
ENV_PATH = config.PROJECT_ROOT / ".env"
RESULTS_DIR = config.REPORTS_DIR / "sql_results"
RESULTS_REPORT = config.REPORTS_DIR / "sql_results.md"

AMOUNT_BANDS = [  # (band_id, label, lower_exclusive, upper_inclusive) - same bands as src/eda.py
    (1, "0 (zero)", None, 0), (2, ">0 to 1", 0, 1), (3, ">1 to 10", 1, 10), (4, ">10 to 50", 10, 50),
    (5, ">50 to 100", 50, 100), (6, ">100 to 500", 100, 500), (7, ">500 to 1,000", 500, 1000),
    (8, ">1,000", 1000, None),
]
NIGHT_HOURS = tuple(range(0, 6))
TRANSACTION_COLUMNS = ["transaction_id", "time_seconds", "elapsed_hour", "amount", "amount_band_id", "actual_fraud",
                       "is_exact_duplicate", "feature_group_id", "is_amount_outlier", "is_zero_amount",
                       "split_random", "split_time"]
FEATURE_COLUMNS = ["transaction_id"] + [c.lower() for c in V_COLUMNS]
BOOLEAN_COLUMNS = ["is_exact_duplicate", "is_amount_outlier", "is_zero_amount"]
SPLIT_VALUES = ("train", "validation", "test", "excluded_duplicate")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------
def read_env_file(path: Path | None = None) -> dict[str, str]:
    """Minimal .env reader (KEY=VALUE lines, # comments). Values are never printed."""
    path = ENV_PATH if path is None else path        # looked up at call time, not import time
    values = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def configured_url() -> str | None:
    """FRAUD_DB_URL from the environment or .env, or None when no server database is configured."""
    return os.environ.get("FRAUD_DB_URL") or read_env_file().get("FRAUD_DB_URL") or None


def database_url(url: str | URL | None = None) -> str | URL:
    """Explicit url > FRAUD_DB_URL environment variable > .env file > local SQLite file."""
    if url:
        return url
    if configured_url():
        return configured_url()
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # URL.create, not a string: the project path contains spaces and '&'
    return URL.create("sqlite", database=SQLITE_PATH.as_posix())


def get_engine(url: str | URL | None = None, **kwargs) -> Engine:
    """SQLAlchemy engine.

    For SQLite two things are switched on: foreign keys (SQLite ignores them by default), and
    real transactions for CREATE/DROP statements. Python's sqlite3 driver would otherwise commit
    DDL immediately, so a failed load could not be rolled back. This is SQLAlchemy's documented
    recipe: let SQLAlchemy emit BEGIN itself.
    """
    engine = create_engine(database_url(url), **kwargs)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _on_connect(dbapi_connection, _record):
            dbapi_connection.isolation_level = None          # stop the driver's own BEGIN handling
            dbapi_connection.execute("PRAGMA foreign_keys = ON")

        @event.listens_for(engine, "begin")
        def _on_begin(conn):
            conn.exec_driver_sql("BEGIN")
    return engine


def describe(engine: Engine) -> str:
    """Human-readable database description WITHOUT the password."""
    return engine.url.render_as_string(hide_password=True)


# ---------------------------------------------------------------------------
# SQL files
# ---------------------------------------------------------------------------
def split_statements(sql: str) -> list[str]:
    """Split a script into statements on ';' at the end of a line. Comment lines are removed first,
    so a ';' inside a comment cannot break a statement."""
    lines = [line for line in sql.splitlines() if not line.strip().startswith("--")]
    statements, current = [], []
    for line in lines:
        current.append(line)
        if line.rstrip().endswith(";"):
            statement = "\n".join(current).strip().rstrip(";").strip()
            if statement:
                statements.append(statement)
            current = []
    tail = "\n".join(current).strip()
    if tail:
        statements.append(tail)
    return statements


@dataclass(frozen=True)
class NamedQuery:
    name: str
    question: str
    concepts: str
    sql: str
    source: str


_HEADER = re.compile(r"^--\s*(name|question|concepts):\s*(.*)$")


def load_queries(paths=QUERY_FILES) -> list[NamedQuery]:
    """Parse '-- name:' blocks. Each query runs from its header to the next '-- name:' header."""
    queries: list[NamedQuery] = []
    for path in paths:
        meta: dict[str, str] = {}
        body: list[str] = []

        def flush():
            if meta.get("name"):
                while body and (not body[-1].strip() or body[-1].strip().startswith("--")):
                    body.pop()                         # drop trailing blank / comment lines
                sql = "\n".join(body).strip().rstrip(";").strip()
                if not sql:
                    raise ValueError(f"Query '{meta['name']}' in {Path(path).name} has no SQL.")
                queries.append(NamedQuery(meta["name"], meta.get("question", ""), meta.get("concepts", ""),
                                          sql, Path(path).name))

        for line in Path(path).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            match = _HEADER.match(stripped)
            if match and match.group(1) == "name":
                flush()
                meta, body = {"name": match.group(2).strip()}, []
            elif not meta.get("name"):
                continue                               # file preamble before the first query
            elif not body:
                if match:
                    meta[match.group(1)] = match.group(2).strip()
                elif stripped and not stripped.startswith("--"):
                    body.append(line)                  # first line of SQL
            else:
                body.append(line)                      # SQL, including comments inside the query
        flush()
    names = [q.name for q in queries]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"Duplicate query names: {sorted(duplicates)}")
    return queries


# ---------------------------------------------------------------------------
# Schema + loading
# ---------------------------------------------------------------------------
def create_schema(conn: Connection, schema_path: Path = SCHEMA_PATH) -> None:
    """(Re)create every table and view on an open connection (inside the caller's transaction)."""
    for statement in split_statements(Path(schema_path).read_text(encoding="utf-8")):
        conn.exec_driver_sql(statement)


def dimension_frames() -> dict[str, pd.DataFrame]:
    hours = pd.DataFrame({"elapsed_hour": range(48)})
    hours["day_number"] = np.where(hours["elapsed_hour"] >= 24, 2, 1)
    hours["hour_of_day_assumed"] = hours["elapsed_hour"] % 24
    hours["is_assumed_night"] = hours["hour_of_day_assumed"].isin(NIGHT_HOURS)
    bands = pd.DataFrame(AMOUNT_BANDS, columns=["band_id", "band_label", "lower_exclusive", "upper_inclusive"])
    return {"dim_hour": hours, "dim_amount_band": bands}


def band_id_for(amount: pd.Series) -> pd.Series:
    """Band id for each amount, using the same right-closed edges as dim_amount_band."""
    if (amount < 0).any():
        raise ValueError("Negative amounts cannot be banded.")
    edges = [-np.inf, 0, 1, 10, 50, 100, 500, 1000, np.inf]
    return pd.cut(amount, bins=edges, labels=[b[0] for b in AMOUNT_BANDS], right=True).astype(int)


def table_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Turn the processed DataFrame into one DataFrame per table."""
    tx = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype("int64"),
        "time_seconds": df["Time"].round().astype("int64"),
        "elapsed_hour": (df["Time"].round().astype("int64") // 3600),
        "amount": df["Amount"].round(2),
        "amount_band_id": band_id_for(df["Amount"]),
        "actual_fraud": df[config.TARGET_COLUMN].astype("int64"),
        "is_exact_duplicate": df["is_exact_duplicate"].astype(bool),
        "feature_group_id": df["feature_group_id"].astype("int64"),
        "is_amount_outlier": df["is_amount_outlier"].astype(bool),
        "is_zero_amount": df["is_zero_amount"].astype(bool),
        "split_random": df["split"].astype(str),
        "split_time": df["time_split"].astype(str),
    })[TRANSACTION_COLUMNS]
    features = df[["transaction_id", *V_COLUMNS]].rename(columns={c: c.lower() for c in V_COLUMNS})[FEATURE_COLUMNS]
    return {**dimension_frames(), "transactions": tx.reset_index(drop=True), "transaction_features": features.reset_index(drop=True)}


def _copy_into_postgres(conn: Connection, table: str, frame: pd.DataFrame) -> None:
    """Fast bulk load for PostgreSQL: COPY ... FROM STDIN (CSV), inside the caller's transaction."""
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, header=False, na_rep="", quoting=csv.QUOTE_MINIMAL, float_format="%.17g")
    buffer.seek(0)
    columns = ", ".join(frame.columns)
    raw = conn.connection.dbapi_connection
    with raw.cursor() as cursor:
        cursor.copy_expert(f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT csv, NULL '')", buffer)


def insert_frame(conn: Connection, table: str, frame: pd.DataFrame) -> None:
    """Append a DataFrame to a table: COPY on PostgreSQL, batched INSERTs elsewhere."""
    if conn.dialect.name == "postgresql":
        _copy_into_postgres(conn, table, frame)
    else:
        frame.to_sql(table, conn, if_exists="append", index=False, chunksize=20_000)


class PredictionsWouldBeLost(RuntimeError):
    """Reloading would delete stored model predictions."""


def stored_predictions(conn: Connection) -> int:
    if not inspect(conn).has_table("model_predictions"):
        return 0
    return int(conn.execute(text("SELECT COUNT(*) FROM model_predictions")).scalar_one())


def load_dataframe(engine: Engine, df: pd.DataFrame, force: bool = False) -> dict:
    """Recreate the schema, load every table and reconcile - all in ONE transaction.

    If loading or reconciliation fails, everything is rolled back and the previous data stays.
    Reloading deletes model_predictions (its rows reference transactions), so it is refused
    when predictions are stored, unless force=True.
    """
    frames = table_frames(df)
    with engine.begin() as conn:
        n_predictions = stored_predictions(conn)
        if n_predictions and not force:
            raise PredictionsWouldBeLost(
                f"model_predictions holds {n_predictions:,} rows that a reload would delete. "
                "Re-run with --force (python -m src.database load --force) if that is intended.")
        create_schema(conn)
        for table in ("dim_hour", "dim_amount_band", "transactions", "transaction_features"):
            insert_frame(conn, table, frames[table])
        return reconcile(conn, df)        # raises -> the with-block rolls everything back


class ReconciliationError(RuntimeError):
    """The database does not match the source data it was loaded from."""


FLOAT_CHECK_SUFFIXES = ("_sq", "_id")   # checks on the PCA features (doubles): compared with a tiny relative tolerance


def _is_float_check(key: str) -> bool:
    return key.startswith("v") and key.endswith(FLOAT_CHECK_SUFFIXES)


def _expected_checks(df: pd.DataFrame) -> dict[str, int | float]:
    """The same checksums as _actual_checks, computed in pandas DIRECTLY from the processed data's own
    columns - deliberately not via table_frames(), so a mistake in that mapping cannot hide itself.
    Every column gets a sum weighted by transaction_id; whole-number checks are exact integers."""
    ids = df["transaction_id"].astype("int64")
    cents = (df["Amount"] * 100).round().astype("int64")
    fraud = df[config.TARGET_COLUMN] == 1
    time = df["Time"].round().astype("int64")
    hour, band = time // 3600, band_id_for(df["Amount"]).astype("int64")
    group = df["feature_group_id"].astype("int64")
    checks: dict[str, int | float] = {
        "rows": len(df), "frauds": int(fraud.sum()), "fraud_id_sum": int(ids[fraud].sum()),
        "amount_cents": int(cents.sum()), "fraud_amount_cents": int(cents[fraud].sum()),
        "amount_cents_id": int((cents * ids).sum()), "time_id": int((time * ids).sum()),
        "hour_id": int((hour * ids).sum()), "band_id": int((band * ids).sum()), "group_id": int((group * ids).sum()),
        "feature_rows": len(df), "feature_id_sum": int(ids.sum()), "hours": 48, "bands": len(AMOUNT_BANDS),
        "rows_outside_their_band": 0, "hour_not_from_time": 0, "zero_flag_mismatch": 0,
    }
    for col in BOOLEAN_COLUMNS:
        flag = df[col].astype(bool)
        checks[f"{col}_true"] = int(flag.sum())
        checks[f"{col}_id"] = int(ids[flag].sum())
    for split_col, source in (("split_random", "split"), ("split_time", "time_split")):
        for value in SPLIT_VALUES:
            mask = df[source] == value
            checks[f"{split_col}_{value}"] = int(mask.sum())
            checks[f"{split_col}_{value}_id"] = int(ids[mask].sum())
    for col in V_COLUMNS:
        checks[f"{col.lower()}_sq"] = float((df[col] ** 2).sum())
        checks[f"{col.lower()}_id"] = float((df[col] * ids).sum())
    return checks


def _actual_checks(conn: Connection) -> dict[str, int | float]:
    """Row-tied checksums and consistency counts computed by the database itself."""
    cents = "CAST(ROUND(amount * 100) AS BIGINT)"
    columns = [
        ("rows", "COUNT(*)"), ("frauds", "SUM(actual_fraud)"),
        ("fraud_id_sum", "SUM(CASE WHEN actual_fraud = 1 THEN transaction_id ELSE 0 END)"),
        ("amount_cents", f"SUM({cents})"), ("fraud_amount_cents", f"SUM(CASE WHEN actual_fraud = 1 THEN {cents} ELSE 0 END)"),
        ("amount_cents_id", f"SUM({cents} * transaction_id)"), ("time_id", "SUM(CAST(time_seconds AS BIGINT) * transaction_id)"),
        ("hour_id", "SUM(elapsed_hour * transaction_id)"), ("band_id", "SUM(amount_band_id * transaction_id)"),
        ("group_id", "SUM(CAST(feature_group_id AS BIGINT) * transaction_id)"),
    ]
    for c in BOOLEAN_COLUMNS:
        columns += [(f"{c}_true", f"SUM(CASE WHEN {c} THEN 1 ELSE 0 END)"),
                    (f"{c}_id", f"SUM(CASE WHEN {c} THEN transaction_id ELSE 0 END)")]
    for col in ("split_random", "split_time"):
        for v in SPLIT_VALUES:
            columns += [(f"{col}_{v}", f"SUM(CASE WHEN {col} = '{v}' THEN 1 ELSE 0 END)"),
                        (f"{col}_{v}_id", f"SUM(CASE WHEN {col} = '{v}' THEN transaction_id ELSE 0 END)")]
    row = conn.execute(text("SELECT " + ", ".join(expr for _, expr in columns) + " FROM transactions")).one()
    checks: dict[str, int | float] = {key: int(value or 0) for (key, _), value in zip(columns, row)}

    feature_sums = ", ".join(f"SUM({c} * {c}), SUM({c} * transaction_id)" for c in FEATURE_COLUMNS[1:])
    frow = conn.execute(text(f"SELECT COUNT(*), SUM(transaction_id), {feature_sums} FROM transaction_features")).one()
    checks["feature_rows"], checks["feature_id_sum"] = int(frow[0]), int(frow[1] or 0)
    for i, col in enumerate(FEATURE_COLUMNS[1:]):
        checks[f"{col}_sq"], checks[f"{col}_id"] = float(frow[2 + 2 * i]), float(frow[3 + 2 * i])

    checks["hours"] = int(conn.execute(text("SELECT COUNT(*) FROM dim_hour")).scalar_one())
    checks["bands"] = int(conn.execute(text("SELECT COUNT(*) FROM dim_amount_band")).scalar_one())
    checks["rows_outside_their_band"] = int(conn.execute(text(
        "SELECT COUNT(*) FROM transactions AS t INNER JOIN dim_amount_band AS b ON b.band_id = t.amount_band_id "
        "WHERE (b.lower_exclusive IS NOT NULL AND t.amount <= b.lower_exclusive) "
        "   OR (b.upper_inclusive IS NOT NULL AND t.amount > b.upper_inclusive)")).scalar_one())
    checks["hour_not_from_time"] = int(conn.execute(text(
        "SELECT COUNT(*) FROM transactions WHERE elapsed_hour <> time_seconds / 3600")).scalar_one())
    checks["zero_flag_mismatch"] = int(conn.execute(text(
        "SELECT COUNT(*) FROM transactions WHERE (amount = 0 AND NOT is_zero_amount) "
        "OR (amount <> 0 AND is_zero_amount)")).scalar_one())
    return checks


def reconcile(conn_or_engine, df: pd.DataFrame) -> dict:
    """Compare the loaded tables with the source data. Raise ReconciliationError listing every mismatch.

    Totals alone are not enough: moving a fraud label to another row keeps the fraud COUNT
    and the AMOUNT total unchanged. So every column gets a checksum weighted by transaction_id,
    whole-number checks (counts, ids, hours, bands, amounts in cents) must match EXACTLY, the
    PCA features are compared through sums of squares and id-weighted sums (tiny relative
    tolerance for floating point), and consistency rules between columns must find 0 rows.
    """
    if isinstance(conn_or_engine, Engine):
        with conn_or_engine.connect() as conn:
            return reconcile(conn, df)
    expected, actual = _expected_checks(df), _actual_checks(conn_or_engine)
    problems = []
    for key, exp in expected.items():
        got = actual.get(key)
        ok = got is not None and (np.isclose(got, exp, rtol=1e-9, atol=1e-6) if _is_float_check(key) else got == exp)
        if not ok:
            problems.append(f"{key}: database {got} vs source {exp}")
    if problems:
        raise ReconciliationError(f"Load does not match the source data ({len(problems)} checks failed): "
                                  + "; ".join(problems[:8]) + (" ..." if len(problems) > 8 else ""))
    return {"expected": expected, "actual": actual, "status": "reconciled", "checks": len(expected)}


# ---------------------------------------------------------------------------
# Running queries
# ---------------------------------------------------------------------------
def _numeric_from_decimal(series: pd.Series) -> pd.Series:
    """PostgreSQL returns NUMERIC (and SUM over bigint) as Decimal. Whole numbers -> Int64, others -> float."""
    values = [v for v in series if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if values and all(isinstance(v, Decimal) and v == v.to_integral_value() for v in values) \
            and not any(isinstance(v, Decimal) and v.as_tuple().exponent < 0 for v in values):
        return pd.to_numeric(series).astype("Int64")
    return pd.to_numeric(series)


def run_query(engine: Engine, sql: str) -> pd.DataFrame:
    """Run one SELECT and return a DataFrame. Decimal columns become numbers."""
    with engine.connect() as conn:
        # coerce_float=False: keep PostgreSQL Decimals as Decimals here, so whole numbers become integers below
        result = pd.read_sql_query(text(sql), conn, coerce_float=False)
    for col in result.columns:
        if result[col].dtype == object and len(result) and result[col].map(lambda v: isinstance(v, Decimal)).any():
            result[col] = _numeric_from_decimal(result[col])
    return result


def run_all(engine: Engine, queries: list[NamedQuery] | None = None) -> dict[str, pd.DataFrame]:
    return {q.name: run_query(engine, q.sql) for q in (queries or load_queries())}


def _format_value(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        text_ = f"{v:,.4f}".rstrip("0").rstrip(".")        # never more rounding than the query itself did
        return "0" if text_ in ("-0", "") else text_
    return str(v)


def _markdown_table(frame: pd.DataFrame, max_rows: int = 50) -> str:
    shown = frame.head(max_rows)
    lines = ["| " + " | ".join(map(str, shown.columns)) + " |", "|" + "---|" * len(shown.columns)]
    lines += ["| " + " | ".join(_format_value(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    if len(frame) > max_rows:
        lines.append(f"\n*... {len(frame) - max_rows:,} more rows in the CSV file.*")
    return "\n".join(lines)


REPORT_NOTES = (
    "`actual_fraud` is the historical label. No result here is a model prediction.",
    "Rates and lifts are point estimates. Their uncertainty (fraud arrives in bursts) is assessed with "
    "hour-level bootstrap intervals in `reports/eda_findings.md`.",
    "There is no customer-level analysis: the dataset has no customer, card, merchant or location "
    "identifiers, and inventing them would fabricate results.",
)


def write_results(engine: Engine, results: dict[str, pd.DataFrame], queries: list[NamedQuery],
                  results_dir: Path | None = None, report_path: Path | None = None) -> None:
    """Save each result as CSV and write a Markdown report (question, concepts, SQL, result).
    Default paths are looked up at call time (so tests can redirect them)."""
    results_dir = RESULTS_DIR if results_dir is None else results_dir
    report_path = RESULTS_REPORT if report_path is None else report_path
    results_dir.mkdir(parents=True, exist_ok=True)
    notes = "\n".join(f"- {n}" for n in REPORT_NOTES)
    parts = [f"# SQL Analysis Results\n\n*Generated by `python -m src.database run` on **{engine.dialect.name}**. "
             "Every table below is the actual output of the query above it (up to 50 rows are shown; CSV copies "
             f"with all rows are in `reports/sql_results/`).*\n\n{notes}"]
    for q in queries:
        frame = results[q.name]
        frame.to_csv(results_dir / f"{q.name}.csv", index=False)
        parts.append(f"## {q.name}\n\n**Question:** {q.question}  \n**SQL concepts:** {q.concepts}  \n"
                     f"**Source:** `sql/{q.source}` · **Rows returned:** {len(frame):,}\n\n"
                     f"<details><summary>SQL</summary>\n\n```sql\n{q.sql}\n```\n</details>\n\n{_markdown_table(frame)}")
    report_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    command = next((a for a in args if not a.startswith("--")), "all")
    force = "--force" in args
    if command not in ("load", "run", "all"):
        raise SystemExit("usage: python -m src.database [load|run|all] [--force]")
    engine = get_engine()
    print(f"Database: {describe(engine)}")
    df = load_processed_data()
    if command in ("load", "all"):
        check = load_dataframe(engine, df, force=force)
        actual = check["actual"]
        print(f"Loaded and reconciled ({check['checks']} checks): {actual['rows']:,} transactions, "
              f"{actual['frauds']} frauds, amount {actual['amount_cents'] / 100:,.2f}")
    if command in ("run", "all"):
        if command == "run":
            check = reconcile(engine, df)       # never publish results from a database that drifted
            print(f"Database reconciled with the processed data ({check['checks']} checks).")
        queries = load_queries()
        results = run_all(engine, queries)
        write_results(engine, results, queries)
        print(f"Ran {len(queries)} queries -> {RESULTS_REPORT}")


if __name__ == "__main__":
    main()
