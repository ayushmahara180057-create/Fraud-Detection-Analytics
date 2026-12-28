"""
One-time PostgreSQL setup for this project. Run it YOURSELF in a terminal, after installing PostgreSQL:

    python scripts/setup_database.py

What it does
------------
1. Asks for the password of the PostgreSQL superuser 'postgres' (the one you chose in the installer).
   It is typed into a hidden prompt, used once to connect, and never stored, logged or printed.
2. Creates (or resets) a separate login role for the project, 'fraud_analyst', with a long random
   password generated here, and a database 'fraud_analytics' owned by that role.
   Why a separate role? The project should not run as the all-powerful superuser.
3. Writes FRAUD_DB_URL=... to the project's .env file (listed in .gitignore, so it is never committed).
   src/database.py reads it from there. The password is not shown on screen.

Options: --host (default localhost), --port (default 5432), --admin-user (default postgres).
"""
from __future__ import annotations

import argparse
import getpass
import secrets
import sys
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
ROLE, DATABASE = "fraud_analyst", "fraud_analytics"


def write_env_value(key: str, value: str, path: Path = ENV_PATH) -> None:
    """Set KEY=value in .env, keeping any other lines."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [line for line in lines if not line.strip().startswith(f"{key}=")]
    lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", default=5432, type=int)
    parser.add_argument("--admin-user", default="postgres")
    args = parser.parse_args()

    try:
        import psycopg2
        from psycopg2 import sql
        from psycopg2.extensions import encrypt_password
    except ImportError:
        print("psycopg2 is missing. Run:  python -m pip install -r requirements-lock.txt")
        return 1

    admin_password = getpass.getpass(f"Password of PostgreSQL user '{args.admin_user}' (hidden as you type): ")
    try:
        conn = psycopg2.connect(host=args.host, port=args.port, user=args.admin_user,
                                password=admin_password, dbname="postgres", connect_timeout=10)
    except psycopg2.OperationalError as exc:
        print(f"Could not connect to PostgreSQL at {args.host}:{args.port} as '{args.admin_user}'.")
        print("Check that the PostgreSQL service is running and the password is right.")
        print(f"Details: {str(exc).strip().splitlines()[0]}")
        return 1
    finally:
        del admin_password

    conn.autocommit = True                     # CREATE DATABASE cannot run inside a transaction
    app_password = secrets.token_urlsafe(24)   # random, never printed
    # Send only a SCRAM verifier (a salted hash), never the password itself: a plain
    # 'PASSWORD ...' statement can end up in the server log, e.g. if the statement fails.
    verifier = encrypt_password(app_password, ROLE, conn, "scram-sha-256")
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (ROLE,))
        verb = "ALTER" if cur.fetchone() else "CREATE"
        cur.execute(sql.SQL(verb + " ROLE {} WITH LOGIN PASSWORD %s").format(sql.Identifier(ROLE)), (verifier,))
        print(f"{'Updated' if verb == 'ALTER' else 'Created'} login role '{ROLE}'.")

        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DATABASE,))
        if cur.fetchone():
            cur.execute(sql.SQL("ALTER DATABASE {} OWNER TO {}").format(sql.Identifier(DATABASE), sql.Identifier(ROLE)))
            print(f"Database '{DATABASE}' already exists - owner set to '{ROLE}'.")
        else:
            cur.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(DATABASE), sql.Identifier(ROLE)))
            print(f"Created database '{DATABASE}'.")
    conn.close()

    url = f"postgresql+psycopg2://{ROLE}:{quote(app_password, safe='')}@{args.host}:{args.port}/{DATABASE}"
    write_env_value("FRAUD_DB_URL", url)
    print(f"Saved the connection string to {ENV_PATH.name} (git-ignored; password not shown).")

    # Prove the new role works, without printing anything secret.
    import psycopg2 as pg
    with pg.connect(host=args.host, port=args.port, user=ROLE, password=app_password, dbname=DATABASE) as check:
        with check.cursor() as cur:
            cur.execute("SELECT current_user, current_database(), version()")
            user, database, version = cur.fetchone()
    print(f"Connection test OK: user={user}, database={database}, {version.split(',')[0]}")
    print("Next: python -m src.database all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
