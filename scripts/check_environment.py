"""
Check that this computer is ready to run the project.

Run from the project root (ideally with the virtual environment activated):

    python scripts/check_environment.py

It reports, without changing anything:
    * the Python version and whether a virtual environment is active,
    * which required / optional Python packages are installed (and their versions),
    * whether Git, PostgreSQL (psql) and Power BI Desktop are available,
    * whether the dataset file is present.

Exit code 0 = all REQUIRED items are ready, 1 = something required is missing.
Only the standard library is used, so the check works on a brand-new machine.
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src import config  # noqa: E402

# (distribution name on PyPI, why the project needs it)
REQUIRED_PACKAGES = [
    ("numpy", "numerical arrays"),
    ("pandas", "data cleaning & manipulation"),
    ("scipy", "statistics (used by scikit-learn)"),
    ("matplotlib", "charts"),
    ("seaborn", "statistical charts"),
    ("scikit-learn", "models & metrics"),
    ("imbalanced-learn", "SMOTE for class imbalance"),
    ("xgboost", "gradient-boosted trees model"),
    ("joblib", "save / load trained model"),
    ("sqlalchemy", "database connection layer"),
    ("psycopg2-binary", "PostgreSQL driver"),
    ("jupyterlab", "notebooks"),
    ("ipykernel", "notebook kernel"),
    ("nbconvert", "run notebooks from the command line"),
    ("pytest", "unit tests"),
]
OPTIONAL_PACKAGES = [
    ("streamlit", "web app (streamlit run app/streamlit_app.py)"),
    ("shap", "not used (explanations use XGBoost's built-in TreeSHAP)"),
]
MIN_PYTHON = (3, 12)          # the locked numpy/scipy/scikit-learn/xgboost and src/risk_report.py need 3.12


def package_version(dist_name: str) -> str | None:
    try:
        return md.version(dist_name)
    except md.PackageNotFoundError:
        return None


def power_bi_status() -> str:
    """Power BI Desktop is Windows-only; it can come from the Microsoft Store or an .exe installer."""
    if platform.system() != "Windows":
        return "not available on this OS (Power BI Desktop is Windows-only)"
    for folder in (r"C:\Program Files\Microsoft Power BI Desktop",
                   r"C:\Program Files (x86)\Microsoft Power BI Desktop"):
        if Path(folder).exists():
            return f"installed ({folder})"
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-AppxPackage -Name '*PowerBI*' | Select-Object -First 1).Version"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        if out:
            return f"installed (Microsoft Store, version {out})"
    except (OSError, subprocess.SubprocessError):
        pass
    return "NOT found"


def main() -> int:
    missing_required: list[str] = []
    print("=" * 70)
    print("ENVIRONMENT CHECK - Fraud Detection & Financial Risk Analytics")
    print("=" * 70)

    py_ok = sys.version_info >= MIN_PYTHON
    print(f"Python      : {platform.python_version()} ({sys.executable})")
    print(f"              {'[OK]' if py_ok else '[FAIL] need >= 3.12'}")
    if not py_ok:
        missing_required.append("Python >= 3.12")
    in_venv = sys.prefix != sys.base_prefix
    print(f"Virtual env : {'active' if in_venv else 'NOT active (recommended: activate .venv first)'}")

    print("\nRequired Python packages")
    for name, purpose in REQUIRED_PACKAGES:
        version = package_version(name)
        print(f"  {'[OK]  ' if version else '[MISS]'} {name:18} {version or '-':10} {purpose}")
        if not version:
            missing_required.append(name)

    print("\nOptional Python packages")
    for name, purpose in OPTIONAL_PACKAGES:
        version = package_version(name)
        print(f"  {'[OK]  ' if version else '[ -- ]'} {name:18} {version or '-':10} {purpose}")

    print("\nExternal tools")
    git = shutil.which("git")
    print(f"  {'[OK]  ' if git else '[MISS]'} git            {git or 'not on PATH'}")
    if not git:
        missing_required.append("git")
    psql = shutil.which("psql")
    print(f"  {'[OK]  ' if psql else '[ -- ]'} psql           {psql or 'not on PATH (PostgreSQL not installed or not on PATH)'}")
    print(f"  [INFO] Power BI       {power_bi_status()}")

    print("\nDataset")
    if config.RAW_DATA_PATH.exists():
        size_mb = config.RAW_DATA_PATH.stat().st_size / 1e6
        print(f"  [OK]   {config.RAW_DATA_PATH} ({size_mb:,.1f} MB)")
        print("         run  python scripts/download_dataset.py  to verify its contents")
    else:
        print(f"  [MISS] {config.RAW_DATA_PATH}")
        print("         run  python scripts/download_dataset.py  for download options")
        missing_required.append("dataset/creditcard.csv")

    print("\n" + "=" * 70)
    if missing_required:
        print(f"NOT READY - missing {len(missing_required)} required item(s): {', '.join(missing_required)}")
        return 1
    print("READY - all required items are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
