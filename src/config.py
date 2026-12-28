"""
Central configuration for the Fraud Detection & Financial Risk Analytics project.

Why a config file?
    Every script, notebook and test imports paths and constants from here.
    If a folder moves or a setting changes, you edit ONE line instead of
    hunting through twenty files. This is standard practice in real projects.

This module uses only the Python standard library, so it can be imported
even before pandas / scikit-learn are installed (the setup scripts rely on that).
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Folder layout
# ---------------------------------------------------------------------------
# Path(__file__) is this file (src/config.py); .parent is src/, .parent.parent
# is the project root. Using absolute paths makes scripts work no matter which
# folder you run them from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_PATH = DATASET_DIR / "creditcard.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARD_EXPORT_DIR = PROJECT_ROOT / "dashboard" / "exports"
SQL_DIR = PROJECT_ROOT / "sql"

# ---------------------------------------------------------------------------
# Dataset facts (published on the Kaggle page; re-checked by
# scripts/download_dataset.py every time the file is verified)
# ---------------------------------------------------------------------------
KAGGLE_DATASET_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
KAGGLE_DATASET_REF = "mlg-ulb/creditcardfraud"

# Public copy of the same file, hosted by the TensorFlow team for their
# "Classification on imbalanced data" tutorial. Its size (150,828,752 bytes)
# equals the size Kaggle reports for the dataset.
MIRROR_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
MIRROR_MD5 = "e90efcb83d69faf99fcab8b0255024de"  # from the server's x-goog-hash header
EXPECTED_FILE_BYTES = 150_828_752

TARGET_COLUMN = "Class"  # 1 = fraud, 0 = legitimate (ACTUAL historical label)
EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", TARGET_COLUMN]
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD_ROWS = 492

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Every random operation (train/test split, Random Forest, SMOTE, ...) uses
# this seed, so anyone who re-runs the project gets the same numbers.
RANDOM_STATE = 42
