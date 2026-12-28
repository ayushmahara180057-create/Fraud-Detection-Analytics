"""
Unit tests for scripts/download_dataset.py (the dataset verifier).

These tests build tiny hand-made CSV files in a temporary folder. They are NOT
the real dataset; they only prove that the verifier accepts good structure and
rejects broken files, so a corrupted or wrong download can never slip into the
analysis unnoticed.

Run from the project root:   python -m pytest -q
"""
import hashlib
import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# scripts/ is not a Python package, so load the module directly from its file.
_spec = importlib.util.spec_from_file_location("download_dataset", PROJECT_ROOT / "scripts" / "download_dataset.py")
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)

HEADER = ",".join(f'"{c}"' for c in dl.config.EXPECTED_COLUMNS)


def make_row(label="0", amount="9.99"):
    """One CSV line in the dataset's format: Time, V1..V28, Amount, Class."""
    return ",".join(["0"] + ["0.1"] * 28 + [amount, f'"{label}"'])


def write_csv(folder: Path, lines) -> Path:
    path = folder / "sample.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_expected_columns_are_time_v1_to_v28_amount_class():
    cols = dl.config.EXPECTED_COLUMNS
    assert len(cols) == 31
    assert cols[0] == "Time" and cols[-2:] == ["Amount", "Class"]
    assert cols[1:29] == [f"V{i}" for i in range(1, 29)]


def test_well_formed_but_small_file_fails_on_counts(tmp_path, capsys):
    path = write_csv(tmp_path, [HEADER, make_row("0"), make_row("1"), make_row("0")])
    assert dl.verify(path) is False
    out = capsys.readouterr().out
    assert "[OK]   Header" in out
    assert "[FAIL] Rows: 3" in out
    assert "[FAIL] Fraud rows (Class=1): 1" in out


def test_wrong_header_is_rejected(tmp_path, capsys):
    path = write_csv(tmp_path, ["a,b,c", "1,2,3"])
    assert dl.verify(path) is False
    assert "Unexpected header" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad_line, expected_message",
    [
        (make_row("0", amount="abc"), "Non-numeric, empty, nan or inf cells: 1"),
        (make_row("0", amount=""), "Non-numeric, empty, nan or inf cells: 1"),
        (make_row("0", amount="nan"), "Non-numeric, empty, nan or inf cells: 1"),
        (make_row("0", amount="inf"), "Non-numeric, empty, nan or inf cells: 1"),
        (make_row("2"), "Class values other than 0/1: 1"),
        ("1,2,3", "Rows with wrong number of values: 1"),
    ],
)
def test_bad_rows_are_counted(tmp_path, capsys, bad_line, expected_message):
    path = write_csv(tmp_path, [HEADER, make_row("0"), bad_line])
    assert dl.verify(path) is False
    assert expected_message in capsys.readouterr().out


def test_missing_file_is_reported(tmp_path):
    assert dl.verify(tmp_path / "does_not_exist.csv") is False


def test_md5_helper_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    data = b"fraud-analytics" * 100_000  # ~1.5 MB, spans several read chunks
    path.write_bytes(data)
    assert dl.md5_of_file(path) == hashlib.md5(data).hexdigest()


def test_file_saved_with_byte_order_mark_is_accepted(tmp_path, capsys):
    """Excel's "CSV UTF-8" adds an invisible BOM before the header; pandas accepts it, so must we."""
    path = tmp_path / "bom.csv"
    path.write_text("\n".join([HEADER, make_row("0")]) + "\n", encoding="utf-8-sig")
    dl.verify(path)
    assert "[OK]   Header" in capsys.readouterr().out
