"""
Download and/or verify the Credit Card Fraud Detection dataset (mlg-ulb, Kaggle).

Run from the project root:

    python scripts/download_dataset.py             # verify dataset/creditcard.csv (or explain how to get it)
    python scripts/download_dataset.py --download  # download the public copy, then verify it
    python scripts/download_dataset.py --download --force   # re-download over an existing file

What "verify" means (so you never analyse a broken or wrong file):
    1. The file exists.
    2. Its header is exactly: Time, V1..V28, Amount, Class.
    3. Every row has 31 values and every value is a finite number (no text, blank, nan or inf).
    4. Class only contains 0 or 1.
    5. Row count = 284,807 and fraud count = 492 (the numbers Kaggle publishes).
    6. Size and MD5 checksum are compared with the published copy (information only:
       a manual Kaggle download can differ in line endings and still be valid).

Only the Python standard library is used, so this works before pandas is installed.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

# Make "from src import config" work no matter which folder the script is run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src import config  # noqa: E402  (import after sys.path change is intentional)

CHUNK_SIZE = 1024 * 1024  # read/write 1 MiB at a time so memory use stays small


def md5_of_file(path: Path) -> str:
    """Return the MD5 checksum of a file as a hex string (reads it in chunks)."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _server_md5(headers) -> str | None:
    """Google Cloud Storage sends 'x-goog-hash: md5=<base64>'. Convert it to hex."""
    for value in headers.get_all("x-goog-hash") or []:
        for part in value.split(","):
            part = part.strip()
            if part.startswith("md5="):
                return base64.b64decode(part[4:]).hex()
    return None


def download(dest: Path, force: bool = False) -> bool:
    """Stream the public copy of the dataset to `dest`, checking size and MD5.

    The file is first written to '<dest>.part' and only renamed to the final
    name after the checks pass, so an interrupted download never leaves a
    half-written creditcard.csv behind.
    """
    if dest.exists() and not force:
        print(f"[SKIP] {dest} already exists. Use --force to download again.")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"Downloading {config.MIRROR_URL}")
    print(f"        to {dest}")

    digest = hashlib.md5()
    written = 0
    started = time.time()
    try:
        with urllib.request.urlopen(config.MIRROR_URL, timeout=60) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            expected_md5 = _server_md5(resp.headers) or config.MIRROR_MD5
            next_report = 0.1
            for chunk in iter(lambda: resp.read(CHUNK_SIZE), b""):
                out.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if total and written / total >= next_report:
                    print(f"  {written / total:5.0%}  ({written / 1e6:,.1f} MB)")
                    next_report += 0.1
    except Exception as exc:  # network errors, disk full, ...
        part.unlink(missing_ok=True)
        print(f"[FAIL] Download failed: {exc}")
        return False

    actual_md5 = digest.hexdigest()
    print(f"Downloaded {written:,} bytes in {time.time() - started:.0f}s")
    if total and written != total:
        part.unlink(missing_ok=True)
        print(f"[FAIL] Size mismatch: got {written:,} bytes, server announced {total:,}.")
        return False
    if actual_md5 != expected_md5:
        part.unlink(missing_ok=True)
        print(f"[FAIL] MD5 mismatch: got {actual_md5}, expected {expected_md5}. File deleted.")
        return False

    os.replace(part, dest)
    print(f"[OK] MD5 {actual_md5} matches the server checksum.")
    return True


def verify(path: Path) -> bool:
    """Check that `path` is the genuine, complete dataset. Returns True if it passes."""
    if not path.exists():
        print(f"[MISSING] {path} not found.")
        return False

    ok = True
    size = path.stat().st_size
    print(f"File: {path}")
    print(f"Size: {size:,} bytes (published copy: {config.EXPECTED_FILE_BYTES:,})")

    file_md5 = md5_of_file(path)
    if file_md5 == config.MIRROR_MD5:
        print(f"[OK]   MD5 {file_md5} - byte-identical to the published copy")
    else:
        print(f"[INFO] MD5 {file_md5} differs from the published copy "
              "(fine if it came from Kaggle with different line endings; content checks below decide)")

    rows = frauds = bad_width = non_numeric = bad_class = 0
    # utf-8-sig also accepts a file saved with a byte-order mark (e.g. Excel "CSV UTF-8").
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if header != config.EXPECTED_COLUMNS:
            print(f"[FAIL] Unexpected header: {header[:5]}... ({len(header)} columns)")
            return False
        print(f"[OK]   Header has the expected {len(header)} columns (Time, V1..V28, Amount, Class)")

        n_cols = len(header)
        for row in reader:
            rows += 1
            if len(row) != n_cols:
                bad_width += 1
                continue
            for value in row:
                try:
                    if not math.isfinite(float(value)):   # "nan" and "inf" parse as floats
                        non_numeric += 1
                except ValueError:
                    non_numeric += 1
            label = row[-1].strip()
            if label == "1":
                frauds += 1
            elif label != "0":
                bad_class += 1

    def check(condition: bool, message: str) -> None:
        nonlocal ok
        print(("[OK]   " if condition else "[FAIL] ") + message)
        ok = ok and condition

    check(bad_width == 0, f"Rows with wrong number of values: {bad_width}")
    check(non_numeric == 0, f"Non-numeric, empty, nan or inf cells: {non_numeric}")
    check(bad_class == 0, f"Class values other than 0/1: {bad_class}")
    check(rows == config.EXPECTED_ROWS, f"Rows: {rows:,} (expected {config.EXPECTED_ROWS:,})")
    check(frauds == config.EXPECTED_FRAUD_ROWS,
          f"Fraud rows (Class=1): {frauds:,} (expected {config.EXPECTED_FRAUD_ROWS:,})")
    if rows:
        print(f"       Fraud share: {frauds / rows:.4%} (Kaggle states 0.172%)")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="download the public copy before verifying")
    parser.add_argument("--force", action="store_true", help="with --download: replace an existing file")
    args = parser.parse_args()

    dest = config.RAW_DATA_PATH
    if args.download and not download(dest, force=args.force):
        return 1

    if not dest.exists():
        print(f"[MISSING] {dest} not found.\n")
        print("Get the dataset in ONE of these ways:")
        print("  A) Automatic : python scripts/download_dataset.py --download   (~151 MB, public copy)")
        print(f"  B) Manual    : sign in at {config.KAGGLE_DATASET_URL}, click Download,")
        print(f"                 unzip it and put creditcard.csv in {config.DATASET_DIR}")
        print("  Then run this script again to verify the file.")
        return 2

    print("\nVerifying dataset ...")
    passed = verify(dest)
    print("\nRESULT:", "PASSED - dataset is ready for analysis." if passed else "FAILED - do not analyse this file.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
