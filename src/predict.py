"""
Phase 8: score transactions from the command line with the saved model (Phase 5) and the risk bands (Phase 6).

    python -m src.predict --input new_transactions.csv --output scored.csv
    python -m src.predict --demo                 # a few test-window rows, scored, next to their historical label

Beginner note
-------------
The input is a CSV with the model's columns (V1..V28 and Amount; transaction_id and Time are optional and used if
present). Each row gets:

* risk_score        - a RANKING score: higher = more suspicious. It is not calibrated, so it is not "the probability
                      of fraud" and is never added up or multiplied by an amount.
* predicted_fraud   - 1 = ALERT, sent for manual review. A prediction, not confirmed fraud.
* risk_band         - High, Medium (watch list) or Low, using the cut-offs chosen on VALIDATION rows in Phase 6
                      (data/processed/risk_thresholds.csv). At the model's own threshold High = alerted and Low = not
                      alerted (which is not the same as safe). A custom --threshold moves the alerts only; the bands
                      stay where validation put them.
* in_training_period (only with Time) - True if the row falls in the period the model was trained on; its score is
                      then not an honest out-of-sample score.

A Class column (the actual label), if the input has one, is never used for scoring. In --demo it is shown in a
separate column, for evaluation only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data_loader
from src import fraud_detection as fd
from src import risk_analysis as ra

SPLIT_COLUMN = "split_time"        # the deployed model was chosen and banded on the chronological split


def load_band_cut_offs(bundle: dict, path: str | Path = ra.THRESHOLDS_PATH) -> tuple[float, float]:
    """(high, medium) score cut-offs of the saved model's risk bands, chosen on validation in Phase 6.

    Refuses cut-offs that do not belong to this model: the High cut-off IS the model's decision threshold (Phase 6
    contract), so a mismatch means the files come from different runs."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run  python -m src.risk_analysis  first.")
    t = pd.read_csv(path)
    bands = t[(t["model_name"] == bundle["model_name"]) & (t["split_column"] == SPLIT_COLUMN) & (t["kind"] == "band")]
    if len(bands) != 2:
        raise ValueError(f"Expected 2 band cut-offs for {bundle['model_name']} in {path.name}, found {len(bands)}.")
    bands = bands.sort_values("budget_per_1000")
    high, medium = float(bands["cut_off"].iloc[0]), float(bands["cut_off"].iloc[1])
    if not np.isclose(high, float(bundle["threshold"]), rtol=0, atol=1e-12):
        raise ValueError(f"The High-band cut-off in {path.name} ({high}) is not the saved model's decision threshold "
                         f"({bundle['threshold']}): the model and the risk files come from different runs. "
                         "Re-run  python -m src.risk_analysis .")
    return high, medium


def score(transactions: pd.DataFrame, bundle: dict | None = None, threshold: float | None = None,
          thresholds_path: str | Path = ra.THRESHOLDS_PATH) -> pd.DataFrame:
    """predict_transactions (Phase 5) plus the Phase 6 risk band. A custom threshold changes predicted_fraud only;
    the bands always use the validation cut-offs."""
    bundle = bundle if bundle is not None else fd.load_model()
    high, medium = load_band_cut_offs(bundle, thresholds_path)
    out = fd.predict_transactions(transactions, bundle, threshold=threshold)
    out.insert(out.columns.get_loc("predicted_fraud") + 1, "risk_band",
               ra.assign_bands(out["risk_score"].to_numpy(), high, medium) if len(out) else np.array([], dtype=object))
    return out


def score_file(input_path: str | Path, output_path: str | Path, threshold: float | None = None,
               thresholds_path: str | Path = ra.THRESHOLDS_PATH) -> pd.DataFrame:
    """Read a CSV, score every row, write the result as CSV (one output row per input row, same order)."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve() or (
            input_path.exists() and output_path.exists() and output_path.samefile(input_path)):   # also a link to it
        raise ValueError("The output file must not be the input file.")
    transactions = pd.read_csv(input_path)
    out = score(transactions, threshold=threshold, thresholds_path=thresholds_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def demo_rows(df: pd.DataFrame, rows: int = 8, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """An ILLUSTRATION, not a performance estimate: rows from the test window (no duplicate copies), half labelled
    fraud and half legitimate (so fraud is heavily over-represented), picked at random with the project's fixed seed.
    Performance is in reports/model_performance.md and reports/risk_analysis.md."""
    test = df[(df["time_split"] == "test") & (df["is_exact_duplicate"] == 0)]
    frauds, legitimate = test[test["Class"] == 1], test[test["Class"] == 0]
    n_fraud = rows // 2
    if rows < 2 or rows > 2 * len(frauds):
        raise ValueError(f"--rows must be between 2 and {2 * len(frauds)} (the test window has {len(frauds)} "
                         "labelled frauds without duplicates).")
    picked = pd.concat([frauds.sample(n_fraud, random_state=seed),
                        legitimate.sample(rows - n_fraud, random_state=seed)])
    return picked.sort_values("Time")


def whole_test_window_note(model_name: str, path: str | Path = ra.RISK_RESULTS_PATH) -> str | None:
    """One sentence with the High band's result on the WHOLE test window (Phase 6), so that the demo's few hand-picked
    rows are seen next to the real figure. None if the risk results are missing or belong to another model."""
    path = Path(path)
    if not path.exists():
        return None
    results = json.loads(path.read_text(encoding="utf-8"))
    high = next((b for b in results.get("test", {}).get("bands", []) if b.get("band") == "High"), None)
    if results.get("model_name") != model_name or high is None:
        return None
    scope = results["scope"]["test"]
    return (f"On the whole test window ({scope['rows']:,} rows, {scope['frauds']} labelled frauds) the High band held "
            f"{high['rows']} transactions: {high['actual_frauds']} labelled frauds and {high['genuine_payments']} "
            "genuine payments (reports/risk_analysis.md).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score transactions with the saved fraud model and Phase 6 risk bands.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--input", help="CSV with V1..V28 and Amount (transaction_id and Time optional)")
    what.add_argument("--demo", action="store_true", help="score a few test-window rows and show their historical label")
    parser.add_argument("--output", help="where to write the scored CSV (required with --input)")
    parser.add_argument("--threshold", type=float,
                        help="custom alert threshold 0-1 (default: the model's own); changes predicted_fraud only - "
                             "the risk bands keep the validation cut-offs")
    parser.add_argument("--rows", type=int, default=8, help="rows for --demo (default 8, at least 2)")
    args = parser.parse_args(argv)
    if args.demo and args.output is not None:
        parser.error("--output is only used with --input")
    try:
        if args.input is not None:
            if not args.input.strip():
                parser.error("--input needs a file path")
            if not args.output:
                parser.error("--output is required with --input")
            out = score_file(args.input, args.output, threshold=args.threshold)
            print(f"Scored {len(out):,} transactions -> {args.output}: {int(out['predicted_fraud'].sum()):,} alerts "
                  f"(predictions for review, not confirmed fraud); bands {out['risk_band'].value_counts().to_dict()}.")
            return 0
        sample = demo_rows(data_loader.load_processed_data(), rows=args.rows)
        bundle = fd.load_model()
        out = score(sample, bundle, threshold=args.threshold)
        shown = out.assign(actual_label_evaluation_only=sample["Class"].map({1: "fraud", 0: "legitimate"}))
        n_fraud = int(sample["Class"].sum())
        print(f"Illustration only - {n_fraud} labelled frauds and {len(sample) - n_fraud} legitimate rows picked at "
              "random from the test window (fraud is heavily over-represented); not a performance estimate. "
              "The actual label is NOT used for scoring.")
        print(whole_test_window_note(bundle["model_name"]) or "Performance: see reports/risk_analysis.md.")
        print()
        with pd.option_context("display.width", 140, "display.max_columns", 10):
            print(shown.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        return 0
    except (OSError, KeyError, ValueError, TypeError) as e:     # OSError: missing, locked or invalid files
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
