"""
Tests for the prediction command (src/predict.py): score a CSV of transactions with the saved model and add the
Phase 6 risk band. They use the real saved model and risk cut-offs, so they are skipped until those exist.
"""
import inspect
import json
import os

import pandas as pd
import pytest

from src import config, data_loader
from src import fraud_detection as fd
from src import predict
from src import risk_analysis as ra

real = pytest.mark.skipif(not (fd.MODEL_PATH.exists() and ra.THRESHOLDS_PATH.exists() and data_loader.PROCESSED_PATH.exists()),
                          reason="run python -m src.fraud_detection and python -m src.risk_analysis first")


@pytest.fixture(scope="module")
def bundle():
    return fd.load_model()


@pytest.fixture(scope="module")
def rows():
    df = data_loader.load_processed_data()
    test = df[(df["time_split"] == "test") & (df["is_exact_duplicate"] == 0)]
    return pd.concat([test[test["Class"] == 1].head(15), test[test["Class"] == 0].head(45)])


@real
def test_scores_equal_the_model_and_bands_follow_the_validation_cut_offs(bundle, rows):
    out = predict.score(rows, bundle)
    direct = fd.predict_transactions(rows, bundle)
    assert out.index.equals(rows.index)
    assert (out["risk_score"] == direct["risk_score"]).all()
    high, medium = predict.load_band_cut_offs(bundle)
    assert high == pytest.approx(bundle["threshold"], abs=1e-12) and medium < high
    expected = ra.assign_bands(direct["risk_score"].to_numpy(), high, medium)
    assert (out["risk_band"].to_numpy() == expected).all()
    assert ((out["risk_band"] == "High") == (out["predicted_fraud"] == 1)).all()   # default threshold = High cut-off
    assert set(out["risk_band"]) <= {"High", "Medium", "Low"} and "Class" not in out.columns


@real
def test_the_actual_label_is_never_used(bundle, rows):
    flipped = rows.assign(Class=1 - rows["Class"])
    a, b = predict.score(rows, bundle), predict.score(flipped, bundle)
    pd.testing.assert_frame_equal(a, b)


@real
def test_a_custom_threshold_moves_alerts_but_not_the_bands(bundle, rows):
    default = predict.score(rows, bundle)
    out = predict.score(rows, bundle, threshold=0.0)
    assert out["predicted_fraud"].all() and (out["decision_threshold"] == 0.0).all()
    assert (out["risk_band"] == default["risk_band"]).all()
    strict = predict.score(rows, bundle, threshold=0.5)                     # above the High cut-off, not falsy
    assert (strict["predicted_fraud"] == (strict["risk_score"] >= 0.5).astype(int)).all()
    assert (strict["risk_band"] == default["risk_band"]).all()


@real
def test_cut_offs_from_another_run_are_refused(bundle, tmp_path):
    t = pd.read_csv(ra.THRESHOLDS_PATH)
    t.loc[(t["kind"] == "band") & (t["budget_per_1000"] == t.loc[t["kind"] == "band", "budget_per_1000"].min()), "cut_off"] *= 1.01
    stale = tmp_path / "risk_thresholds.csv"
    t.to_csv(stale, index=False)
    with pytest.raises(ValueError, match="different runs"):
        predict.load_band_cut_offs(bundle, stale)
    other_model = t.assign(model_name="some_other_model")
    other_model.to_csv(stale, index=False)
    with pytest.raises(ValueError, match="Expected 2 band cut-offs"):
        predict.load_band_cut_offs(bundle, stale)


@real
def test_command_line_scores_a_csv_and_reports_errors(rows, tmp_path, capsys):
    src_csv, out_csv = tmp_path / "new.csv", tmp_path / "scored.csv"
    rows.drop(columns=["Class"]).to_csv(src_csv, index=False)
    assert predict.main(["--input", str(src_csv), "--output", str(out_csv)]) == 0
    scored = pd.read_csv(out_csv)
    assert len(scored) == len(rows) and list(scored["transaction_id"]) == list(rows["transaction_id"])
    assert {"risk_score", "predicted_fraud", "risk_band", "in_training_period"} <= set(scored.columns)
    assert "not confirmed fraud" in capsys.readouterr().out
    rows.drop(columns=["V7"]).to_csv(src_csv, index=False)                 # a missing model column
    assert predict.main(["--input", str(src_csv), "--output", str(out_csv)]) == 1
    assert "Missing input columns" in capsys.readouterr().err
    with pytest.raises(ValueError, match="must not be the input"):
        predict.score_file(src_csv, src_csv)


@real
def test_command_line_refuses_unclear_requests_and_reports_file_problems(rows, tmp_path, capsys):
    src_csv = tmp_path / "new.csv"
    rows.drop(columns=["Class"]).to_csv(src_csv, index=False)
    with pytest.raises(SystemExit):                                         # an empty path must not run the demo
        predict.main(["--input", "", "--output", str(tmp_path / "x.csv")])
    with pytest.raises(SystemExit):                                         # --output would be silently ignored
        predict.main(["--demo", "--output", str(tmp_path / "x.csv")])
    assert not (tmp_path / "x.csv").exists()
    capsys.readouterr()                                                     # drop the two usage messages
    assert predict.main(["--input", str(src_csv), "--output", str(tmp_path)]) == 1      # output is a folder
    assert capsys.readouterr().err.startswith("Error:")
    assert predict.main(["--demo", "--rows", "1"]) == 1
    assert "--rows must be between 2 and" in capsys.readouterr().err
    df = data_loader.load_processed_data()
    n_frauds = int(df.loc[(df["time_split"] == "test") & (df["is_exact_duplicate"] == 0), "Class"].sum())
    assert predict.main(["--demo", "--rows", str(2 * n_frauds + 1)]) == 1          # one over the stated limit
    assert f"between 2 and {2 * n_frauds}" in capsys.readouterr().err
    link = tmp_path / "link.csv"
    try:
        os.link(src_csv, link)
    except OSError:
        pytest.skip("hard links are not supported here")
    before = src_csv.read_bytes()
    with pytest.raises(ValueError, match="must not be the input"):        # a hard link IS the input file
        predict.score_file(src_csv, link)
    assert src_csv.read_bytes() == before


@real
def test_demo_is_labelled_as_an_illustration(capsys):
    assert predict.main(["--demo", "--rows", "4"]) == 0
    printed = capsys.readouterr().out
    assert "Illustration only" in printed and "NOT used for scoring" in printed
    assert "On the whole test window" in printed                            # the real figure next to the picked rows
    assert inspect.signature(predict.demo_rows).parameters["seed"].default == config.RANDOM_STATE   # not a picked seed
    lines = [line.rstrip() for line in printed.splitlines()]
    assert sum(line.endswith(" fraud") for line in lines) == 2             # the label column, not the banner
    assert sum(line.endswith(" legitimate") for line in lines) == 2


def test_whole_test_window_note_reads_the_saved_results_of_the_same_model_only(tmp_path):
    results = {"model_name": "m1", "scope": {"test": {"rows": 1000, "frauds": 10}},
               "test": {"bands": [{"band": "Medium", "rows": 9, "actual_frauds": 1, "genuine_payments": 8},
                                  {"band": "High", "rows": 7, "actual_frauds": 6, "genuine_payments": 1}]}}
    path = tmp_path / "risk_results.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    note = predict.whole_test_window_note("m1", path)
    assert "1,000 rows, 10 labelled frauds" in note and "held 7 transactions: 6 labelled frauds and 1 genuine" in note
    assert predict.whole_test_window_note("another_model", path) is None
    assert predict.whole_test_window_note("m1", tmp_path / "missing.json") is None
