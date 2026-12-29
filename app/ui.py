"""
Shared pieces of the web app: cached data loading, the "words used" box, figures and number formatting.

The data itself comes from src/web_data.py (plain pandas, tested); this file only adds Streamlit caching. A cache is
shared by everyone using the running app and lasts as long as the server, so every loader is keyed on its file's
modification time: when the pipeline rewrites a file, the next page view reads the new one instead of old numbers.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src import data_loader  # noqa: E402
from src import fraud_detection as fd  # noqa: E402
from src import risk_analysis as ra  # noqa: E402
from src import web_data as wd  # noqa: E402


def _stamp(path) -> int | None:
    """The file's modification time (part of every cache key), or None if it does not exist."""
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return None


@st.cache_data(show_spinner="Loading the transaction table...", max_entries=2)
def _fact(stamp):
    return wd.load_fact()


@st.cache_data(show_spinner=False, max_entries=64)
def _table(name: str, stamp):
    return wd.load_table(name)


@st.cache_data(show_spinner=False, max_entries=16)
def _json(path: str, stamp):
    return wd.read_json(path)


@st.cache_data(show_spinner=False, max_entries=2)
def _alert_queue(stamp):
    return wd.load_alert_queue()


@st.cache_resource(show_spinner="Loading the saved model...", max_entries=2)
def _model(stamp):
    return fd.load_model()


@st.cache_data(show_spinner="Loading the cleaned transactions...", max_entries=2)
def _processed(stamp):
    return data_loader.load_processed_data()


def fact():
    return _fact(_stamp(wd.EXPORTS / "fact_transactions.csv"))


def table(name: str):
    return _table(name, _stamp(wd.EXPORTS / f"{name}.csv"))


def model_results():
    return _json(str(wd.MODEL_RESULTS_PATH), _stamp(wd.MODEL_RESULTS_PATH))


def risk_results():
    return _json(str(wd.RISK_RESULTS_PATH), _stamp(wd.RISK_RESULTS_PATH))


def eda_summary():
    return _json(str(wd.EDA_SUMMARY_PATH), _stamp(wd.EDA_SUMMARY_PATH))


def alert_queue():
    return _alert_queue(_stamp(wd.ALERT_QUEUE_PATH))


def model():
    return _model(_stamp(fd.MODEL_PATH))


def processed():
    return _processed(_stamp(data_loader.PROCESSED_PATH))


def _stop_with(missing: list[tuple[str, str]]) -> None:
    st.error("This page needs results the project has not produced yet: "
             + ", ".join(f"`{path}`" for path, _ in missing) + ". Run these commands from the project folder:")
    st.code("\n".join(dict.fromkeys(cmd for _, cmd in missing)), language="bash")
    st.stop()


def require_outputs() -> None:
    """Stop the page with clear instructions if the pipeline has not produced the files the app reads."""
    missing = wd.missing_outputs()
    if missing:
        _stop_with(missing)


SCORING_FILES = {fd.MODEL_PATH: "python -m src.fraud_detection", ra.THRESHOLDS_PATH: "python -m src.risk_analysis",
                 data_loader.PROCESSED_PATH: "python -m src.data_cleaning"}


def require_scoring_files() -> None:
    """The Score page also needs the saved model, the risk cut-offs and the cleaned data (for the sample)."""
    missing = [(Path(p).relative_to(ROOT).as_posix(), cmd) for p, cmd in SCORING_FILES.items() if not Path(p).exists()]
    if missing:
        _stop_with(missing)


def words_box() -> None:
    st.info("**Words used:** *labelled* or *actual* fraud = the historical label in the data (`Class = 1`). "
            "An *alert* = the model sent the transaction to manual review - a prediction, not confirmed fraud. "
            "The *risk score* ranks transactions from 0 to 1; it is not a probability.", icon=":material/info:")


def figure(name: str, caption: str) -> None:
    path = wd.FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"(Figure `{name}` not found - run the phase that creates it.)")


def screenshot(name: str, caption: str) -> None:
    path = wd.SCREENSHOTS / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def num(v, decimals: int = 0) -> str:
    return f"{v:,.{decimals}f}"


def pct(v, decimals: int = 0) -> str:
    return "-" if v is None else f"{100 * v:.{decimals}f}%"
