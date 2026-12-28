"""
Shared test helpers.

`make_transactions` builds SMALL, RANDOM, CLEARLY ARTIFICIAL tables with the same
columns as the real dataset. They exist only so unit tests run in milliseconds and
can contain hand-planted problems (duplicates, negative amounts, ...). No result in
this project is ever computed from them.
"""
import numpy as np
import pandas as pd
import pytest

from src import config

V_COLUMNS = [f"V{i}" for i in range(1, 29)]


def _make_transactions(n_legit: int = 900, n_fraud: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_legit + n_fraud
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=V_COLUMNS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, size=n)).round())
    df["Amount"] = rng.lognormal(mean=3, sigma=1.2, size=n).round(2)
    df["Class"] = 0
    df.loc[rng.choice(n, size=n_fraud, replace=False), "Class"] = 1
    return df[config.EXPECTED_COLUMNS]


@pytest.fixture
def make_transactions():
    """Factory fixture: call make_transactions(n_legit=..., n_fraud=..., seed=...)."""
    return _make_transactions
