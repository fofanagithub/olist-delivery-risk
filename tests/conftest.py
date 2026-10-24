"""Shared fixtures: a synthetic feature table with a known signal, for fast DB-free tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olist.ml.features import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

STATES = ["SP", "RJ", "MG", "BA", "RS", "PR"]


def make_feature_frame(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Feature-table-shaped data where lateness depends on promise slack and region risk."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(index=range(n))
    for col in NUMERIC_FEATURES:
        df[col] = rng.normal(0, 1, n)
    df["promised_days"] = rng.integers(5, 40, n).astype(float)
    df["region_late_rate_prior"] = rng.beta(2, 20, n)
    for col in BOOLEAN_FEATURES:
        df[col] = rng.random(n) < 0.3
    for col in CATEGORICAL_FEATURES:
        df[col] = rng.choice(STATES, n)
    logit = -2.5 - 0.08 * (df["promised_days"] - 20) + 8 * (df["region_late_rate_prior"] - 0.1)
    df["is_late"] = rng.random(n) < 1 / (1 + np.exp(-logit))
    start = pd.Timestamp("2017-01-01")
    df["purchased_at"] = start + pd.to_timedelta(np.sort(rng.uniform(0, 540, n)), unit="D")
    df["outcome_known_at"] = df["purchased_at"] + pd.to_timedelta(rng.uniform(3, 40, n), unit="D")
    df["order_id"] = [f"o{i:06d}" for i in range(n)]
    return df


@pytest.fixture(scope="session")
def feature_frame() -> pd.DataFrame:
    return make_feature_frame()
