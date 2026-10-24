import numpy as np
import pandas as pd
import pytest

from olist.ml.explain import explain
from olist.ml.models import LgbmConfig
from olist.ml.stacked import DelayRiskStack, NonNegativeLogit

CUTOFF = pd.Timestamp("2018-07-01")


@pytest.fixture(scope="module")
def frame(feature_frame):
    df = feature_frame.copy()
    rng = np.random.default_rng(3)
    # delay correlated with the label, known at outcome time
    df["delivery_delay_days"] = np.where(
        df["is_late"], rng.integers(1, 15, len(df)), rng.integers(-20, 0, len(df))
    )
    df["delivered_at"] = df["outcome_known_at"]
    return df


@pytest.fixture(scope="module")
def model(frame):
    return DelayRiskStack(
        LgbmConfig(n_estimators=60), LgbmConfig(n_estimators=60), stack_months=2
    ).fit(frame, frame["is_late"].astype(int).to_numpy(), CUTOFF)


def test_non_negative_logit_clamps_harmful_inputs():
    rng = np.random.default_rng(0)
    good = rng.normal(size=5000)
    bad = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(good - 2 * bad)))).astype(
        int
    )  # bad has negative effect
    m = NonNegativeLogit().fit(np.column_stack([good, bad]), y)
    assert m.coef_[0][0] > 0.5
    assert m.coef_[0][1] == pytest.approx(0.0, abs=1e-8)


def test_stack_weights_are_non_negative(model):
    w = model.stacker_weights
    assert w["classifier_logit"] >= 0 and w["predicted_delay_days"] >= 0


def test_contributions_are_an_exact_decomposition_of_the_log_odds(model, frame):
    sample = frame.head(200)
    p = model.predict_proba(sample)[:, 1]
    contrib = explain(model, sample)
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy(), np.log(p / (1 - p)), atol=1e-6)


def test_regressor_ignores_parcels_delivered_after_the_cutoff(frame):
    from olist.ml.stacked import fit_delay_regressor

    late_arrivals = frame.copy()
    late_arrivals["delivered_at"] = CUTOFF + pd.Timedelta(days=1)  # nothing known yet
    with pytest.raises(ValueError):  # no rows -> LightGBM refuses an empty training set
        fit_delay_regressor(LgbmConfig(n_estimators=10), late_arrivals, CUTOFF, seed=0)


def test_round_trip_through_mlflow_safe_serialisation(model, frame, tmp_path):
    import mlflow

    from olist.ml.train import _trusted_types

    mlflow.sklearn.save_model(model, tmp_path / "m", skops_trusted_types=_trusted_types(model))
    loaded = mlflow.sklearn.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(
        loaded.predict_proba(frame.head(50)), model.predict_proba(frame.head(50))
    )
