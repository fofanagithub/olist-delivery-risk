import numpy as np
import pandas as pd

from olist.ml.features import CANDIDATE_FEATURES_V2, FEATURES
from olist.ml.models import (
    MONOTONE_DIRECTIONS,
    LgbmConfig,
    SellerHistoryHeuristic,
    build_logistic,
    feature_contributions,
    fit_lgbm,
    recency_weights,
)


def _y(df):
    return df["is_late"].astype(int).to_numpy()


def test_recency_weights_halve_every_half_life():
    t = pd.Series(pd.to_datetime(["2018-01-01", "2017-07-05", "2017-01-06"]))
    w = recency_weights(t, pd.Timestamp("2018-01-01"), half_life_days=180)
    np.testing.assert_allclose(w, [1.0, 0.5, 0.25], rtol=1e-2)
    assert (recency_weights(t, pd.Timestamp("2018-01-01"), None) == 1).all()


def test_monotone_constraints_reference_real_features():
    # Toute contrainte doit viser une feature réelle (active ou candidate v2) :
    # attrape les fautes de frappe.
    assert set(MONOTONE_DIRECTIONS) <= set(FEATURES) | set(CANDIDATE_FEATURES_V2)
    params = LgbmConfig(monotone=True).lgbm_params(seed=0)
    assert len(params["monotone_constraints"]) == len(FEATURES)


def test_constrained_model_risk_never_increases_with_a_longer_promise(feature_frame):
    """The business invariant the constraints encode, checked on the fitted model."""
    cfg = LgbmConfig(n_estimators=150, num_leaves=15, min_child_samples=20)
    model = fit_lgbm(cfg, feature_frame, _y(feature_frame), pd.Timestamp("2018-07-01"), seed=0)
    probe = pd.concat([feature_frame.iloc[[7]]] * 36, ignore_index=True)
    probe["promised_days"] = np.arange(5, 41, dtype=float)
    p = model.predict_proba(probe)[:, 1]
    assert np.all(np.diff(p) <= 1e-12)


def test_models_learn_the_planted_signal(feature_frame):
    train, test = feature_frame.iloc[:3000], feature_frame.iloc[3000:]
    from sklearn.metrics import roc_auc_score

    lgbm = fit_lgbm(
        LgbmConfig(n_estimators=100), train, _y(train), pd.Timestamp("2018-07-01"), seed=0
    )
    logit = build_logistic(0.1).fit(train, _y(train))
    for m in (lgbm, logit):
        assert roc_auc_score(_y(test), m.predict_proba(test)[:, 1]) > 0.65


def test_heuristic_falls_back_when_history_is_missing(feature_frame):
    df = feature_frame.head(3).copy()
    df["seller_late_rate_prior"] = [0.2, np.nan, np.nan]
    h = SellerHistoryHeuristic().fit(feature_frame, _y(feature_frame))
    p = h.predict_proba(df)[:, 1]
    assert p[0] == 0.2 and p[1] == p[2] == h.fallback_


def test_shap_contributions_add_up_to_the_logit(feature_frame):
    model = fit_lgbm(
        LgbmConfig(n_estimators=50),
        feature_frame,
        _y(feature_frame),
        pd.Timestamp("2018-07-01"),
        seed=0,
    )
    sample = feature_frame.head(20)
    contrib = feature_contributions(model, sample)
    logit = np.log(model.predict_proba(sample)[:, 1] / model.predict_proba(sample)[:, 0])
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy(), logit, atol=1e-6)
