"""Candidate models: a domain heuristic, a linear baseline and gradient-boosted trees.

A model is only worth its complexity if it beats simple alternatives on the same protocol,
so every candidate is evaluated identically and logged side by side in MLflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FunctionTransformer, Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from olist.ml.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TIME_COL,
    FeatureFrame,
)

# Heavy-tailed counts/amounts are log-transformed for the linear model (trees don't care).
_LOG_FEATURES = {
    "items_value",
    "freight_value",
    "total_weight_kg",
    "max_item_weight_kg",
    "total_volume_l",
    "distance_km",
    "seller_n_orders_prior",
    "seller_n_outcomes_prior",
    "seller_n_orders_7d",
    "lane_n_outcomes_prior",
    "net_n_orders_7d",
    "customer_n_orders_prior",
}


def recency_weights(
    purchased_at: pd.Series, cutoff: pd.Timestamp, half_life_days: float | None
) -> np.ndarray:
    """Exponential time-decay sample weights: an order `half_life_days` old counts half.

    Motivated by the strong non-stationarity of the late rate (promise policy changes,
    strikes, peak seasons): recent behaviour is more representative of the near future.
    """
    if not half_life_days:
        return np.ones(len(purchased_at))
    age_days = (cutoff - purchased_at).dt.total_seconds().to_numpy() / 86400.0
    return np.power(0.5, age_days / half_life_days)


# ----------------------------------------------------------------------------------------
# Heuristic baseline
# ----------------------------------------------------------------------------------------
class SellerHistoryHeuristic:
    """'Score = the seller's own smoothed late rate known at purchase time.'

    The rule an operations analyst would write in SQL on day one. Any ML model must beat it.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray, **_: Any) -> SellerHistoryHeuristic:  # noqa: N803
        self.fallback_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        p = X["seller_late_rate_prior"].astype(float)
        # The SQL rate is already shrunk toward the marketplace rate known at purchase time; it is
        # null only before any outcome was known, where the training prevalence is used.
        p = p.fillna(self.fallback_).to_numpy()
        return np.column_stack([1 - p, p])


# ----------------------------------------------------------------------------------------
# Logistic regression
# ----------------------------------------------------------------------------------------
def _log1p_nonneg(x):
    return np.log1p(np.clip(x, 0, None))


def _categories_as_strings(d: pd.DataFrame) -> pd.DataFrame:
    return d.astype(object).where(d.notna(), "missing")


def build_logistic(C: float = 0.1) -> Pipeline:  # noqa: N803
    log_cols = [c for c in NUMERIC_FEATURES if c in _LOG_FEATURES]
    lin_cols = [c for c in NUMERIC_FEATURES if c not in _LOG_FEATURES] + list(BOOLEAN_FEATURES)
    pre = ColumnTransformer(
        [
            (
                "log_num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one"),
                    StandardScaler(),
                ),
                log_cols,
            ),
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                lin_cols,
            ),
            (
                "cat",
                make_pipeline(
                    FunctionTransformer(_categories_as_strings),
                    OneHotEncoder(handle_unknown="ignore", min_frequency=30),
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", FeatureFrame()),
            ("preprocess", pre),
            ("model", LogisticRegression(C=C, max_iter=5000)),
        ]
    )


# ----------------------------------------------------------------------------------------
# LightGBM
# ----------------------------------------------------------------------------------------
# Domain knowledge as shape constraints. Holding everything else fixed, a longer promise can
# only lower the risk, and a worse seller / lane / region / network track record can only
# raise it. Unconstrained trees happily learn the opposite in some corner of the training
# period (e.g. "high marketplace late rate -> low risk" because the Feb-Mar 2018 spike was
# followed by padded promises), then extrapolate it into the next regime. The constraints
# were selected *before* looking at test results and are ablated in the model search.
MONOTONE_DIRECTIONS: dict[str, int] = {
    "promised_days": -1,
    "promised_business_days": -1,
    "promise_slack_vs_lane_days": -1,
    "promise_slack_vs_region_days": -1,
    "promise_slack_vs_network_days": -1,
    "seller_late_rate_prior": +1,
    "lane_late_rate_prior": +1,
    "region_late_rate_prior": +1,
    "net_late_rate_30d": +1,
    "seller_avg_delay_days_prior": +1,
    "lane_avg_delay_days_prior": +1,
    "region_avg_delay_days_prior": +1,
    "net_avg_delay_days_30d": +1,
    "net_in_transit_ratio": +1,
    "net_volume_surge": +1,
    "state_in_transit_ratio": +1,
    "seller_avg_dispatch_days_prior": +1,
    "distance_km": +1,
    # v2
    "promise_slack_vs_seller_days": -1,
    "promise_slack_vs_category_days": -1,
    "carrier_window_days": -1,
    "dispatch_slack_days": -1,
    "seller_late_rate_60d": +1,
    "category_late_rate_prior": +1,
}


@dataclass(frozen=True)
class LgbmConfig:
    n_estimators: int = 500
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 200
    colsample_bytree: float = 0.8
    subsample: float = 0.8
    reg_lambda: float = 1.0
    cat_smooth: float = 20.0
    monotone: bool = True
    recency_half_life_days: float | None = None

    @property
    def complexity(self) -> int:
        """Ordering used by the one-standard-error rule (fewer leaves x trees = simpler)."""
        return self.num_leaves * self.n_estimators

    def lgbm_params(self, seed: int) -> dict[str, Any]:
        params: dict[str, Any] = {
            "objective": "binary",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "colsample_bytree": self.colsample_bytree,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "reg_lambda": self.reg_lambda,
            "cat_smooth": self.cat_smooth,
            "random_state": seed,
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": -1,
            "verbose": -1,
        }
        if self.monotone:
            params["monotone_constraints"] = [MONOTONE_DIRECTIONS.get(f, 0) for f in FEATURES]
            params["monotone_constraints_method"] = "advanced"
        return params

    def as_params(self) -> dict[str, Any]:
        return dict(self.__dict__)


def sample_lgbm_configs(n: int, seed: int) -> list[LgbmConfig]:
    """Default + its two ablations + random search (Bergstra & Bengio, 2012).

    The space is deliberately conservative (shallow trees, large leaves): with ~5-15 %
    positives and strong drift, variance - not bias - is the enemy.
    """
    rng = np.random.default_rng(seed)
    configs = [
        LgbmConfig(),
        LgbmConfig(monotone=False),
        LgbmConfig(recency_half_life_days=180.0),
    ]
    while len(configs) < n:
        configs.append(
            LgbmConfig(
                n_estimators=int(rng.choice([200, 400, 800])),
                learning_rate=float(rng.choice([0.02, 0.03, 0.05])),
                num_leaves=int(rng.choice([7, 15, 31])),
                min_child_samples=int(rng.choice([100, 200, 400])),
                colsample_bytree=float(rng.choice([0.5, 0.8, 1.0])),
                subsample=float(rng.choice([0.7, 0.8, 1.0])),
                reg_lambda=float(rng.choice([0.0, 1.0, 10.0])),
                cat_smooth=float(rng.choice([10.0, 20.0, 50.0])),
                monotone=bool(rng.random() < 0.75),
                recency_half_life_days=rng.choice([None, None, 180.0, 365.0]),
            )
        )
    return configs[:n]


def fit_lgbm(
    config: LgbmConfig,
    train: pd.DataFrame,
    y_train: np.ndarray,
    cutoff: pd.Timestamp,
    *,
    seed: int,
) -> Pipeline:
    """Fit FeatureFrame + LGBMClassifier with optional recency weights."""
    ff = FeatureFrame().fit(train)
    model = lgb.LGBMClassifier(**config.lgbm_params(seed))
    weights = recency_weights(train[TIME_COL], cutoff, config.recency_half_life_days)
    model.fit(ff.transform(train), y_train, sample_weight=weights)
    return Pipeline([("features", ff), ("model", model)])


def feature_contributions(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
    """Per-row SHAP values (log-odds scale) from LightGBM's exact TreeSHAP implementation."""
    ff: FeatureFrame = pipeline.named_steps["features"]
    model: lgb.LGBMClassifier = pipeline.named_steps["model"]
    contrib = model.predict(ff.transform(X), pred_contrib=True)
    cols = [*ff.get_feature_names_out(), "_bias"]
    return pd.DataFrame(contrib, columns=cols, index=X.index)
