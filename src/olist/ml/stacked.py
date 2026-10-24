"""Two-target model: a late/on-time classifier + a delay regressor, stacked out-of-time.

Why a second target
-------------------
"Late" is a thresholded version of a continuous quantity - the delay versus the promise.
A parcel delivered 1 day early and one delivered 15 days early are both "on time" for the
classifier, yet they carry very different information about the lane, the seller and the
period. The regressor learns from that full signal (all delivered orders, not only the ~6 %
of positives), the classifier keeps the information the regressor cannot see (parcels that
were never delivered are late but have no delay value).

How the two are combined
------------------------
A 2-input logistic regression (the *stacker*) maps [logit(p_classifier), predicted
delay] to a probability. Its two weights are constrained to be non-negative (Breiman, 1996,
"Stacked Regressions"): more classifier risk or more predicted delay can never *lower* the
final risk. Without the constraint, a stacking window that straddles a regime change can
flip a sign and invert the ranking for a whole month (observed in the Feb-2018 fold).

The stacker is fitted on the most recent `stack_months` whose labels have matured (the window
ends `label_gap_months` before the cutoff), on predictions of base learners trained *before*
that window - i.e. on genuinely out-of-time predictions - and
then the base learners are refitted on all data. Fitting the
stacker on recent data also recalibrates the output to the current base rate, which matters
under the strong drift of this dataset.

Explainability survives stacking exactly: the stacker is linear in the base learners'
log-odds and delay, and both base learners decompose additively with TreeSHAP, so
    a * SHAP_clf + b * SHAP_reg   (+ bias)
is an exact additive explanation of the final log-odds.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from olist.ml.features import DELAY_COL, DELIVERED_AT_COL, KNOWN_AT_COL, TIME_COL, FeatureFrame
from olist.ml.models import LgbmConfig, feature_contributions, fit_lgbm, recency_weights

_EPS = 1e-6
DELAY_CLIP_DAYS = 30.0  # the regressor ranks risk; extreme delays add noise, not signal


def fit_delay_regressor(
    config: LgbmConfig, train: pd.DataFrame, cutoff: pd.Timestamp, *, seed: int
) -> Pipeline:
    """Huber regression of delay-vs-promise on orders *delivered* before the cutoff.

    Filtering on delivery time (not purchase or label time) is essential: a late order's
    label is known at promise expiry, but its delay value only once the parcel arrives.
    """
    rows = train.loc[train[DELIVERED_AT_COL].notna() & (train[DELIVERED_AT_COL] < cutoff)]
    target = rows[DELAY_COL].astype(float).clip(-DELAY_CLIP_DAYS, DELAY_CLIP_DAYS).to_numpy()
    ff = FeatureFrame().fit(rows)
    params = config.lgbm_params(seed) | {"objective": "huber", "alpha": 5.0}
    model = lgb.LGBMRegressor(**params)
    model.fit(
        ff.transform(rows),
        target,
        sample_weight=recency_weights(rows[TIME_COL], cutoff, config.recency_half_life_days),
    )
    return Pipeline([("features", ff), ("model", model)])


class NonNegativeLogit:
    """Logistic regression with non-negative slopes (L-BFGS-B), light L2 on the slopes."""

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2

    def fit(self, Z: np.ndarray, y: np.ndarray) -> NonNegativeLogit:  # noqa: N803
        y = np.asarray(y, dtype=float)
        mu, sd = Z.mean(axis=0), Z.std(axis=0) + 1e-12
        Zs = (Z - mu) / sd  # noqa: N806 - standardise for a well-conditioned problem

        def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
            z = theta[0] + Zs @ theta[1:]
            p = expit(z)
            nll = np.mean(np.logaddexp(0, z) - y * z) + self.l2 * theta[1:] @ theta[1:]
            g = p - y
            grad = np.concatenate([[g.mean()], Zs.T @ g / len(y) + 2 * self.l2 * theta[1:]])
            return float(nll), grad

        k = Z.shape[1]
        res = minimize(
            loss,
            np.zeros(k + 1),
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] + [(0.0, None)] * k,
        )
        slopes = res.x[1:] / sd
        self.coef_ = slopes.reshape(1, -1)
        self.intercept_ = np.array([res.x[0] - slopes @ mu])
        return self

    def decision_function(self, Z: np.ndarray) -> np.ndarray:  # noqa: N803
        return self.intercept_[0] + Z @ self.coef_[0]

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:  # noqa: N803
        p = expit(self.decision_function(Z))
        return np.column_stack([1 - p, p])


class DelayRiskStack(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        clf_config: LgbmConfig | None = None,
        reg_config: LgbmConfig | None = None,
        stack_months: int = 1,
        seed: int = 42,
        label_gap_months: int = 1,
    ):
        self.clf_config = clf_config
        self.reg_config = reg_config
        self.stack_months = stack_months
        self.seed = seed
        self.label_gap_months = label_gap_months

    # ---------------------------------------------------------------- fitting
    def fit(self, train: pd.DataFrame, y: np.ndarray, cutoff: pd.Timestamp) -> DelayRiskStack:
        """`train` must already respect the label-availability rule at `cutoff`."""
        clf_cfg = self.clf_config or LgbmConfig()
        reg_cfg = self.reg_config or LgbmConfig()
        cutoff = pd.Timestamp(cutoff)
        # Stacking window [inner_cutoff, window_end): it ends `label_gap_months` before the
        # cutoff so that its labels have matured (see dataset.LABEL_MATURITY). A window ending
        # at the cutoff would contain mostly the parcels that arrived early - a biased sample
        # that silently skews the stacker's intercept and weights.
        window_end = cutoff - pd.DateOffset(months=self.label_gap_months)
        inner_cutoff = window_end - pd.DateOffset(months=self.stack_months)

        y = np.asarray(y, dtype=int)
        known_inner = (train[TIME_COL] < inner_cutoff) & (train[KNOWN_AT_COL] < inner_cutoff)
        inner, y_inner = train.loc[known_inner], y[known_inner.to_numpy()]
        stack_mask = ((train[TIME_COL] >= inner_cutoff) & (train[TIME_COL] < window_end)).to_numpy()
        stack, y_stack = train.loc[stack_mask], y[stack_mask]
        if y_stack.sum() < 20 or len(inner) == 0:
            raise ValueError("not enough out-of-time data to fit the stacker")

        clf_inner = fit_lgbm(clf_cfg, inner, y_inner, inner_cutoff, seed=self.seed)
        reg_inner = fit_delay_regressor(reg_cfg, inner, inner_cutoff, seed=self.seed)
        self.stacker_ = NonNegativeLogit().fit(self._meta(clf_inner, reg_inner, stack), y_stack)

        self.classifier_ = fit_lgbm(clf_cfg, train, y, cutoff, seed=self.seed)
        self.regressor_ = fit_delay_regressor(reg_cfg, train, cutoff, seed=self.seed)
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _meta(clf: Pipeline, reg: Pipeline, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        p = np.clip(clf.predict_proba(X)[:, 1], _EPS, 1 - _EPS)
        return np.column_stack([np.log(p / (1 - p)), reg.predict(X)])

    # ---------------------------------------------------------------- inference
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        p = self.stacker_.predict_proba(self._meta(self.classifier_, self.regressor_, X))[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def stacker_weights(self) -> dict[str, float]:
        a, b = self.stacker_.coef_[0]
        return {
            "classifier_logit": float(a),
            "predicted_delay_days": float(b),
            "intercept": float(self.stacker_.intercept_[0]),
        }

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        """Exact additive decomposition of the final log-odds over the input features."""
        w = self.stacker_weights
        c = feature_contributions(self.classifier_, X) * w["classifier_logit"]
        r = feature_contributions(self.regressor_, X) * w["predicted_delay_days"]
        out = c + r
        out["_bias"] += w["intercept"]
        return out
