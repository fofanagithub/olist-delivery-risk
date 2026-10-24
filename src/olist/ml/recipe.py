"""Rebuild the training recipe of a registered model version from MLflow metadata."""

from __future__ import annotations

from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from olist.ml.models import LgbmConfig, SellerHistoryHeuristic, build_logistic, fit_lgbm
from olist.ml.stacked import DelayRiskStack
from olist.settings import get_settings

_CLF = LgbmConfig(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=7,
    min_child_samples=400,
    colsample_bytree=0.5,
    reg_lambda=10.0,
    cat_smooth=50.0,
    recency_half_life_days=180.0,
)
_REG = LgbmConfig(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.5,
    reg_lambda=10.0,
    recency_half_life_days=180.0,
)


def _flat(prefix: str, cfg: LgbmConfig) -> dict[str, Any]:
    return {f"{prefix}__{k}": v for k, v in cfg.as_params().items()}


def _unflat(prefix: str, params: dict[str, Any]) -> LgbmConfig:
    raw = {k.split("__", 1)[1]: v for k, v in params.items() if k.startswith(f"{prefix}__")}
    return LgbmConfig(
        **{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in raw.items()}
    )


# Two-target stacked variants: stacking window x regressor capacity (flat params for MLflow).
STACK_VARIANTS: list[dict[str, Any]] = [
    {"stack_months": m}
    | _flat("clf", _CLF)
    | _flat("reg", LgbmConfig(**(_REG.as_params() | {"num_leaves": nl})))
    for m in (1, 2)
    for nl in (15, 31)
]


def champion_summary() -> dict[str, Any]:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mv = MlflowClient().get_model_version_by_alias(
        settings.registered_model_name, settings.champion_alias
    )
    summary = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/training_summary.json")
    return summary | {"model_version": mv.version}


def make_fit(name: str, params: dict[str, Any], seed: int):
    """Return fit(train_df, y, cutoff) -> estimator for a candidate name + params."""
    if name.startswith("heuristic"):
        return lambda tr, y, cutoff: SellerHistoryHeuristic().fit(tr, y)
    if name.startswith("stacked"):
        clf, reg, months = (
            _unflat("clf", params),
            _unflat("reg", params),
            int(params["stack_months"]),
        )
        return lambda tr, y, cutoff: DelayRiskStack(clf, reg, months, seed).fit(
            tr, y, pd.Timestamp(cutoff)
        )
    if name.startswith("logistic"):
        return lambda tr, y, cutoff: build_logistic(params["C"]).fit(tr, y)
    cfg = LgbmConfig(
        **{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in params.items()}
    )
    return lambda tr, y, cutoff: fit_lgbm(cfg, tr, y, pd.Timestamp(cutoff), seed=seed)
