"""Model-agnostic access to per-row additive explanations (log-odds SHAP values)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from olist.ml.models import feature_contributions


def explain(model: Any, X: pd.DataFrame) -> pd.DataFrame | None:  # noqa: N803
    """Columns = features + `_bias`; rows sum to the model's log-odds. None if unsupported."""
    if hasattr(model, "contributions"):
        return model.contributions(X)
    if isinstance(model, Pipeline) and hasattr(model.named_steps.get("model"), "booster_"):
        return feature_contributions(model, X)
    return None
