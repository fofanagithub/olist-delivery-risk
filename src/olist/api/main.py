"""Online scoring API for the late-delivery model.

* `POST /v1/predict` scores a feature payload (e.g. sent by the checkout service).
* `GET  /v1/orders/{order_id}/risk` scores an order straight from the warehouse feature table.
* Every prediction returns the probability, its percentile among the orders scored over the
  last 14 days, the alert decision, and the top reasons (per-order SHAP contributions) so that
  a customer-care agent knows *why* an order was flagged.
* Alerting is rank-based, like the batch job: an order is flagged when it falls in the riskiest
  `alert_capacity` share of recent orders. Ranks are far more stable under drift than
  probabilities; the static threshold is only a fallback when no recent scores exist.

The champion is resolved through the MLflow registry alias, never a hard-coded version:
promoting a new model is a registry operation followed by `POST /v1/model/reload`.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import mlflow
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, create_model

from olist import __version__
from olist.ml.explain import explain
from olist.ml.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    FEATURES,
    NUMERIC_FEATURES,
)
from olist.settings import get_settings

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------- schemas
_fields: dict[str, Any] = {}
for _f in NUMERIC_FEATURES:
    _fields[_f] = (float | None, Field(default=None))
for _f in BOOLEAN_FEATURES:
    _fields[_f] = (bool | None, Field(default=None))
for _f in CATEGORICAL_FEATURES:
    _fields[_f] = (str | None, Field(default=None))

# Built from the feature contract so the API schema can never drift from the model's inputs.
OrderFeatures = create_model(
    "OrderFeatures",
    __config__=ConfigDict(
        extra="forbid", json_schema_extra={"description": "Features at checkout."}
    ),
    **_fields,
)


class Reason(BaseModel):
    feature: str
    label: str
    value: float | str | bool | None
    contribution: float = Field(description="SHAP contribution in log-odds (+ raises risk)")


class Prediction(BaseModel):
    order_id: str | None = None
    late_probability: float
    risk_percentile: float | None = Field(
        default=None, description="Share of orders scored in the last 14 days with a lower risk"
    )
    is_alert: bool
    alert_rule: str = Field(description="daily_quota_vs_recent_scores | static_threshold")
    alert_threshold: float = Field(description="Static fallback threshold of this model")
    model_version: str
    top_reasons: list[Reason]


class Health(BaseModel):
    status: str
    api_version: str
    model_name: str
    model_version: str | None
    model_loaded_at: datetime | None


# ------------------------------------------------------------------------------- model state
@dataclass
class LoadedModel:
    pipeline: Any
    version: str
    threshold: float
    loaded_at: datetime


class ModelStore:
    """Holds the current champion; reloads atomically (a swap of one reference)."""

    def __init__(self) -> None:
        self._current: LoadedModel | None = None
        self._lock = threading.Lock()

    @property
    def current(self) -> LoadedModel | None:
        return self._current

    def load_champion(self) -> LoadedModel:
        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mv = MlflowClient().get_model_version_by_alias(
            settings.registered_model_name, settings.champion_alias
        )
        pipeline = mlflow.sklearn.load_model(
            f"models:/{settings.registered_model_name}/{mv.version}"
        )
        loaded = LoadedModel(
            pipeline, str(mv.version), float(mv.tags["alert_threshold"]), datetime.now(UTC)
        )
        with self._lock:
            self._current = loaded
        log.info("loaded %s v%s", settings.registered_model_name, mv.version)
        return loaded


store = ModelStore()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        store.load_champion()
    except Exception:  # the API must start (and report degraded) even if MLflow is down
        log.exception("could not load the champion model at startup")
    yield


app = FastAPI(
    title="Olist late-delivery risk",
    version=__version__,
    description=__doc__,
    lifespan=lifespan,
)


def require_model() -> LoadedModel:
    model = store.current
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "model not loaded")
    return model


def _predict(
    model: LoadedModel, frame: pd.DataFrame, top_k: int = 3
) -> list[tuple[float, list[Reason]]]:
    proba = model.pipeline.predict_proba(frame)[:, 1]
    reasons: list[list[Reason]] = [[] for _ in range(len(frame))]
    contrib = explain(model.pipeline, frame)
    if contrib is not None:
        contrib = contrib.drop(columns="_bias")
        for i, (_, row) in enumerate(contrib.iterrows()):
            for feat, c in row.sort_values(ascending=False).head(top_k).items():
                if c <= 0:
                    break
                value = frame.iloc[i][feat]
                if hasattr(value, "item"):  # numpy scalar -> plain Python for JSON
                    value = value.item()
                reasons[i].append(
                    Reason(
                        feature=feat,
                        label=FEATURE_LABELS.get(feat, feat),
                        value=None if pd.isna(value) else value,
                        contribution=round(float(c), 4),
                    )
                )
    return [(float(p), r) for p, r in zip(proba, reasons, strict=True)]


REFERENCE_SQL = """
    with recent as (
        select late_probability
        from serving.predictions
        where model_version = %(version)s
          and scored_at >= (
              select max(scored_at) - interval '14 days'
              from serving.predictions where model_version = %(version)s
          )
    )
    select count(*) as n, avg((late_probability < %(p)s)::int) as pct from recent
"""
MIN_REFERENCE = 200


def risk_percentile(version: str, p: float) -> float | None:
    """Percentile of `p` among recent batch scores of the same model version (None if unknown)."""
    from olist.db import read_sql

    try:
        ref = read_sql(REFERENCE_SQL, {"version": version, "p": p})
    except Exception:  # no warehouse reachable: degrade to the static rule
        log.warning("reference scores unavailable", exc_info=True)
        return None
    n, pct = int(ref.iloc[0]["n"]), ref.iloc[0]["pct"]
    return float(pct) if n >= MIN_REFERENCE else None


def _decide(model: LoadedModel, p: float) -> tuple[float | None, bool, str]:
    pct = risk_percentile(model.version, p)
    if pct is None:
        return None, p >= model.threshold, "static_threshold"
    return pct, pct >= 1 - get_settings().alert_capacity, "daily_quota_vs_recent_scores"


# ------------------------------------------------------------------------------- routes
@app.get("/health", response_model=Health)
def health() -> Health:
    settings = get_settings()
    m = store.current
    return Health(
        status="ok" if m else "degraded",
        api_version=__version__,
        model_name=settings.registered_model_name,
        model_version=m.version if m else None,
        model_loaded_at=m.loaded_at if m else None,
    )


@app.post("/v1/predict", response_model=Prediction)
def predict(features: OrderFeatures, model: LoadedModel = Depends(require_model)) -> Prediction:  # type: ignore[valid-type]
    frame = pd.DataFrame([features.model_dump()])[list(FEATURES)]  # type: ignore[attr-defined]
    p, reasons = _predict(model, frame)[0]
    pct, alert, rule = _decide(model, p)
    return Prediction(
        late_probability=p,
        risk_percentile=pct,
        is_alert=alert,
        alert_rule=rule,
        alert_threshold=model.threshold,
        model_version=model.version,
        top_reasons=reasons,
    )


@app.get("/v1/orders/{order_id}/risk", response_model=Prediction)
def order_risk(order_id: str, model: LoadedModel = Depends(require_model)) -> Prediction:
    from olist.db import read_sql

    cols = ", ".join(FEATURES)
    frame = read_sql(
        f"select {cols} from ml.ml_order_features where order_id = %(order_id)s",
        {"order_id": order_id},
    )
    if frame.empty:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"order {order_id} not in the feature table")
    p, reasons = _predict(model, frame)[0]
    pct, alert, rule = _decide(model, p)
    return Prediction(
        order_id=order_id,
        late_probability=p,
        risk_percentile=pct,
        is_alert=alert,
        alert_rule=rule,
        alert_threshold=model.threshold,
        model_version=model.version,
        top_reasons=reasons,
    )


def _check_admin(x_admin_token: str | None = Header(default=None)) -> None:
    expected = get_settings().admin_token
    if expected and x_admin_token != expected.get_secret_value():
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid admin token")


@app.post("/v1/model/reload", response_model=Health, dependencies=[Depends(_check_admin)])
def reload_model() -> Health:
    try:
        store.load_champion()
    except Exception as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"reload failed: {exc}") from exc
    return health()


# ------------------------------------------------------------------------------- démo
# Interface de démonstration en français (explorer la base, console SQL, prédiction) : /demo
from olist.api.demo import router as demo_router  # noqa: E402

app.include_router(demo_router)
