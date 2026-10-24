"""Batch scoring with the champion model, written back to PostgreSQL.

Scores (a) every order still in flight and (b) a replay window of past orders, which runs the
champion in *shadow mode* over a period it never saw: each order is scored with the features
it had at checkout, and `ml.ml_prediction_monitoring` (dbt) then compares the predictions
with the outcomes as they became known. Upserts make the job idempotent.

Alerts follow a daily quota: the riskiest `alert_capacity` share of each purchase day's orders.
`alert_threshold` stores that day's cut-off score, so the rule stays auditable.
"""

from __future__ import annotations

import logging

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from psycopg import sql

from olist.db import connect
from olist.ml.dataset import SplitPlan, load_feature_table
from olist.ml.features import FEATURES, TIME_COL
from olist.settings import get_settings

log = logging.getLogger(__name__)

UPSERT = sql.SQL(
    """
    insert into serving.predictions (
        order_id, model_name, model_version, scored_at,
        late_probability, alert_threshold, is_alert
    )
    values (%s, %s, %s, %s, %s, %s, %s)
    on conflict (order_id, model_name, model_version) do update set
        scored_at        = excluded.scored_at,
        late_probability = excluded.late_probability,
        alert_threshold  = excluded.alert_threshold,
        is_alert         = excluded.is_alert,
        created_at       = now()
    """
)


def score_open_orders(start: str | None = None, end: str | None = None) -> int:
    settings = get_settings()
    plan = SplitPlan()
    start_ts = pd.Timestamp(start) if start else plan.test_start
    end_ts = pd.Timestamp(end) if end else plan.test_end

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    name, alias = settings.registered_model_name, settings.champion_alias
    mv = client.get_model_version_by_alias(name, alias)
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")

    df = load_feature_table(
        f"(purchased_at >= '{start_ts}' and purchased_at < '{end_ts}') "
        "or delivery_outcome = 'in_flight'"
    )
    if df.empty:
        log.warning("nothing to score")
        return 0
    scored = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "scored_at": df[TIME_COL],
            "p": model.predict_proba(df[list(FEATURES)])[:, 1],
        }
    )
    day = scored["scored_at"].dt.date
    # rank-based daily quota; ties at the cut-off are all alerted (conservative)
    scored["threshold"] = scored.groupby(day)["p"].transform(
        lambda s: s.quantile(1 - settings.alert_capacity, interpolation="higher")
    )
    scored["is_alert"] = scored["p"] >= scored["threshold"]
    rows = [
        (
            r.order_id,
            name,
            str(mv.version),
            r.scored_at.to_pydatetime(),
            float(r.p),
            float(r.threshold),
            bool(r.is_alert),
        )
        for r in scored.itertuples(index=False)
    ]
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(UPSERT, rows)
    log.info(
        "scored %d orders with %s v%s (%.1f%% alerts, daily quota %.0f%%)",
        len(rows),
        name,
        mv.version,
        100 * scored["is_alert"].mean(),
        100 * settings.alert_capacity,
    )
    return len(rows)
