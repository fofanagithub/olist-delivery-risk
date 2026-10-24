"""End-to-end pipeline: raw files -> warehouse -> features -> model -> predictions -> monitoring.

    download -> load_raw -> dbt_build_warehouse -> train -> score -> dbt_build_monitoring
                                                                  -> reload_api

Design notes
------------
* Every task is a call to a versioned CLI (`olist ...`, `dbt ...`) running in the project's
  own virtualenv: business logic lives in the package (unit-tested, runnable without Airflow),
  the DAG only orchestrates. The same commands run in CI and on a laptop.
* Tasks are idempotent: downloads are checksum-verified and skipped when present, raw loads
  are skipped when the file checksum has not changed, dbt rebuilds deterministically,
  predictions are upserted. Any task can be retried or the whole DAG re-run safely.
* `dbt build` interleaves models and their tests: a failed data test stops the run before
  a bad feature table can reach training (data quality gates the model).
* The training task may legitimately decide *not* to promote the new model (champion /
  challenger); downstream tasks always use whatever holds the `champion` alias.
"""

from __future__ import annotations

import os
from datetime import timedelta

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import dag

VENV = os.environ.get("OLIST_VENV", "/opt/olist-venv")
HOME = os.environ.get("OLIST_HOME", "/opt/olist")
OLIST = f"{VENV}/bin/olist"
DBT = f"cd {HOME}/transform && {VENV}/bin/dbt"

default_args = {
    "owner": "data-platform",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "retry_exponential_backoff": True,
    "execution_timeout": timedelta(hours=1),
}


@dag(
    dag_id="olist_delivery_risk",
    description="Olist late-delivery risk: ingestion, dbt, training, scoring, monitoring",
    schedule="@weekly",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["olist", "dbt", "mlflow", "ml"],
    doc_md=__doc__,
)
def olist_delivery_risk():
    download = BashOperator(task_id="download", bash_command=f"{OLIST} download")

    load_raw = BashOperator(task_id="load_raw", bash_command=f"{OLIST} load")

    dbt_build_warehouse = BashOperator(
        task_id="dbt_build_warehouse",
        bash_command=f"{DBT} build --exclude ml_prediction_monitoring",
    )

    train = BashOperator(
        task_id="train",
        bash_command=f"cd {HOME} && {OLIST} train",
        execution_timeout=timedelta(hours=2),
    )

    score = BashOperator(task_id="score", bash_command=f"{OLIST} score")

    dbt_build_monitoring = BashOperator(
        task_id="dbt_build_monitoring",
        bash_command=f"{DBT} build --select ml_prediction_monitoring",
    )

    reload_api = BashOperator(
        task_id="reload_api",
        bash_command=(
            'curl --fail --silent --show-error -X POST "$OLIST_API_URL/v1/model/reload" '
            '-H "X-Admin-Token: $OLIST_ADMIN_TOKEN"'
        ),
        retries=5,
    )

    (
        download
        >> load_raw
        >> dbt_build_warehouse
        >> train
        >> score
        >> [dbt_build_monitoring, reload_api]
    )


olist_delivery_risk()
