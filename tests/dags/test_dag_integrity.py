"""DAG integrity: the DAG file imports cleanly in a real Airflow and has the expected shape.

Runs in its own CI job with Apache Airflow installed from the official constraints file
(Airflow is deliberately not a dependency of the project package).
"""

from pathlib import Path

import pytest

airflow = pytest.importorskip("airflow")

DAGS = Path(__file__).resolve().parents[2] / "airflow" / "dags"
EXPECTED = {
    "download": {"load_raw"},
    "load_raw": {"dbt_build_warehouse"},
    "dbt_build_warehouse": {"train"},
    "train": {"score"},
    "score": {"dbt_build_monitoring", "reload_api"},
    "dbt_build_monitoring": set(),
    "reload_api": set(),
}


@pytest.fixture(scope="module")
def dagbag():
    from airflow.dag_processing.dagbag import DagBag

    return DagBag(dag_folder=str(DAGS))


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}


def test_topology(dagbag):
    dag = dagbag.dags["olist_delivery_risk"]  # parsed DAG: no metadata DB needed
    assert {t.task_id: set(t.downstream_task_ids) for t in dag.tasks} == EXPECTED


def test_safe_defaults(dagbag):
    dag = dagbag.dags["olist_delivery_risk"]  # parsed DAG: no metadata DB needed
    assert dag.max_active_runs == 1 and not dag.catchup
    assert all(t.retries >= 1 for t in dag.tasks)
