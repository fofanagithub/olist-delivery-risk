# ADR 0006 — Orchestration, model registry and serving

**Status:** accepted

## Decision
* **Business logic in a package, orchestration in Airflow.** Every step is an `olist …` or
  `dbt …` command; the DAG only sequences them. The same commands run in CI and locally.
* **Isolated virtualenv in the Airflow image.** Airflow and dbt/MLflow pin overlapping libraries;
  the project lives in `/opt/olist-venv` so neither breaks the other.
* **Data quality gates the model.** `dbt build` runs tests between models; a failing test stops
  the DAG before a bad feature table can be used for training.
* **MLflow registry aliases** (`@champion`, `@challenger`), not version numbers, are the contract
  between training and serving. A new model is promoted only if it beats the current champion
  *re-scored on the same test set*.
* **Safe serialisation.** MLflow's skops format refuses arbitrary pickled code; the trusted-type
  list is computed from the artefact and restricted to known packages instead of disabling the
  protection.
* **Monitoring in SQL.** Predictions are written to `serving.predictions`; the dbt model
  `ml_prediction_monitoring` joins them with outcomes as they become known and computes
  calibration, alert precision/recall and ROC-AUC (Mann–Whitney U with tie-corrected ranks) per
  week — no extra service needed.
