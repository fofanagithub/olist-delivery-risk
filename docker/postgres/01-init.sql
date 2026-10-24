-- Runs once, on first start of the PostgreSQL container (docker-entrypoint-initdb.d).
-- One cluster, three databases with separate concerns:
--   warehouse : raw / staging / intermediate / marts / ml / serving / audit schemas
--   mlflow    : MLflow tracking + model registry metadata
--   airflow   : Airflow metadata
create database mlflow owner olist;
create database airflow owner olist;
