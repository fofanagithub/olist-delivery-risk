# Airflow with the project installed in an *isolated* virtualenv.
# Airflow and dbt/MLflow pin overlapping libraries differently; installing them into the same
# environment is the classic source of broken Airflow images. Tasks call the project's CLI
# from /opt/olist-venv instead, so each side keeps its own dependency graph.
ARG AIRFLOW_IMAGE=apache/airflow:3.3.2-python3.12
FROM ${AIRFLOW_IMAGE}

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 git \
 && rm -rf /var/lib/apt/lists/*

COPY --chown=airflow:root requirements/runtime.lock /opt/olist/requirements/runtime.lock
COPY --chown=airflow:root pyproject.toml README.md /opt/olist/
COPY --chown=airflow:root src /opt/olist/src
COPY --chown=airflow:root transform /opt/olist/transform

USER airflow
RUN python -m venv /opt/olist-venv \
 && /opt/olist-venv/bin/pip install --no-cache-dir -r /opt/olist/requirements/runtime.lock \
 && /opt/olist-venv/bin/pip install --no-cache-dir --no-deps /opt/olist

ENV OLIST_HOME=/opt/olist \
    OLIST_VENV=/opt/olist-venv \
    DBT_PROFILES_DIR=/opt/olist/transform
