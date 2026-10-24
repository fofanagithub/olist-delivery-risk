# MLflow tracking server + model registry, backed by PostgreSQL, serving artifacts itself
# (clients never need direct access to the artifact volume).
FROM python:3.12-slim
ARG MLFLOW_VERSION=3.17.2
RUN pip install --no-cache-dir "mlflow==${MLFLOW_VERSION}" "psycopg[binary]>=3.2,<4" \
 && useradd --create-home --uid 10001 mlflow && mkdir -p /mlartifacts && chown mlflow /mlartifacts
USER mlflow
EXPOSE 5000
