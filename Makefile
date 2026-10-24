# Olist late-delivery risk - developer entry points.
# Two ways to run everything:
#   1. Docker (recommended): `make up` then `make pipeline`.
#   2. Local Python against the Docker services: `make install` then `make local-pipeline`.

SHELL := /bin/bash
COMPOSE := docker compose
RUN := $(COMPOSE) run --rm pipeline
DBT := cd transform && DBT_PROFILES_DIR=. dbt

.DEFAULT_GOAL := help
.PHONY: help up down clean pipeline download load dbt train backtest score monitor docs \
        install lint format test test-integration local-pipeline sample

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --------------------------------------------------------------------------- Docker stack
up: ## Build and start postgres, mlflow, api and airflow
	$(COMPOSE) up -d --build postgres mlflow
	$(COMPOSE) up -d --build api airflow
	@echo "MLflow  http://localhost:5000 | Airflow http://localhost:8080 | API http://localhost:8000/docs"

down: ## Stop the stack (data volumes are kept)
	$(COMPOSE) down

clean: ## Stop the stack AND delete all data volumes
	$(COMPOSE) down -v

pipeline: ## Run the full pipeline once, step by step, in containers
	$(RUN) olist download
	$(RUN) olist load
	$(RUN) bash -c "cd transform && dbt build --exclude ml_prediction_monitoring"
	$(RUN) olist train
	$(RUN) olist backtest
	$(RUN) olist score
	$(RUN) bash -c "cd transform && dbt build --select ml_prediction_monitoring"
	curl -fsS -X POST localhost:8000/v1/model/reload -H "X-Admin-Token: $${OLIST_ADMIN_TOKEN:-change-me}" >/dev/null
	@echo "Done. Try: curl localhost:8000/v1/orders/<order_id>/risk"

# --------------------------------------------------------------------------- local Python
install: ## Create .venv with pinned dependencies (needs uv)
	uv venv --python 3.12 .venv
	uv pip install -r requirements/dev.lock
	uv pip install --no-deps -e .

download: ## Download pinned source files (checksum-verified)
	olist download
load: ## Load raw files into PostgreSQL (idempotent)
	olist load
dbt: ## Build and test the warehouse (staging -> marts -> ml)
	$(DBT) build --exclude ml_prediction_monitoring
train: ## Model selection + evaluation + registration in MLflow
	olist train
backtest: ## Monthly retraining backtest of the champion recipe
	olist backtest
score: ## Batch-score with the champion into serving.predictions
	olist score
monitor: ## Rebuild the monitoring model from predictions + outcomes
	$(DBT) build --select ml_prediction_monitoring
docs: ## Generate and serve dbt docs (lineage graph) on :8081
	$(DBT) docs generate && $(DBT) docs serve --port 8081

local-pipeline: download load dbt train backtest score monitor ## Whole pipeline, locally

# --------------------------------------------------------------------------- quality
lint: ## Static checks
	ruff check src tests airflow scripts
	ruff format --check src tests airflow scripts

format: ## Auto-format
	ruff check --fix src tests airflow scripts
	ruff format src tests airflow scripts

test: ## Unit tests (no database needed)
	pytest tests/unit

test-integration: ## Integration tests (needs PostgreSQL, see .env.example)
	pytest tests/integration -m integration

sample: ## Rebuild the small CI fixture dataset from the full raw files
	python scripts/make_sample.py --source data/raw --dest tests/fixtures/olist_sample
