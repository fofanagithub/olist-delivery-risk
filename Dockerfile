# syntax=docker/dockerfile:1.7
# Application image: the `olist` CLI (ingestion, training, scoring), dbt and the API.
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DBT_PROFILES_DIR=/app/transform

# libgomp1: OpenMP runtime required by LightGBM.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (cached layer), from the lock file for reproducible builds.
COPY requirements/runtime.lock requirements/runtime.lock
RUN pip install -r requirements/runtime.lock

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY transform ./transform

RUN useradd --create-home --uid 10001 app && mkdir -p /app/data/raw /app/reports && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/health', timeout=2).status != 200)"

CMD ["uvicorn", "olist.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
