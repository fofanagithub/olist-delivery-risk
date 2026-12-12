# Olist delivery-risk platform

**Predicting, at checkout, which marketplace orders will arrive late — with a data pipeline
built so that no number in this README depends on information from the future.**

PostgreSQL · dbt · MLflow · Airflow · LightGBM · FastAPI · GitHub Actions

[![ci](https://github.com/fofanagithub/olist-delivery-risk/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

**Démo en français :** `.\demo.ps1` puis http://localhost:8000/demo (prédire un retard,
comprendre les données, parcourir la base). Guide : [docs/DEMO.fr.md](docs/DEMO.fr.md).
Livrables : [présentation](livrables/Presentation_Olist.pptx) et [rapport PDF](livrables/Rapport_Olist.pdf).

---

## Why this problem

On the Olist marketplace (≈100 k Brazilian orders, 2016–2018), a late parcel is the single
biggest driver of bad reviews: the average score falls from **4.29★ to 2.17★**, and
**57 %** of late orders get a 1★ review versus 6.6 % of on-time ones. If customer care knew at
checkout which orders were at risk, it could act before the promise is broken.

![Review score distribution for late vs on-time orders](reports/figures/review_score_late_vs_on_time.png)

The difficulty is that lateness is not stationary. The monthly late rate swings from **2 % to
21 %** with peak season (Black Friday 2017), a sharp February–March 2018 spike and changes in
how generous Olist's own delivery promises were (padded in June 2018, tightened in August):

![Monthly late rate, promised and actual delivery times](reports/figures/late_rate_and_promise_by_month.png)

That drift is the central constraint of the whole design: random splits, naive features and
"delivered-only" labels all produce impressive numbers that would not survive production.

## Results

Held-out test: orders purchased **June–August 2018** (18,793 orders, 4.6 % late), never used
for any decision, model refit on everything known on 2018-06-01. 95 % CIs by day-block bootstrap.

| Model | ROC-AUC | PR-AUC | Precision in top 10 % | Recall in top 10 % |
|---|---|---|---|---|
| **Selected: monotone LightGBM** | **0.693** [0.671 – 0.714] | **0.097** [0.083 – 0.113] | **10.7 %** (2.3× random) | **23.3 %** |
| Logistic regression | 0.652 | 0.076 | 9.2 % | 20.1 % |
| Seller-history heuristic | 0.494 | 0.045 | 4.7 % | 10.2 % |

* **Operationally**: with a daily quota of 10 % of orders (the assumed customer-care capacity),
  alerts catch **21 % of late orders at 2.1× the base rate**, flagging exactly 10.0 % of orders.
  A static probability threshold, by contrast, flagged 2.4 % (another run: 42 %) — calibration
  drifts, ranking does not.
* **Over time** (monthly retraining, 12 months): mean ROC-AUC 0.687 vs 0.684 for logistic
  regression and 0.542 for the heuristic. The tree model wins on the top of the ranking
  (PR lift 2.23 vs 2.02) more than on overall AUC.
* **Calibration** on the test period: ECE 0.016, Brier 0.0434. Weekly monitoring shows where it
  drifts (over-prediction in the calm June weeks, under-prediction in the late-July spike).

![Monthly backtest](reports/figures/backtest_roc_auc.png)

**Is 0.69 good?** It is an honest ceiling for a *checkout-time* prediction: most delays are caused
by events that happen afterwards (carrier incidents, strikes, weather). A model allowed to see
post-checkout information (e.g. the carrier hand-off date) or evaluated on a random split scores
much higher; neither is available or valid at checkout. The most useful results of this project
are arguably the ones that *lowered* the numbers: four flaws in my own evaluation, each of which
inflated performance, were found and fixed — see
[ADR 0004](docs/decisions/0004-evaluation-protocol.md).

![Top drivers](reports/figures/shap_importance.png)

The drivers read like an operations manual: promises tighter than the lane's or the region's
usual lead time, slow-dispatching sellers, few business days in the window, parcels piling up at
carriers.

## What is worth looking at

| | Where |
|---|---|
| **Censoring-aware label.** 1,729 orders were never delivered although their promise had expired; they are the worst late cases and the usual "delivered-only" definition drops them (true late rate 8.41 %, not 6.77 %). | [`int_orders__delivery_outcome.sql`](transform/models/intermediate/int_orders__delivery_outcome.sql), [ADR 0002](docs/decisions/0002-label-definition-and-prediction-point.md) |
| **Label-availability split.** Training at cutoff T uses only orders whose outcome was *known* at T, not merely purchased before T. | [`dataset.py`](src/olist/ml/dataset.py) |
| **Point-in-time features in SQL** (seller, lane, postal region, network, in-transit inventory) as event logs + window frames ending 1 µs before each purchase — one macro, reused five times. | [`pit_outcome_history.sql`](transform/macros/pit_outcome_history.sql), [ADR 0003](docs/decisions/0003-point-in-time-features-with-event-logs.md) |
| **Leakage is tested, not assumed.** dbt tests recompute the seller and customer histories by brute force for all 98 k orders and require exact equality; the whole warehouse can be rebuilt *as of* a past date and must still pass every test. | [`transform/tests/`](transform/tests) |
| **A 100× SQL speed-up.** Sliding-window `avg()` on `double precision` is recomputed per row (no inverse transition function); on `numeric` it slides in O(1): 178 s → 1.7 s. | [`int_pit__network_history.sql`](transform/models/intermediate/int_pit__network_history.sql) |
| **Evaluation built for drift.** 8-fold rolling-origin CV on *matured* labels (at month end only 43–67 % of labels are known, with a heavily biased late rate), PR-AUC lift as primary metric, a *paired* one-standard-error rule, a held-out test with day-block bootstrap CIs, capacity-based alerting. | [`train.py`](src/olist/ml/train.py), [ADR 0004](docs/decisions/0004-evaluation-protocol.md) |
| **Domain knowledge, tested by ablation.** No "clock" features (cumulative quantities that let trees memorise periods); monotone constraints on 18 of 44 features (+0.026 ROC-AUC in ablation); a two-target stacked model (classifier + delay regressor, non-negative out-of-time stacking) implemented, evaluated — and rejected by the selection rule once its advantage turned out to be an evaluation artefact. | [`models.py`](src/olist/ml/models.py), [`stacked.py`](src/olist/ml/stacked.py), [ADR 0005](docs/decisions/0005-shape-constraints-and-two-target-stacking.md) |
| **Reason codes per order.** The API returns the top SHAP contributions with plain-English labels; for the stacked family the decomposition stays exact through the stacker (`a·SHAP_clf + b·SHAP_reg`, tested to 1e-6). | [`test_stacked.py`](tests/unit/test_stacked.py), [`api/main.py`](src/olist/api/main.py) |
| **Production plumbing.** Contract-checked idempotent ingestion with audit log, enforced dbt contract on the feature table, MLflow registry with champion/challenger promotion, safe (skops) model serialisation, weekly monitoring with ROC-AUC computed in SQL (Mann–Whitney U with tie-corrected ranks; matches scikit-learn to 4 decimals). | [ADR 0001](docs/decisions/0001-raw-layer-as-text-with-contracts.md), [ADR 0006](docs/decisions/0006-orchestration-and-model-lifecycle.md) |

## Architecture

```mermaid
flowchart LR
    SRC[(Olist CSVs<br/>pinned commit + sha256)] -->|olist load| RAW[raw + audit]
    RAW -->|dbt| STG[staging] --> INT[intermediate<br/>point-in-time history] --> MART[marts<br/>star schema]
    INT --> FEAT[ml.ml_order_features<br/>enforced contract]
    MART --> FEAT
    FEAT -->|olist train| MLF[MLflow<br/>runs + registry]
    MLF -->|olist score| PRED[serving.predictions]
    PRED -->|dbt| MON[ml_prediction_monitoring]
    MLF --> API[FastAPI]
    FEAT --> API
    AF{{Airflow DAG}} -.orchestrates.-> RAW & STG & MLF & PRED & MON
```

Details: [docs/architecture.md](docs/architecture.md) · data defects and how each one is handled:
[docs/data_quality.md](docs/data_quality.md) · model card: [docs/model_card.md](docs/model_card.md).

## Quick start

Requirements: Docker with Compose v2, ~6 GB of RAM for the whole stack.

```bash
cp .env.example .env
make up          # PostgreSQL, MLflow (:5000), API (:8000), Airflow (:8080)
make pipeline    # download → load → dbt build → train → backtest → score → monitoring
```

Then:

```bash
curl -s localhost:8000/health
curl -s localhost:8000/v1/orders/<order_id>/risk | jq
```

The same pipeline runs from Airflow: open http://localhost:8080 and trigger
`olist_delivery_risk` (verified end to end with `airflow dags test` on Airflow 3.3.2). The full
training run (17 candidates × 8 folds) takes about 10 minutes on 2 CPU cores.

<details>
<summary>Without Docker for the Python side (Python 3.12 + <code>uv</code>)</summary>

```bash
docker compose up -d postgres mlflow
make install && source .venv/bin/activate
make local-pipeline
make test && make test-integration
make docs        # dbt documentation and lineage graph on :8081
```
</details>

### Installation notes

**PostgreSQL memory settings are required.** `docker-compose.yml` starts PostgreSQL with
`shared_buffers=512MB`, `work_mem=64MB` and `maintenance_work_mem=256MB`. If you use your own
instance instead, apply the same settings: with the default `work_mem` (4 MB), the sliding
30-day windows of `int_pit__network_history` spill to disk and the model runs for more than
9 minutes instead of about 5 seconds.

```sql
alter system set shared_buffers = '512MB';      -- needs a server restart
alter system set work_mem = '64MB';
alter system set maintenance_work_mem = '256MB';
select pg_reload_conf();
```

**Port 5432 already in use** (e.g. a local PostgreSQL): set `POSTGRES_PORT=5433` and
`OLIST_PG_PORT=5433` in `.env`.

**Windows.** `requirements/*.lock` were compiled for Linux and pin `uvloop`, which does not
build on Windows (`make install` fails with *uvloop does not support Windows*). `uvloop` is an
optional speed-up of `uvicorn`; install everything else and run the commands directly, since
the `Makefile` requires bash:

```powershell
python -m venv .venv
.venv\Scripts\activate
Get-Content requirements\dev.lock | Where-Object { $_ -notmatch '^uvloop==' } | Set-Content dev-win.lock
pip install -r dev-win.lock
pip install --no-deps -e .
```

**Smoke test on the CI sample.** Set `OLIST_DATA_DIR=tests/fixtures/olist_sample` to run the
whole pipeline on the 8 % fixture in about two minutes (`olist train --quick`).

**Measured run times** (full data, Windows 11 laptop, PostgreSQL 16 tuned as above):

| Step | Time |
|---|---|
| `olist download` + `olist load` | ~1 min |
| `dbt build` (156 nodes) | ~1 min |
| `olist train` (17 candidates × 8 folds) | ~15 min |
| `olist backtest` (12 months) | ~2 min |

## Repository layout

```
├── src/olist/
│   ├── ingestion/     contracts (pinned checksums), download, transactional COPY loader
│   ├── ml/            feature contract, splits, models, stacking, metrics, train, backtest, score
│   └── api/           FastAPI service
├── transform/         dbt project: staging → intermediate → marts → ml, macros, tests, seed
├── airflow/dags/      end-to-end DAG (Airflow 3)
├── tests/             unit (no DB) · integration (PostgreSQL) · DAG integrity (Airflow) · fixture sample
├── scripts/           fixture sampler, README figures from the marts
├── docs/              architecture, ADRs, data-quality report, model card
├── reports/           figures and metrics produced by the last training run
├── docker/, Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Testing

* **125 dbt tests**: keys, grains, relationships, ranges, row-count reconciliation between
  layers, label consistency, enforced column types, brute-force leakage checks.
* **43 pytest tests**: feature contract and unseen categories, the label-availability
  split rule, metric implementations, the monotonicity invariant on a fitted model, exact SHAP
  additivity, safe serialisation round-trip, API contract (unknown fields such as a delivery date
  are rejected), loader idempotency / schema drift / multi-line CSV records on PostgreSQL.
* **DAG integrity** tests import the DAG in a real Airflow 3.3.2 and check its topology.
* **CI** runs the whole pipeline on a referentially consistent 8 % sample of the real data,
  including a time-travel rebuild of the warehouse, a quick training run and an API smoke test.

## Limitations

* Predicting at checkout has a structural ceiling: most delays come from events after checkout
  (carrier incidents, strikes, weather). A second model at carrier hand-off is the natural
  extension.
* Calibration drifts between retrainings because base rates move a lot; alerting is therefore
  rank-based and calibration is monitored weekly. Recalibrating on the latest *matured* window
  is the next step.
* Lost parcels are labelled late but carry no delivery time; a survival model of delivery time
  would use these censored observations instead of a binary label.
* The dataset ends in 2018, so "production" here means a shadow-mode replay of June–August 2018.

## Data and licence

Data: [olist/work-at-olist-data](https://github.com/olist/work-at-olist-data) (MIT), downloaded
from a pinned commit and verified by SHA-256. Code: MIT.
