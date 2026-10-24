# Data quality report

Every anomaly below is **flagged, not silently dropped**: `fct_orders` carries `dq_*` columns,
`mart_data_quality` counts them on every run, and each modelling decision that depends on one is
written down here. Figures are for the full dataset (99,441 orders).

| # | Anomaly | Volume | Where handled | Decision |
|---|---|---|---|---|
| 1 | Undelivered orders whose promised date has passed (`shipped`, `invoiced`, `processing`…) | 1,729 | `int_orders__delivery_outcome` | Labelled **late** (right-censoring). Dropping them, as delivered-only analyses do, understates the late rate: 8.41 % vs 6.77 %. |
| 2 | Hand-off to the carrier recorded *before* payment approval | 1,359 (1.4 %) | `fct_orders.dq_carrier_before_approval` | Kept and flagged; the approval timestamp is unreliable, which is one reason the prediction point is the purchase, not the approval. |
| 3 | Payment total ≠ items + freight (> 1 BRL) | 1,085 (1.1 %) | `dq_payment_mismatch` | Flagged (vouchers, instalment interest). Not used as a feature. |
| 4 | Orders without any item | 775 | `dq_missing_items` | Mostly `unavailable`/`canceled`; excluded from the feature table (nothing to score). |
| 5 | Review IDs attached to several orders | 789 IDs (814 extra rows) | `stg_olist__order_reviews` | Grain is `(review_id, order_id)`, tested unique. |
| 6 | Orders with several reviews | 547 | `is_latest_for_order` | The latest answered review is used. |
| 7 | Products without category / dimensions | 610 / 2 | `stg_olist__products` | Category `unknown`; numeric nulls left as NaN (LightGBM learns a missing direction). |
| 8 | Categories missing from the translation file | 2 (`pc_gamer`, `portateis_cozinha…`) | `stg_olist__products` | Fall back to the Portuguese name. |
| 9 | Zip prefixes with leading zeros lost (`9790` → `09790`) | all affected rows | staging | `lpad(…, 5, '0')`; regex-tested. |
| 10 | Geolocation points outside Brazil | 42 | `is_within_brazil` | Excluded from centroids; medians (not means) resist the remaining outliers. |
| 11 | Zip prefixes without any geolocation sample | 492 orders | `int_orders__geo` | State-centroid fallback, flagged `is_geo_imputed` (also a model feature). |
| 12 | Delivered to customer before hand-off to carrier | 23 | `dq_delivered_before_carrier` | Flagged; dispatch-time features ignore negative durations. |
| 13 | Status `delivered` without a delivery date | 8 | `delivery_outcome = 'unknown'` | Unlabelled: excluded from training and evaluation. |
| 14 | UTF-8 BOM in `product_category_name_translation.csv`; quoted multi-line review comments | — | loader | Header read with `utf-8-sig`; records counted with a real CSV parser (a naive line count over-counts reviews by ~5,500). |
| 15 | Upstream column typos (`product_name_lenght`) | 2 columns | raw → staging | Preserved in `raw` (faithful copy), renamed in staging. |

Timestamps are local Brazilian wall-clock times without an offset. They are kept as
`timestamp without time zone` rather than inventing an offset the data does not carry; Brazil
spans several time zones, so sub-day comparisons across states carry up to ±2 h of error, which
is immaterial for a day-granularity label.
