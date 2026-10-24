# Model card — `olist_late_delivery`

*Format after Mitchell et al., "Model Cards for Model Reporting" (FAT\* 2019).
Numbers are produced by `olist train` / `olist backtest` and stored in `reports/`.*

## Model details
* **Task**: probability that an order will be delivered after the date promised to the customer.
* **Prediction point**: checkout (`purchased_at`); every input is known at that moment.
* **Type**: LightGBM binary classifier (`lgbm_09`: 800 trees, 7 leaves, learning rate 0.03, min 200 samples per leaf, row subsampling 0.7), monotone constraints on 18 of 44 features, preceded by a deterministic feature-typing step (`FeatureFrame`). Selected among 17 candidates (heuristic, logistic regressions, 10 LightGBM configurations, 4 stacked two-target models) by 8-fold rolling-origin CV.
* **Registry**: MLflow, `models:/olist_late_delivery@champion`; the training run, data fingerprint,
  git SHA, CV table, figures and the serialised model are attached to the version.
* **Operating point**: a daily quota — the riskiest 10 % of each day's orders (assumed
  customer-care capacity). The API ranks an order against the last 14 days of batch scores. A
  static threshold (0.196, from out-of-fold scores) is kept only as a fallback.

## Intended use
* Rank today's orders so that customer care can contact the riskiest customers *before* the
  promised date (proactive message, voucher, carrier escalation).
* Feed the promise-setting team with the drivers of risk (reason codes per order).

**Out of scope**: automated decisions about sellers (the model is not a seller rating), changing
prices, or any use on marketplaces / periods it was not evaluated on.

## Training and evaluation data
Olist public dataset (Brazil, orders Sep 2016 – Oct 2018), MIT licence. Population: non-cancelled
orders with at least one item, purchased from 2017-01-01. Label: late (see ADR 0002), right-censoring
aware. Train = everything **known** on 2018-06-01 (76,790 orders); test = orders purchased
June–August 2018 (18,793 orders, 4.6 % late).

## Metrics (held-out June–August 2018, evaluated once)
| Metric | Value | Logistic regression | Heuristic |
|---|---|---|---|
| ROC-AUC | **0.693** [0.671, 0.714] | 0.652 | 0.494 |
| PR-AUC (prevalence 0.046) | **0.097** [0.083, 0.113] | 0.076 | 0.045 |
| Precision / recall in global top 10 % | 10.7 % / 23.3 % | 9.2 % / 20.1 % | 4.7 % / 10.2 % |
| Daily 10 % quota: alert rate / precision / recall | 10.0 % / 9.6 % / 20.9 % | — | — |
| Brier score | 0.0434 | 0.0457 | 0.0467 |
| Expected calibration error | 0.016 | 0.023 | 0.039 |

95 % CIs: block bootstrap over purchase days (1,000 resamples).

## Behaviour over time
Monthly retraining backtest over 12 months (Sep 2017 – Aug 2018), each month scored by a model
trained only on what was known before it: mean ROC-AUC **0.687** (range 0.629 – 0.753), PR-AUC lift
**2.23**, precision in the top 10 % **21.1 %**; logistic regression 0.684 / 2.02 / 19.3 %;
heuristic 0.542 / 1.20 / 11.4 %. Weakest months are those right after regime changes (Dec 2017,
Aug 2018). Weekly shadow-mode monitoring of the champion on June–August 2018 is in
`ml.ml_prediction_monitoring` (weekly ROC-AUC 0.57 – 0.74).

## Caveats and limitations
* **The ceiling is structural.** Lateness is largely driven by events that happen *after* checkout
  (carrier incidents, strikes, weather). At checkout the model sees only proxies (recent
  network state, lane and region history), which bounds achievable discrimination. A second
  model at carrier hand-off (more information) is the natural next step.
* **Drift.** Base rates move from 2 % to 21 % month to month; probabilities are therefore
  mis-calibrated between retrainings (over-predicted in calm June 2018, under-predicted in the
  late-July spike). Mitigations: rank-based daily alerting, weekly calibration monitoring in
  `ml_prediction_monitoring`, monthly retraining. Recency weighting and out-of-time stacking
  (which recalibrates) were evaluated and not selected.
* **Time zones.** Source timestamps carry no offset (see the data-quality report).
* **Fairness.** Features include customer state and postal region. Risk differences between
  regions reflect real logistics performance; the score must not be used to deny service or
  change prices by region.
