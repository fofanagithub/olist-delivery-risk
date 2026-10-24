# ADR 0004 — Evaluation protocol under strong drift

**Status:** accepted (after four corrections, documented below)

## Context
The monthly late rate moves between 2 % and 21 % (peak season, a sharp
February–March 2018 spike, promise-policy changes). A random split would leak regime information across folds and overstate performance.
A single validation month is too noisy to choose a model.

## Decision
1. **Rolling-origin selection on matured labels.** 8 monthly folds (Sep 2017 → Apr 2018). For each
   fold the model is trained on `known_before(fold_start)` and evaluated on the orders purchased
   that month, with the labels known **one month after the fold ends** (`LABEL_MATURITY`). The
   last fold therefore ends two months before the test start.
2. **Primary metric: mean PR-AUC lift** (PR-AUC / prevalence) — plain PR-AUC averages would be
   dominated by high-prevalence months. ROC-AUC, Brier and ECE are reported alongside.
3. **Paired one-standard-error rule** (after Hastie, Tibshirani & Friedman): a candidate is
   indistinguishable from the best if its mean per-fold gap is within one standard error *of the
   paired differences*; among those, the simplest wins. Pairing removes the variance shared by all
   models (a strike month is hard for everyone).
4. **Held-out test**: June–August 2018, evaluated once per training run, after refitting on
   everything known on 2018-06-01; 95 % confidence intervals by **block bootstrap over purchase
   days** (orders of the same day share weather, carriers and strikes).
5. **Alerting is a daily quota** (the riskiest 10 % of each day's orders), not a probability
   threshold — see below.
6. Baselines on the same protocol: a seller-history heuristic and a regularised logistic
   regression.

## How the protocol evolved — and why each change was made
Each correction below was found by *diagnosing* a result, not by chasing a better test score.
Test-period numbers of intermediate runs were seen along the way; they are reported here for
transparency and were never used to choose between models.

| # | Problem found | Symptom | Fix | Effect on the conclusion |
|---|---|---|---|---|
| 1 | Unpaired 1-SE rule: fold-to-fold variance so wide that *every* candidate qualified | the rule selected by simplicity alone | paired differences | selection became meaningful |
| 2 | **Clock features** (cumulative marketplace late rate, raw volume, cumulative counts) | the all-time marketplace late rate was the model's #1 SHAP driver | removed; replaced by stationary versions (ADR 0005) | single LightGBM models lost their apparent CV edge (lift 4.3 → 2.8): it came from recognising periods |
| 3 | **Immature validation labels**: folds were scored with the labels known at the fold's end | at month end only 43–67 % of labels are known and their late rate is 0.7–13 % instead of 6–21 % (fast on-time parcels resolve first) | evaluate on labels matured one extra month; gap the stacker's fitting window the same way | the two-target stacked model's apparent advantage (CV ROC-AUC 0.74 vs 0.67) **vanished** (0.696 vs 0.692): it had learnt the bias it was evaluated on |
| 4 | **Static alert threshold** taken from out-of-fold scores | flagged 42 % of test orders in one run, 2.4 % in the final one, for a 10 % target | daily rank-based quota; the API ranks against the last 14 days of scores | alert volume now matches capacity (10.0 %) |

The final run selected a single monotone-constrained LightGBM (`lgbm_09`); the stacked model is
statistically indistinguishable and more complex, so the parsimony rule rejects it.
