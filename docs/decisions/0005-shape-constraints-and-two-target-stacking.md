# ADR 0005 — No clock features, monotone constraints, and a (rejected) two-target stack

**Status:** accepted

## Context
Gradient boosting on drifting data fails in a specific way: it learns *which period* an order
belongs to and memorises that period's base rate, instead of transferable patterns. It also
extrapolates period-specific artefacts into the next regime.

## Decisions

### 1. No clock features
Cumulative, marketplace-wide quantities (all-time late rate, raw order volume, lane/region
outcome counts) drift monotonically with calendar time. In an intermediate run the all-time
marketplace late rate was the model's **#1 SHAP driver** — the signature of this failure. These
columns stay in the feature table (the all-time rate is the Empirical-Bayes prior of the smoothed
rates) but are not model inputs. Stationary counterparts are used instead: 30-day rates, the
in-transit ratio, and a volume *surge* ratio (last 7 days vs. the 4 weeks before), which still
captures Black Friday (×2.5) without encoding the platform's growth.

### 2. Monotone constraints (kept)
LightGBM's `advanced` monotone constraints on 18 of the 44 features whose direction is known
from the domain: a longer promise or more slack ⇒ lower risk; a worse seller / lane / region /
network track record, a longer distance, more parcels piling up at carriers, a volume surge ⇒
higher risk. Ablation on identical hyper-parameters (8-fold CV, matured labels):

| | PR-AUC lift | ROC-AUC |
|---|---|---|
| constrained (`lgbm_00`) | **2.16** | **0.695** |
| unconstrained (`lgbm_01`) | 1.95 | 0.669 |

A unit test checks the invariant on a fitted model (risk never increases with a longer promise).

### 3. Two-target stacking (implemented, evaluated, **not selected**)
"Late" is a threshold on a continuous quantity, the delay versus the promise. The `stacked`
family adds a Huber regressor of that delay (trained only on parcels *delivered* before the
cutoff) and combines `logit(p_classifier)` and the predicted delay with a 2-input logistic
regression fitted out-of-time, with **non-negative** weights (Breiman, 1996) — without the
constraint a weight flipped sign when the stacking window straddled the March 2018 regime change.
Because the stacker is linear and both learners decompose additively (TreeSHAP),
`a·SHAP_clf + b·SHAP_reg` is an exact explanation of the final log-odds (unit-tested to 1e-6).

Under a biased validation scheme it looked like a large gain (CV ROC-AUC 0.74 vs 0.67). Once
validation labels were allowed to mature (ADR 0004, correction 3) the gain disappeared
(0.696 vs 0.692). The paired one-standard-error rule therefore keeps the simpler single model.
The family stays in the search space: if the data changes, the protocol can pick it again.

### 4. Recency weighting (evaluated, no gain)
Exponential time-decay weights (half-life 180 / 365 days) did not improve CV (lift 2.13 vs 2.16).
