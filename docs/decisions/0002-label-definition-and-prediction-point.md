# ADR 0002 — Label definition, right-censoring and label-availability time

**Status:** accepted

## Context
"Late" is commonly computed as `delivered_date > estimated_date` on delivered orders only.
That definition has two flaws:
1. **Survivorship bias.** 1,729 orders were never delivered although their promise had expired
   (status `shipped`, `invoiced`, `processing`…). They are the *worst* late cases, and the
   delivered-only filter drops them: the true late rate is **8.4 %**, not 6.8 %.
2. **Look-ahead in training.** A model trained at date T can only learn from orders whose outcome
   was *known* at T. Splitting on purchase date alone puts in the training set orders bought just
   before T whose outcome arrived weeks after T — and those are disproportionately the late ones.

## Decision
* Prediction point: **checkout** (`purchased_at`). Every feature must be computable then.
* `delivery_outcome` (single source of truth: `int_orders__delivery_outcome`):
  `on_time` | `late` | `in_flight` | `cancelled` | `unknown`. Late = delivered on a calendar day
  after the promised date, **or** still undelivered when the promised day has ended.
* `outcome_known_at` = delivery time if on time; end of the promised day if late.
* Training at cutoff T uses `purchased_at < T and outcome_known_at < T` (`dataset.known_before`).
* The whole outcome model honours an `as_of` variable, so the warehouse can be rebuilt as it
  looked on any past date (tested in CI with `as_of = 2018-03-01`).

## Consequences
* Training data reproduces exactly what a production job would have seen.
* The promise is a calendar date, so "late" is evaluated at day granularity: a parcel delivered at
  23:59 on the promised day is on time.
