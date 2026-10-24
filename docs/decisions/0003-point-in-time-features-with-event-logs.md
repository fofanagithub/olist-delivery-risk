# ADR 0003 — Point-in-time features as event logs + window functions

**Status:** accepted

## Context
The strongest signals are historical: how late has this seller / lane / postal region / the whole
marketplace been *recently*? Computing them naively (`group by seller` over the full table) leaks
the future; computing them correctly with a self-join ("orders of the same seller before this
one") is O(n²) in the worst case and is easy to get subtly wrong.

## Decision
Every history feature is computed from an **event log**: one row per fact *at the moment it
becomes known* (`outcome` at `outcome_known_at`, `delivered` at delivery time, `dispatch` at
carrier hand-off, `prediction` at checkout), then running window aggregates with a frame that
ends strictly before the current row:

```sql
range between unbounded preceding and interval '1 microsecond' preceding
```

The pattern is factored into the `pit_outcome_history` macro (seller, lane, postal region) and
reused for network-wide features and an in-transit **inventory ledger** (+1 at hand-off, −1 at
delivery → parcels currently with the carrier, a leading indicator of disruptions).

Two subtleties are handled explicitly:
* a late order's *label* is known at promise expiry, but its *delay value* only at delivery —
  they are separate events, otherwise the delay would leak;
* lost parcels leave the in-transit ledger after 60 days, otherwise the ledger becomes a clock.

## Verification
`tests/assert_pit_*_matches_bruteforce.sql` recompute seller and customer histories the slow,
obvious way (range joins) for **every** order and require exact equality.

## Performance note
Sliding-window `avg()` over `double precision` has no inverse transition function in
PostgreSQL, so a 30-day RANGE frame recomputes the aggregate for each row. Casting to `numeric`
(which supports moving-aggregate mode) took `int_pit__network_history` from **178 s to 1.7 s**.
