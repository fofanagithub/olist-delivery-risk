{#
    Point-in-time delivery history of an arbitrary entity (seller, lane, zip region...).

    For each purchase, aggregates the delivery history of the entity it belongs to, using only
    information observable strictly before the purchase. Built as an event log + running
    window aggregates (one pass, O(n log n)) instead of a range self-join (O(n^2) worst case).

    Two event kinds are needed because two different facts become known at different times:
      * `outcome`   at outcome_known_at          -> late / on time
                    (for a late parcel this is the end of the promised day, often days before
                     the parcel actually arrives),
      * `delivered` at delivered_to_customer_at  -> actual lead time and delay vs promise.
    Folding the lead time into the `outcome` event would leak: at promise expiry, how late the
    parcel will finally be is still unknown.

    Args:
        outcome_keys:    SQL returning (order_id, k): entity(ies) whose history an order feeds.
        prediction_keys: SQL returning (order_id, k): entity an order is scored against.
        prefix:          output column prefix.
#}
{% macro pit_outcome_history(outcome_keys, prediction_keys, prefix) %}
with outcomes as (
    select * from {{ ref('int_orders__delivery_outcome') }}
),

outcome_keys as ({{ outcome_keys }}),
prediction_keys as ({{ prediction_keys }}),

events as (
    select k.k, o.outcome_known_at as event_at, 'outcome' as event_type, null::text as order_id,
           (o.delivery_outcome = 'late')::int as is_late,
           null::double precision as lead_days, null::double precision as delay_days
    from outcomes as o
    join outcome_keys as k using (order_id)
    where o.delivery_outcome in ('on_time', 'late')

    union all

    select k.k, o.delivered_to_customer_at, 'delivered', null::text, null::int,
           o.delivery_lead_days::double precision, o.delivery_delay_days::double precision
    from outcomes as o
    join outcome_keys as k using (order_id)
    where o.delivery_outcome in ('on_time', 'late')
      and o.delivered_to_customer_at is not null

    union all

    select k.k, o.purchased_at, 'prediction', o.order_id, null::int,
           null::double precision, null::double precision
    from outcomes as o
    join prediction_keys as k using (order_id)
),

running as (
    select
        event_type,
        order_id,
        count(*) filter (where event_type = 'outcome') over history      as n_outcomes,
        sum(is_late) filter (where event_type = 'outcome') over history  as n_late,
        count(*) filter (where event_type = 'delivered') over history    as n_delivered,
        avg(lead_days) filter (where event_type = 'delivered') over history  as avg_lead_days,
        avg(delay_days) filter (where event_type = 'delivered') over history as avg_delay_days
    from events
    window history as (
        partition by k order by event_at
        range between unbounded preceding and interval '1 microsecond' preceding
    )
)

select
    order_id,
    n_outcomes              as {{ prefix }}_n_outcomes_prior,
    coalesce(n_late, 0)     as {{ prefix }}_n_late_prior,
    n_delivered             as {{ prefix }}_n_delivered_prior,
    avg_lead_days           as {{ prefix }}_avg_lead_days_prior,
    avg_delay_days          as {{ prefix }}_avg_delay_days_prior
from running
where event_type = 'prediction'
{% endmacro %}
