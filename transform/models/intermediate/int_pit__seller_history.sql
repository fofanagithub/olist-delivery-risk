/*
    Grain: one row per order: its main seller's history *as known at purchase time*.

    Delivery history comes from the generic event-log macro `pit_outcome_history` (an order
    feeds the history of every seller in it; it is scored against its main seller).
    Two seller-specific signals are added with the same technique:
      * dispatch speed: a `dispatch` event fires when a parcel is handed to the carrier,
      * workload: orders received in the previous 7 days.

    History is keyed on when facts became *known*, not on when earlier orders were *placed*:
    an order bought yesterday whose parcel is still travelling must not count as "on time".
    Guarded by tests/assert_pit_seller_history_matches_bruteforce.sql.
*/
with delivery_history as (
    {{ pit_outcome_history(
        outcome_keys="select distinct order_id, seller_id as k from " ~ ref('stg_olist__order_items'),
        prediction_keys="select order_id, main_seller_id as k from " ~ ref('int_orders__items_agg'),
        prefix="seller"
    ) }}
),

outcomes as (
    select * from {{ ref('int_orders__delivery_outcome') }}
),

order_sellers as (
    select distinct order_id, seller_id from {{ ref('stg_olist__order_items') }}
),

events as (
    select
        os.seller_id,
        so.delivered_to_carrier_at                   as event_at,
        'dispatch'                                   as event_type,
        null::text                                   as order_id,
        extract(epoch from so.delivered_to_carrier_at - so.purchased_at) / 86400.0
                                                     as dispatch_days
    from order_sellers as os
    join {{ ref('stg_olist__orders') }} as so using (order_id)
    join outcomes as o using (order_id)      -- restricts to orders visible as of `as_of`
    where so.delivered_to_carrier_at >= so.purchased_at
      and so.delivered_to_carrier_at <= {{ as_of_timestamp() }}
      and o.order_status not in ('canceled', 'unavailable')

    union all

    select i.main_seller_id, o.purchased_at, 'prediction', o.order_id, null::double precision
    from outcomes as o
    join {{ ref('int_orders__items_agg') }} as i using (order_id)
),

running as (
    select
        event_type,
        order_id,
        avg(dispatch_days) filter (where event_type = 'dispatch') over history
                                                                   as seller_avg_dispatch_days_prior,
        count(*) filter (where event_type = 'prediction') over history
                                                                   as seller_n_orders_prior,
        count(*) filter (where event_type = 'prediction') over last_7d
                                                                   as seller_n_orders_7d
    from events
    window
        history as (
            partition by seller_id order by event_at
            range between unbounded preceding and interval '1 microsecond' preceding
        ),
        last_7d as (
            partition by seller_id order by event_at
            range between interval '7 days' preceding and interval '1 microsecond' preceding
        )
)

select
    r.order_id,
    r.seller_n_orders_prior,
    r.seller_n_orders_7d,
    r.seller_avg_dispatch_days_prior,
    h.seller_n_outcomes_prior,
    h.seller_n_late_prior,
    h.seller_n_delivered_prior,
    h.seller_avg_lead_days_prior,
    h.seller_avg_delay_days_prior
from running as r
join delivery_history as h using (order_id)
where r.event_type = 'prediction'
