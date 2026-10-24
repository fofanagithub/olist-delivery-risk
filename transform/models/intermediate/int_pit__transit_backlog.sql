/*
    Grain: one row per order. Parcels "in the carrier's hands" at purchase time, network-wide
    and in the customer's state - a *leading* indicator of disruption.

    Late outcomes only become known when promises expire (~3 weeks after purchase), so
    late-rate features react to a strike weeks after it starts. Parcels piling up between
    carrier hand-off and delivery are visible immediately.

    Technique: an inventory ledger. +1 when a parcel is handed to the carrier, -1 when it is
    delivered; the running sum is the in-transit stock. Parcels never delivered (lost) would
    accumulate forever and turn the feature into a clock, so they leave the ledger after
    60 days. Normalised by hand-offs over the last 14 days, the ratio approximates the
    average transit time in fortnights - comparable across seasons and volume growth.
*/
with orders as (
    select
        so.order_id,
        so.purchased_at,
        so.delivered_to_carrier_at,
        o.delivered_to_customer_at,
        c.customer_state
    from {{ ref('int_orders__delivery_outcome') }} as o
    join {{ ref('stg_olist__orders') }} as so using (order_id)
    join {{ ref('stg_olist__customers') }} as c on c.customer_id = so.customer_id
    where o.delivery_outcome <> 'cancelled'
),

dispatched as (
    select
        customer_state,
        delivered_to_carrier_at as entered_at,
        least(
            coalesce(delivered_to_customer_at, 'infinity'::timestamp),
            delivered_to_carrier_at + interval '60 days'
        )                       as left_at
    from orders
    where delivered_to_carrier_at >= purchased_at
      and delivered_to_carrier_at <= {{ as_of_timestamp() }}
),

ledger as (
    select customer_state, entered_at as event_at, 1 as delta, 1 as is_dispatch, null::text as order_id
    from dispatched
    union all
    select customer_state, left_at, -1, 0, null
    from dispatched
    where left_at <= {{ as_of_timestamp() }}
    union all
    select customer_state, purchased_at, 0, 0, order_id
    from orders
),

running as (
    select
        order_id,
        sum(delta) over net_hist                     as net_in_transit,
        sum(is_dispatch) over net_14d                as net_dispatched_14d,
        sum(delta) over state_hist                   as state_in_transit,
        sum(is_dispatch) over state_14d              as state_dispatched_14d
    from ledger
    window
        net_hist   as (order by event_at
                       range between unbounded preceding and interval '1 microsecond' preceding),
        net_14d    as (order by event_at
                       range between interval '14 days' preceding and interval '1 microsecond' preceding),
        state_hist as (partition by customer_state order by event_at
                       range between unbounded preceding and interval '1 microsecond' preceding),
        state_14d  as (partition by customer_state order by event_at
                       range between interval '14 days' preceding and interval '1 microsecond' preceding)
)

select
    order_id,
    coalesce(net_in_transit, 0)                                          as net_in_transit,
    coalesce(net_in_transit, 0)::numeric / nullif(net_dispatched_14d, 0)  as net_in_transit_ratio,
    coalesce(state_in_transit, 0)                                        as state_in_transit,
    coalesce(state_in_transit, 0)::numeric / nullif(state_dispatched_14d, 0)
                                                                         as state_in_transit_ratio
from running
where order_id is not null
