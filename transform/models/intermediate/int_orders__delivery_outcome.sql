/*
    Grain: one row per order purchased up to the warehouse "now" (as_of).

    Single source of truth for "was this order late?", used by both the analytics marts and
    the ML label. Two subtleties most analyses miss:

    1. Right-censoring. An order that is still undelivered once its promised date has passed
       is already late - dropping it (as "delivered only" analyses do) silently removes the
       worst cases. Orders whose promise has not expired yet are `in_flight`: unlabelled.

    2. Label availability time. The outcome becomes *known* at a precise moment: at delivery
       if on time, or at the end of the promised day if late. Training at a cutoff T may only
       use orders whose outcome was known before T (see ml_order_features).

    Deliveries recorded after as_of are treated as not yet happened, so the whole model can be
    replayed "as of" any past date.
*/
with orders as (
    select * from {{ ref('stg_olist__orders') }}
),

now_ as (
    select {{ as_of_timestamp() }} as as_of_ts
),

visible as (
    select
        o.*,
        n.as_of_ts,
        -- The promise expires at the end of the estimated calendar day.
        (o.estimated_delivery_date + 1)::timestamp                       as promise_expires_at,
        case when o.delivered_to_customer_at <= n.as_of_ts
             then o.delivered_to_customer_at end                         as delivered_at_visible
    from orders as o
    cross join now_ as n
    where o.purchased_at <= n.as_of_ts
)

select
    order_id,
    order_status,
    purchased_at,
    estimated_delivery_date,
    promise_expires_at,
    delivered_at_visible                                              as delivered_to_customer_at,
    case
        when order_status in ('canceled', 'unavailable')              then 'cancelled'
        when delivered_at_visible is not null then
            case when delivered_at_visible < promise_expires_at
                 then 'on_time' else 'late' end
        -- Status says delivered but the timestamp is missing: cannot be labelled reliably.
        when order_status = 'delivered'
             and delivered_to_customer_at is null                     then 'unknown'
        when promise_expires_at <= as_of_ts                           then 'late'
        else 'in_flight'
    end                                                               as delivery_outcome,
    case
        when order_status in ('canceled', 'unavailable')              then null
        when delivered_at_visible is not null
             and delivered_at_visible < promise_expires_at            then delivered_at_visible
        when delivered_at_visible is not null                         then promise_expires_at
        when order_status = 'delivered'
             and delivered_to_customer_at is null                     then null
        when promise_expires_at <= as_of_ts                           then promise_expires_at
    end                                                               as outcome_known_at,
    -- Positive = days late, negative = days early; null if not delivered (yet).
    (delivered_at_visible::date - estimated_delivery_date)            as delivery_delay_days,
    extract(epoch from delivered_at_visible - purchased_at) / 86400.0 as delivery_lead_days
from visible
