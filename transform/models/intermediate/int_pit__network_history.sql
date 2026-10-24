/*
    Grain: one row per order. Marketplace-wide "logistics weather" as known at purchase time:
      * cumulative and trailing-30-day late rate (outcome events),
      * trailing-30-day average delay vs. promise and lead time (delivery events),
      * orders placed in the previous 7 days (network load) and the volume *surge* ratio
        (last 7 days vs. the 4 weeks before), which is stationary - raw volume would grow with
        the platform and act as a clock.
    Strikes, peak seasons and carrier disruptions show up here first: this is what lets the
    model react to regime shifts (Nov 2017, Feb-Mar 2018) that no static feature captures.

    Performance note: values are aggregated as `numeric`, not `double precision`, on purpose.
    PostgreSQL only provides an inverse transition function (moving-aggregate mode) for
    numeric/integer sum and avg, not for floats; with a sliding 30-day RANGE frame, float avg
    is recomputed from scratch for every row (~3 min here) while numeric avg slides in O(1)
    per row (~2 s).
*/
with outcomes as (
    select * from {{ ref('int_orders__delivery_outcome') }}
),

events as (
    select outcome_known_at as event_at, 'outcome' as event_type, null::text as order_id,
           (delivery_outcome = 'late')::int as is_late,
           null::numeric as lead_days, null::numeric as delay_days
    from outcomes
    where delivery_outcome in ('on_time', 'late')

    union all

    select delivered_to_customer_at, 'delivered', null::text, null::int,
           delivery_lead_days::numeric, delivery_delay_days::numeric
    from outcomes
    where delivery_outcome in ('on_time', 'late') and delivered_to_customer_at is not null

    union all

    select purchased_at, 'prediction', order_id, null::int,
           null::numeric, null::numeric
    from outcomes
),

running as (
    select
        event_type,
        order_id,
        count(*) filter (where event_type = 'outcome') over history         as net_n_outcomes_prior,
        sum(is_late) filter (where event_type = 'outcome') over history     as net_n_late_prior,
        count(*) filter (where event_type = 'outcome') over last_30d        as net_n_outcomes_30d,
        sum(is_late) filter (where event_type = 'outcome') over last_30d    as net_n_late_30d,
        (avg(delay_days) filter (where event_type = 'delivered') over last_30d)::double precision
                                                                            as net_avg_delay_days_30d,
        (avg(lead_days) filter (where event_type = 'delivered') over last_30d)::double precision
                                                                            as net_avg_lead_days_30d,
        count(*) filter (where event_type = 'prediction') over last_7d       as net_n_orders_7d,
        count(*) filter (where event_type = 'prediction') over last_35d      as net_n_orders_35d
    from events
    window
        history as (order by event_at
                    range between unbounded preceding and interval '1 microsecond' preceding),
        last_30d as (order by event_at
                    range between interval '30 days' preceding and interval '1 microsecond' preceding),
        last_7d as (order by event_at
                    range between interval '7 days' preceding and interval '1 microsecond' preceding),
        last_35d as (order by event_at
                    range between interval '35 days' preceding and interval '1 microsecond' preceding)
)

select
    order_id,
    net_n_outcomes_prior,
    coalesce(net_n_late_prior, 0)  as net_n_late_prior,
    net_n_outcomes_30d,
    coalesce(net_n_late_30d, 0)    as net_n_late_30d,
    net_avg_delay_days_30d,
    net_avg_lead_days_30d,
    net_n_orders_7d,
    net_n_orders_7d::numeric / nullif((net_n_orders_35d - net_n_orders_7d) / 4.0, 0) as net_volume_surge
from running
where event_type = 'prediction'
