/*
    Grain: one row per seller with at least one labelled order.
    Showcases ranking/distribution window functions: Pareto revenue share, percentile of
    lateness within the seller's state, and a shrunk (Bayesian) late rate that is fair to
    small sellers when ranking.
*/
with f as (
    select * from {{ ref('fct_orders') }}
    where delivery_outcome in ('on_time', 'late')
      and main_seller_id is not null  -- 8 labelled orders have no items (source anomaly)
),

global as (
    select avg(is_late::int)::numeric as late_rate from f
),

per_seller as (
    select
        main_seller_id                                   as seller_id,
        max(seller_state)                                as seller_state,
        count(*)                                         as n_orders,
        sum(order_value)                                 as revenue,
        sum(is_late::int)                                as n_late,
        avg(is_late::int)                                as raw_late_rate,
        avg(review_score)                                as avg_review,
        avg(seller_handling_days)                        as avg_handling_days,
        min(purchased_at)                                as first_order_at,
        max(purchased_at)                                as last_order_at
    from f
    group by main_seller_id
)

select
    s.*,
    round({{ smoothed_rate('s.n_late', 's.n_orders', 'g.late_rate') }}, 4)    as shrunk_late_rate,
    -- Pareto: cumulative share of total revenue when sellers are sorted by revenue.
    round(sum(s.revenue) over (order by s.revenue desc, s.seller_id
                               rows between unbounded preceding and current row)
          / sum(s.revenue) over (), 4)                                       as cumulative_revenue_share,
    rank() over (order by s.revenue desc)                                    as revenue_rank,
    round(percent_rank() over (
        partition by s.seller_state
        order by {{ smoothed_rate('s.n_late', 's.n_orders', 'g.late_rate') }}
    )::numeric, 3)                                                           as late_rate_pct_rank_in_state
from per_seller as s
cross join global as g
