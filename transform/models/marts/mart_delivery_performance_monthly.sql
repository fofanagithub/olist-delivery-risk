-- Grain: one row per purchase month. Delivery KPIs and their impact on satisfaction.
with f as (
    select * from {{ ref('fct_orders') }}
    where delivery_outcome in ('on_time', 'late')
)

select
    date_trunc('month', purchased_at)::date                                as purchase_month,
    count(*)                                                               as n_orders_labelled,
    count(*) filter (where is_late)                                        as n_late,
    round(avg(is_late::int), 4)                                            as late_rate,
    round(avg(promised_lead_days), 1)                                      as avg_promised_days,
    round(percentile_cont(0.5) within group (order by delivery_lead_days)::numeric, 1)
                                                                           as p50_delivery_days,
    round(percentile_cont(0.9) within group (order by delivery_lead_days)::numeric, 1)
                                                                           as p90_delivery_days,
    -- Promise "slack": how much earlier than promised the median parcel arrives.
    round(percentile_cont(0.5) within group (order by -delivery_delay_days)::numeric, 1)
                                                                           as p50_days_early,
    round(avg(review_score) filter (where not is_late), 2)                 as avg_review_on_time,
    round(avg(review_score) filter (where is_late), 2)                     as avg_review_late,
    round(avg((review_score <= 2)::int) filter (where is_late), 3)         as share_bad_reviews_late,
    round(avg((review_score <= 2)::int) filter (where not is_late), 3)     as share_bad_reviews_on_time
from f
group by 1
order by 1
