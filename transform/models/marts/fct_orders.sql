/*
    Grain: one row per order. The central analytics fact table.
    Data-quality anomalies are *flagged* (dq_*) rather than filtered, so every consumer can
    decide - and so the anomalies themselves can be monitored (see mart_data_quality).
*/
with orders as (
    select * from {{ ref('stg_olist__orders') }}
),

reviews as (
    select order_id, review_score
    from {{ ref('stg_olist__order_reviews') }}
    where is_latest_for_order
)

select
    o.order_id,
    c.customer_unique_id,
    o.customer_id,
    i.main_seller_id,
    o.order_status,
    o.purchased_at,
    o.purchased_at::date                                              as purchase_date,
    o.approved_at,
    o.delivered_to_carrier_at,
    d.delivered_to_customer_at,
    o.estimated_delivery_date,

    -- delivery performance
    d.delivery_outcome,
    case d.delivery_outcome when 'late' then true when 'on_time' then false end as is_late,
    d.outcome_known_at,
    d.delivery_delay_days,
    d.delivery_lead_days,
    o.estimated_delivery_date - o.purchased_at::date                  as promised_lead_days,
    extract(epoch from o.approved_at - o.purchased_at) / 3600.0       as approval_hours,
    extract(epoch from o.delivered_to_carrier_at - o.approved_at) / 86400.0
                                                                      as seller_handling_days,
    extract(epoch from d.delivered_to_customer_at - o.delivered_to_carrier_at) / 86400.0
                                                                      as carrier_transit_days,

    -- basket & payment
    i.n_items,
    i.n_sellers,
    i.items_value,
    i.freight_value,
    i.items_value + i.freight_value                                   as order_value,
    i.main_category,
    p.payment_value,
    p.main_payment_type,
    p.max_installments,

    -- geography
    g.customer_state,
    g.seller_state,
    g.distance_km,

    -- satisfaction
    r.review_score,

    -- data-quality flags
    o.delivered_to_carrier_at < o.approved_at                         as dq_carrier_before_approval,
    d.delivered_to_customer_at < o.delivered_to_carrier_at            as dq_delivered_before_carrier,
    i.order_id is null                                                as dq_missing_items,
    p.order_id is null                                                as dq_missing_payment,
    abs(coalesce(p.payment_value, 0) - coalesce(i.items_value + i.freight_value, 0)) > 1.00
                                                                      as dq_payment_mismatch,
    coalesce(g.is_geo_imputed, false)                                 as dq_geo_imputed,
    d.delivery_outcome = 'unknown'                                    as dq_delivered_without_date
from orders as o
join {{ ref('int_orders__delivery_outcome') }} as d using (order_id)
join {{ ref('stg_olist__customers') }} as c using (customer_id)
left join {{ ref('int_orders__items_agg') }} as i using (order_id)
left join {{ ref('int_orders__payments_agg') }} as p using (order_id)
left join {{ ref('int_orders__geo') }} as g using (order_id)
left join reviews as r using (order_id)
