-- Grain: one row per order line.
select
    i.order_id,
    i.order_item_id,
    i.product_id,
    i.seller_id,
    o.purchased_at,
    o.purchased_at::date            as purchase_date,
    i.shipping_limit_at,
    i.price,
    i.freight_value,
    i.price + i.freight_value       as line_total
from {{ ref('stg_olist__order_items') }} as i
join {{ ref('stg_olist__orders') }} as o using (order_id)
