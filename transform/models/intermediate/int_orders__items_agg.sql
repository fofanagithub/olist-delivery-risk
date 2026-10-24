-- Grain: one row per order that has at least one item.
-- The "main" seller / category is the one of the most expensive line: it is the line that
-- dominates the customer's experience and, for 98.7 % of orders, the only seller anyway.
with items as (
    select
        i.*,
        p.product_category,
        p.product_weight_g,
        p.product_volume_cm3,
        row_number() over (
            partition by i.order_id
            order by i.price desc, i.order_item_id
        ) as price_rank
    from {{ ref('stg_olist__order_items') }} as i
    left join {{ ref('stg_olist__products') }} as p using (product_id)
)

select
    order_id,
    count(*)                                            as n_items,
    count(distinct product_id)                          as n_distinct_products,
    count(distinct seller_id)                           as n_sellers,
    sum(price)                                          as items_value,
    sum(freight_value)                                  as freight_value,
    sum(product_weight_g) / 1000.0                      as total_weight_kg,
    max(product_weight_g) / 1000.0                      as max_item_weight_kg,
    sum(product_volume_cm3) / 1000.0                    as total_volume_l,
    -- Deadline for the seller to hand the parcel to the carrier (latest line).
    max(shipping_limit_at)                              as shipping_limit_at,
    max(seller_id) filter (where price_rank = 1)        as main_seller_id,
    max(product_category) filter (where price_rank = 1) as main_category
from items
group by order_id
