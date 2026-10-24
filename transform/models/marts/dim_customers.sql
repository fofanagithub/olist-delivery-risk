-- Grain: one row per person (customer_unique_id), with lifetime aggregates.
with c as (
    select * from {{ ref('stg_olist__customers') }}
),

orders as (
    select c.customer_unique_id, o.purchased_at, c.customer_zip_prefix, c.customer_city, c.customer_state
    from {{ ref('stg_olist__orders') }} as o
    join c using (customer_id)
),

latest_address as (
    select distinct on (customer_unique_id)
        customer_unique_id, customer_zip_prefix, customer_city, customer_state
    from orders
    order by customer_unique_id, purchased_at desc
)

select
    a.customer_unique_id,
    a.customer_zip_prefix,
    a.customer_city,
    a.customer_state,
    min(o.purchased_at)                 as first_purchase_at,
    max(o.purchased_at)                 as last_purchase_at,
    count(*)                            as n_orders,
    count(*) > 1                        as is_repeat_customer
from latest_address as a
join orders as o using (customer_unique_id)
group by 1, 2, 3, 4
