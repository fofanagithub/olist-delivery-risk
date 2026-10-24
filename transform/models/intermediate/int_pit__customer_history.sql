-- Grain: one row per order. Has this person (customer_unique_id) bought before?
-- Strictly-earlier purchases only (frame ends 1 microsecond before the current one).
select
    o.order_id,
    count(*) over (
        partition by c.customer_unique_id
        order by o.purchased_at
        range between unbounded preceding and interval '1 microsecond' preceding
    ) as customer_n_orders_prior
from {{ ref('int_orders__delivery_outcome') }} as o
join {{ ref('stg_olist__orders') }} as so using (order_id)
join {{ ref('stg_olist__customers') }} as c on c.customer_id = so.customer_id
