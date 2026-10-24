-- Leakage guard for customer_n_orders_prior: recompute with a range self-join.
with o as (
    select so.order_id, so.purchased_at, c.customer_unique_id
    from {{ ref('int_orders__delivery_outcome') }} as d
    join {{ ref('stg_olist__orders') }} as so using (order_id)
    join {{ ref('stg_olist__customers') }} as c on c.customer_id = so.customer_id
),

bruteforce as (
    select a.order_id, count(b.order_id) as n_prior
    from o as a
    left join o as b
        on b.customer_unique_id = a.customer_unique_id
       and b.purchased_at < a.purchased_at
    group by a.order_id
)

select b.order_id, b.n_prior, h.customer_n_orders_prior
from bruteforce as b
join {{ ref('int_pit__customer_history') }} as h using (order_id)
where b.n_prior <> h.customer_n_orders_prior
