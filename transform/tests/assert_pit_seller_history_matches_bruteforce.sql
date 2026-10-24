/*
    Leakage guard for the point-in-time seller features.

    int_pit__seller_history uses an efficient event-log/window formulation. Here the same
    quantities are recomputed the slow, obvious way - a range join "outcomes of this seller
    known strictly before this purchase" - for every order. Any difference means look-ahead
    or tie leakage crept in. Returns the offending rows (expected: none).
*/
with outcomes as (
    select * from {{ ref('int_orders__delivery_outcome') }}
),

known_outcomes as (
    select distinct i.seller_id, i.order_id, o.outcome_known_at, (o.delivery_outcome = 'late')::int as is_late
    from {{ ref('stg_olist__order_items') }} as i
    join outcomes as o using (order_id)
    where o.delivery_outcome in ('on_time', 'late')
),

targets as (
    select o.order_id, o.purchased_at, a.main_seller_id
    from outcomes as o
    join {{ ref('int_orders__items_agg') }} as a using (order_id)
),

bruteforce as (
    select
        t.order_id,
        count(k.order_id)            as n_outcomes,
        coalesce(sum(k.is_late), 0)  as n_late
    from targets as t
    left join known_outcomes as k
        on k.seller_id = t.main_seller_id
       and k.outcome_known_at < t.purchased_at
    group by t.order_id
)

select b.order_id, b.n_outcomes, h.seller_n_outcomes_prior, b.n_late, h.seller_n_late_prior
from bruteforce as b
join {{ ref('int_pit__seller_history') }} as h using (order_id)
where b.n_outcomes <> h.seller_n_outcomes_prior
   or b.n_late <> h.seller_n_late_prior
