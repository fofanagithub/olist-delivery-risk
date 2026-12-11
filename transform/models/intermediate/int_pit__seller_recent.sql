/*
    Grain : une ligne par commande. Performance RÉCENTE du vendeur principal : retards
    connus sur les 60 derniers jours, au moment de l'achat.

    Complète `seller_late_rate_prior` (tout l'historique) : un vendeur qui se dégrade (rupture,
    changement de transporteur) n'apparaît pas dans une moyenne cumulée sur deux ans.
    Les événements « outcome » sont datés à `outcome_known_at` (pas à l'achat), comme dans la
    macro pit_outcome_history : aucune information future.
    Agrégats `count` / `sum` sur entiers : PostgreSQL les fait glisser en O(1) par ligne.
*/
with outcomes as (
    select * from {{ ref('int_orders__delivery_outcome') }}
),

order_sellers as (
    select distinct order_id, seller_id from {{ ref('stg_olist__order_items') }}
),

events as (
    select os.seller_id as k, o.outcome_known_at as event_at, 'outcome' as event_type,
           null::text as order_id, (o.delivery_outcome = 'late')::int as is_late
    from outcomes as o
    join order_sellers as os using (order_id)
    where o.delivery_outcome in ('on_time', 'late')

    union all

    select i.main_seller_id, o.purchased_at, 'prediction', o.order_id, null::int
    from outcomes as o
    join {{ ref('int_orders__items_agg') }} as i using (order_id)
),

running as (
    select
        event_type,
        order_id,
        count(*) filter (where event_type = 'outcome') over last_60d     as seller_n_outcomes_60d,
        sum(is_late) filter (where event_type = 'outcome') over last_60d as seller_n_late_60d
    from events
    window last_60d as (
        partition by k order by event_at
        range between interval '60 days' preceding and interval '1 microsecond' preceding
    )
)

select
    order_id,
    seller_n_outcomes_60d,
    coalesce(seller_n_late_60d, 0) as seller_n_late_60d
from running
where event_type = 'prediction'
