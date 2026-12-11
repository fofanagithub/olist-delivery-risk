{{ config(
    post_hook=[
        "create index if not exists ml_order_features_purchased_at_idx on {{ this }} (purchased_at)",
        "create index if not exists ml_order_features_known_at_idx on {{ this }} (outcome_known_at)",
        "analyze {{ this }}"
    ]
) }}

/*
    Grain: one row per non-cancelled order with items. The ML feature store table.

    Prediction point: the purchase (checkout) moment. Every feature is computable at
    `purchased_at`; history features come from the int_pit__* point-in-time models.
    The label `is_late` and its availability time `outcome_known_at` travel with the row so
    that training code can apply the "label known before cutoff" rule:

        train at cutoff T  =  rows with outcome_known_at < T

    Rate features are Empirical-Bayes smoothed toward the marketplace-wide late rate *as known
    at that moment* (never toward a global constant computed on the full dataset, which would
    leak future information).
*/
with outcome as (select * from {{ ref('int_orders__delivery_outcome') }}),
items        as (select * from {{ ref('int_orders__items_agg') }}),
payments     as (select * from {{ ref('int_orders__payments_agg') }}),
geo          as (select * from {{ ref('int_orders__geo') }}),
seller       as (select * from {{ ref('int_pit__seller_history') }}),
lane         as (select * from {{ ref('int_pit__lane_history') }}),
network      as (select * from {{ ref('int_pit__network_history') }}),
customer     as (select * from {{ ref('int_pit__customer_history') }}),
region       as (select * from {{ ref('int_pit__region_history') }}),
backlog      as (select * from {{ ref('int_pit__transit_backlog') }}),
category     as (select * from {{ ref('int_pit__category_history') }}),
seller_rec   as (select * from {{ ref('int_pit__seller_recent') }}),
calendar     as (select date_day, business_day_index from {{ ref('dim_date') }}),

joined as (
    select
        o.order_id,
        o.purchased_at,
        o.outcome_known_at,
        o.delivery_outcome,
        o.delivered_to_customer_at,
        o.delivery_delay_days,
        o.estimated_delivery_date,
        i.n_items,
        i.n_distinct_products,
        i.n_sellers,
        i.items_value,
        i.freight_value,
        i.total_weight_kg,
        i.max_item_weight_kg,
        i.total_volume_l,
        i.shipping_limit_at,
        i.main_category,
        p.n_payments,
        p.max_installments,
        p.main_payment_type,
        p.uses_voucher,
        g.customer_state,
        g.seller_state,
        g.is_same_state,
        g.distance_km,
        g.is_geo_imputed,
        s.seller_n_orders_prior,
        s.seller_n_outcomes_prior,
        s.seller_n_late_prior,
        s.seller_avg_dispatch_days_prior,
        s.seller_n_orders_7d,
        s.seller_avg_lead_days_prior,
        s.seller_avg_delay_days_prior,
        l.lane_n_outcomes_prior,
        l.lane_n_late_prior,
        l.lane_avg_lead_days_prior,
        l.lane_avg_delay_days_prior,
        r.region_n_outcomes_prior,
        r.region_n_late_prior,
        r.region_avg_lead_days_prior,
        r.region_avg_delay_days_prior,
        n.net_avg_delay_days_30d,
        n.net_avg_lead_days_30d,
        b.net_in_transit_ratio,
        b.state_in_transit_ratio,
        cal_e.business_day_index - cal_p.business_day_index                 as promised_business_days,
        n.net_n_outcomes_prior,
        n.net_n_late_prior,
        n.net_n_outcomes_30d,
        n.net_n_late_30d,
        n.net_n_orders_7d,
        n.net_volume_surge,
        c.customer_n_orders_prior,
        sr.seller_n_outcomes_60d,
        sr.seller_n_late_60d,
        ct.category_n_outcomes_prior,
        ct.category_n_late_prior,
        ct.category_avg_lead_days_prior,
        n.net_n_late_prior::numeric / nullif(n.net_n_outcomes_prior, 0) as net_late_rate_prior
    from outcome as o
    join items as i using (order_id)
    join geo as g using (order_id)
    join seller as s using (order_id)
    join lane as l using (order_id)
    join network as n using (order_id)
    join customer as c using (order_id)
    join region as r using (order_id)
    join backlog as b using (order_id)
    join category as ct using (order_id)
    join seller_rec as sr using (order_id)
    join calendar as cal_p on cal_p.date_day = o.purchased_at::date
    join calendar as cal_e on cal_e.date_day = o.estimated_delivery_date
    left join payments as p using (order_id)
    where o.delivery_outcome <> 'cancelled'
)

select
    -- keys, time, label
    order_id::text                                                       as order_id,
    purchased_at::timestamp                                              as purchased_at,
    outcome_known_at::timestamp                                          as outcome_known_at,
    delivery_outcome::text                                               as delivery_outcome,
    (case delivery_outcome when 'late' then true when 'on_time' then false end)::boolean
                                                                         as is_late,
    -- Auxiliary target (label side, never a feature): delay vs. promise in days, known only
    -- once delivered. Used by the delay-regression stage of the model.
    delivered_to_customer_at::timestamp                                  as delivered_at,
    delivery_delay_days::integer                                         as delivery_delay_days,

    -- basket
    n_items::integer                                                     as n_items,
    n_distinct_products::integer                                         as n_distinct_products,
    n_sellers::integer                                                   as n_sellers,
    items_value::double precision                                        as items_value,
    freight_value::double precision                                      as freight_value,
    (freight_value / nullif(items_value, 0))::double precision           as freight_ratio,
    total_weight_kg::double precision                                    as total_weight_kg,
    max_item_weight_kg::double precision                                 as max_item_weight_kg,
    total_volume_l::double precision                                     as total_volume_l,
    main_category::text                                                  as main_category,

    -- payment
    coalesce(main_payment_type, 'unknown')::text                         as main_payment_type,
    n_payments::integer                                                  as n_payments,
    max_installments::integer                                            as max_installments,
    coalesce(uses_voucher, false)::boolean                               as uses_voucher,

    -- calendar & promise
    extract(hour from purchased_at)::integer                             as purchase_hour,
    extract(isodow from purchased_at)::integer                           as purchase_dow,
    (estimated_delivery_date - purchased_at::date)::integer              as promised_days,
    promised_business_days::integer                                      as promised_business_days,
    -- weekends + national holidays inside the promise window: carriers don't deliver then
    ((estimated_delivery_date - purchased_at::date) - promised_business_days)::integer
                                                                         as promised_non_business_days,
    (extract(epoch from shipping_limit_at - purchased_at) / 86400.0)::double precision
                                                                         as seller_deadline_days,

    -- geography
    customer_state::text                                                 as customer_state,
    seller_state::text                                                   as seller_state,
    is_same_state::boolean                                               as is_same_state,
    distance_km::double precision                                        as distance_km,
    is_geo_imputed::boolean                                              as is_geo_imputed,

    -- seller history (point-in-time)
    seller_n_orders_prior::integer                                       as seller_n_orders_prior,
    seller_n_outcomes_prior::integer                                     as seller_n_outcomes_prior,
    ({{ smoothed_rate('seller_n_late_prior', 'seller_n_outcomes_prior', 'net_late_rate_prior') }})::double precision
                                                                         as seller_late_rate_prior,
    seller_avg_dispatch_days_prior::double precision                     as seller_avg_dispatch_days_prior,
    seller_n_orders_7d::integer                                          as seller_n_orders_7d,
    seller_avg_delay_days_prior::double precision                        as seller_avg_delay_days_prior,

    -- lane history (point-in-time)
    lane_n_outcomes_prior::integer                                       as lane_n_outcomes_prior,
    ({{ smoothed_rate('lane_n_late_prior', 'lane_n_outcomes_prior', 'net_late_rate_prior') }})::double precision
                                                                         as lane_late_rate_prior,
    lane_avg_lead_days_prior::double precision                           as lane_avg_lead_days_prior,
    lane_avg_delay_days_prior::double precision                          as lane_avg_delay_days_prior,
    -- Slack of the promise vs. what this lane has actually needed so far. The single most
    -- direct expression of "is this promise realistic?".
    ((estimated_delivery_date - purchased_at::date) - lane_avg_lead_days_prior)::double precision
                                                                         as promise_slack_vs_lane_days,

    -- customer postal-region history (point-in-time)
    region_n_outcomes_prior::integer                                     as region_n_outcomes_prior,
    ({{ smoothed_rate('region_n_late_prior', 'region_n_outcomes_prior', 'net_late_rate_prior') }})::double precision
                                                                         as region_late_rate_prior,
    region_avg_delay_days_prior::double precision                        as region_avg_delay_days_prior,
    ((estimated_delivery_date - purchased_at::date) - region_avg_lead_days_prior)::double precision
                                                                         as promise_slack_vs_region_days,

    -- marketplace context (point-in-time)
    net_late_rate_prior::double precision                                as net_late_rate_prior,
    (net_n_late_30d::numeric / nullif(net_n_outcomes_30d, 0))::double precision
                                                                         as net_late_rate_30d,
    net_avg_delay_days_30d::double precision                             as net_avg_delay_days_30d,
    ((estimated_delivery_date - purchased_at::date) - net_avg_lead_days_30d)::double precision
                                                                         as promise_slack_vs_network_days,
    net_n_orders_7d::integer                                             as net_n_orders_7d,
    net_volume_surge::double precision                                   as net_volume_surge,
    net_in_transit_ratio::double precision                               as net_in_transit_ratio,
    state_in_transit_ratio::double precision                             as state_in_transit_ratio,

    -- customer
    customer_n_orders_prior::integer                                     as customer_n_orders_prior,

    -- ---- Feature engineering (v2) : toutes calculables au moment de l'achat ----------------
    -- Marge de la promesse par rapport au délai habituel de CE vendeur (null : vendeur sans
    -- livraison connue ; LightGBM apprend une direction pour les valeurs manquantes).
    ((estimated_delivery_date - purchased_at::date) - seller_avg_lead_days_prior)::double precision
                                                                         as promise_slack_vs_seller_days,
    -- Temps laissé au transporteur après la date limite d'expédition du vendeur.
    ((estimated_delivery_date - purchased_at::date)
        - extract(epoch from shipping_limit_at - purchased_at) / 86400.0)::double precision
                                                                         as carrier_window_days,
    -- Le vendeur expédie-t-il d'habitude avant sa date limite ? (> 0 = marge)
    (extract(epoch from shipping_limit_at - purchased_at) / 86400.0
        - seller_avg_dispatch_days_prior)::double precision              as dispatch_slack_days,
    -- Taux de retard récent (60 j) du vendeur, lissé vers le taux du réseau sur 30 j.
    ({{ smoothed_rate('seller_n_late_60d', 'seller_n_outcomes_60d',
        'coalesce(net_n_late_30d::numeric / nullif(net_n_outcomes_30d, 0), net_late_rate_prior)') }})::double precision
                                                                         as seller_late_rate_60d,
    -- Historique de retard de la catégorie principale, lissé vers le taux du réseau.
    ({{ smoothed_rate('category_n_late_prior', 'category_n_outcomes_prior', 'net_late_rate_prior') }})::double precision
                                                                         as category_late_rate_prior,
    ((estimated_delivery_date - purchased_at::date) - category_avg_lead_days_prior)::double precision
                                                                         as promise_slack_vs_category_days
from joined
