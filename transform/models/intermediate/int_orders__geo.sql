-- Grain: one row per order with items.
-- Customer -> main-seller great-circle distance. Locations resolve to the zip-prefix centroid,
-- falling back to the state centroid for the ~0.3 % of prefixes with no geolocation sample;
-- `is_geo_imputed` records the fallback so the model (and analysts) can tell them apart.
with orders as (
    select o.order_id, c.customer_zip_prefix, c.customer_state, i.main_seller_id
    from {{ ref('stg_olist__orders') }} as o
    join {{ ref('stg_olist__customers') }} as c using (customer_id)
    join {{ ref('int_orders__items_agg') }} as i using (order_id)
),

located as (
    select
        o.order_id,
        o.customer_state,
        s.seller_state,
        coalesce(cz.lat, cs.lat)                         as customer_lat,
        coalesce(cz.lng, cs.lng)                         as customer_lng,
        coalesce(sz.lat, ss.lat)                         as seller_lat,
        coalesce(sz.lng, ss.lng)                         as seller_lng,
        (cz.zip_prefix is null or sz.zip_prefix is null) as is_geo_imputed
    from orders as o
    join {{ ref('stg_olist__sellers') }} as s on s.seller_id = o.main_seller_id
    left join {{ ref('int_geo__zip_centroids') }} as cz on cz.zip_prefix = o.customer_zip_prefix
    left join {{ ref('int_geo__state_centroids') }} as cs on cs.state = o.customer_state
    left join {{ ref('int_geo__zip_centroids') }} as sz on sz.zip_prefix = s.seller_zip_prefix
    left join {{ ref('int_geo__state_centroids') }} as ss on ss.state = s.seller_state
)

select
    *,
    customer_state = seller_state                                         as is_same_state,
    {{ haversine_km('seller_lat', 'seller_lng', 'customer_lat', 'customer_lng') }} as distance_km
from located
