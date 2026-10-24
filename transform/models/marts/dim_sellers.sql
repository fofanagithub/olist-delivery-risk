-- Grain: one row per seller.
select
    s.seller_id,
    s.seller_zip_prefix,
    s.seller_city,
    s.seller_state,
    z.lat as seller_lat,
    z.lng as seller_lng
from {{ ref('stg_olist__sellers') }} as s
left join {{ ref('int_geo__zip_centroids') }} as z on z.zip_prefix = s.seller_zip_prefix
