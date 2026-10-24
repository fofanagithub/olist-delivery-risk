-- Grain: one row per 5-digit zip prefix.
-- The median (not the mean) of the samples is used: it is robust to the mis-geocoded points
-- that remain inside Brazil's bounding box.
select
    zip_prefix,
    percentile_cont(0.5) within group (order by lat)   as lat,
    percentile_cont(0.5) within group (order by lng)   as lng,
    count(*)                                           as n_samples
from {{ ref('stg_olist__geolocation') }}
where is_within_brazil
group by zip_prefix
