-- Grain: one row per state. Fallback location when a zip prefix has no geolocation sample.
select
    state,
    percentile_cont(0.5) within group (order by lat)   as lat,
    percentile_cont(0.5) within group (order by lng)   as lng
from {{ ref('stg_olist__geolocation') }}
where is_within_brazil
group by state
