-- Grain: one row per raw geolocation sample (not unique: ~1M samples for ~19k prefixes).
-- Points outside Brazil's bounding box (a few dozen upstream errors, e.g. in Europe)
-- are flagged rather than silently dropped; centroids downstream use valid points only.
select
    lpad(geolocation_zip_code_prefix, 5, '0')     as zip_prefix,
    geolocation_lat::double precision             as lat,
    geolocation_lng::double precision             as lng,
    upper(trim(geolocation_state))                as state,
    geolocation_lat::double precision between -33.76 and 5.28
        and geolocation_lng::double precision between -73.99 and -34.79
                                                  as is_within_brazil
from {{ source('olist', 'geolocation') }}
