-- Grain: one row per seller.
select
    seller_id,
    lpad(seller_zip_code_prefix, 5, '0')      as seller_zip_prefix,
    lower(trim(seller_city))                  as seller_city,
    upper(trim(seller_state))                 as seller_state
from {{ source('olist', 'sellers') }}
