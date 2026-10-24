-- Grain: one row per customer_id (which Olist generates per order).
select
    customer_id,
    customer_unique_id,
    -- Leading zeros were lost upstream for some prefixes ("9790" means "09790").
    lpad(customer_zip_code_prefix, 5, '0')    as customer_zip_prefix,
    lower(trim(customer_city))                as customer_city,
    upper(trim(customer_state))               as customer_state
from {{ source('olist', 'customers') }}
