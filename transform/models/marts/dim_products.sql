-- Grain: one row per product.
select * from {{ ref('stg_olist__products') }}
