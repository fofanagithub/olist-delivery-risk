-- Grain: one row per product. Fixes the upstream "lenght" typos and attaches the English
-- category; the two categories missing from the translation file keep their Portuguese name.
with products as (
    select * from {{ source('olist', 'products') }}
),

translation as (
    select * from {{ source('olist', 'product_category_translation') }}
)

select
    p.product_id,
    coalesce(
        t.product_category_name_english,
        p.product_category_name,
        'unknown'
    )                                          as product_category,
    p.product_category_name                    as product_category_pt,
    p.product_name_lenght::int                 as product_name_length,
    p.product_description_lenght::int          as product_description_length,
    p.product_photos_qty::int                  as product_photos_qty,
    p.product_weight_g::numeric                as product_weight_g,
    p.product_length_cm::numeric               as product_length_cm,
    p.product_height_cm::numeric               as product_height_cm,
    p.product_width_cm::numeric                as product_width_cm,
    p.product_length_cm::numeric
        * p.product_height_cm::numeric
        * p.product_width_cm::numeric          as product_volume_cm3
from products as p
left join translation as t
    on t.product_category_name = p.product_category_name
