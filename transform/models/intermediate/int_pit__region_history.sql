/*
    Grain: one row per order. Point-in-time delivery history of the customer's postal region
    (first 3 digits of the CEP, ~900 regions). Last-mile performance of the carrier varies
    strongly below the state level (metropolitan cores vs. outskirts vs. interior).
*/
{% set keys %}
    select o.order_id, left(c.customer_zip_prefix, 3) as k
    from {{ ref('stg_olist__orders') }} as o
    join {{ ref('stg_olist__customers') }} as c using (customer_id)
{% endset %}
{{ pit_outcome_history(outcome_keys=keys, prediction_keys=keys, prefix="region") }}
