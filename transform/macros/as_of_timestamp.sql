{#
    The warehouse "now". When the `as_of` var is set (e.g. by Airflow's logical date) it wins;
    otherwise the dataset snapshot time is derived from the latest recorded event, which keeps
    every downstream computation deterministic and reproducible.
#}
{% macro as_of_timestamp() -%}
    {%- if var('as_of') is not none -%}
        timestamp '{{ var("as_of") }}'
    {%- else -%}
        (select max(ts) from (
            select max(order_purchase_timestamp::timestamp) as ts from {{ source('olist', 'orders') }}
            union all
            select max(order_delivered_customer_date::timestamp) from {{ source('olist', 'orders') }}
        ) _s)
    {%- endif -%}
{%- endmacro %}
