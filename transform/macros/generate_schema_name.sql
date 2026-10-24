{#
    Use the folder-level custom schema as-is (staging, intermediate, marts, ml) instead of
    dbt's default "<target_schema>_<custom_schema>". Keeps warehouse names stable and readable
    for analysts, the ML code and the API.
#}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {%- if custom_schema_name is none -%}
        {{ target.schema }}
    {%- else -%}
        {{ custom_schema_name | trim }}
    {%- endif -%}
{%- endmacro %}
