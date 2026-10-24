{#
    DDL for tables written by applications (not by dbt) and read back as dbt sources.
    Run as an on-run-start hook so that `dbt build` never fails on a fresh database, and so
    that this DDL lives in exactly one place.
#}
{% macro create_serving_tables() %}
create schema if not exists serving;

create table if not exists serving.predictions (
    order_id          text             not null,
    model_name        text             not null,
    model_version     text             not null,
    scored_at         timestamp        not null,
    late_probability  double precision not null check (late_probability between 0 and 1),
    alert_threshold   double precision not null,
    is_alert          boolean          not null,
    created_at        timestamptz      not null default now(),
    primary key (order_id, model_name, model_version)
);

create index if not exists predictions_scored_at_idx on serving.predictions (scored_at);
{% endmacro %}
