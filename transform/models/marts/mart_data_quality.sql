-- Grain: one row per data-quality check. Counts of flagged orders; monitored over time.
with f as (select * from {{ ref('fct_orders') }})

select check_name, n_flagged, round(n_flagged::numeric / n_total, 5) as share_flagged, n_total
from (
    select
        count(*)                                                as n_total,
        count(*) filter (where dq_carrier_before_approval)      as carrier_before_approval,
        count(*) filter (where dq_delivered_before_carrier)     as delivered_before_carrier,
        count(*) filter (where dq_missing_items)                as missing_items,
        count(*) filter (where dq_missing_payment)              as missing_payment,
        count(*) filter (where dq_payment_mismatch)             as payment_mismatch,
        count(*) filter (where dq_geo_imputed)                  as geo_imputed,
        count(*) filter (where dq_delivered_without_date)       as delivered_without_date
    from f
) as c
cross join lateral (
    values
        ('carrier_before_approval',  c.carrier_before_approval),
        ('delivered_before_carrier', c.delivered_before_carrier),
        ('missing_items',            c.missing_items),
        ('missing_payment',          c.missing_payment),
        ('payment_mismatch',         c.payment_mismatch),
        ('geo_imputed',              c.geo_imputed),
        ('delivered_without_date',   c.delivered_without_date)
) as v(check_name, n_flagged)
