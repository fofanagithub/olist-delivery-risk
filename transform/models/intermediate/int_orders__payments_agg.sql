-- Grain: one row per order that has at least one payment.
with payments as (
    select
        *,
        row_number() over (
            partition by order_id
            order by payment_value desc, payment_sequential
        ) as value_rank
    from {{ ref('stg_olist__order_payments') }}
)

select
    order_id,
    count(*)                                               as n_payments,
    count(distinct payment_type)                           as n_payment_types,
    sum(payment_value)                                     as payment_value,
    max(payment_installments)                              as max_installments,
    max(payment_type) filter (where value_rank = 1)        as main_payment_type,
    bool_or(payment_type = 'voucher')                      as uses_voucher
from payments
group by order_id
