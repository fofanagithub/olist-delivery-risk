-- Grain: one row per order.
-- Timestamps are local Brazilian wall-clock times without offset in the source; they are kept
-- as `timestamp` (no time zone) rather than inventing an offset that the data does not carry.
with source as (
    select * from {{ source('olist', 'orders') }}
)

select
    order_id,
    customer_id,
    order_status,
    order_purchase_timestamp::timestamp       as purchased_at,
    order_approved_at::timestamp              as approved_at,
    order_delivered_carrier_date::timestamp   as delivered_to_carrier_at,
    order_delivered_customer_date::timestamp  as delivered_to_customer_at,
    -- The promise shown to the customer is a calendar date (always 00:00:00 in the source).
    order_estimated_delivery_date::date       as estimated_delivery_date,
    _batch_id,
    _loaded_at
from source
