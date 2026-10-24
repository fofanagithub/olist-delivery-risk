/*
    Grain: one row per order. Point-in-time delivery history of its logistics lane
    (seller state -> customer state, e.g. SP>RJ) as known at purchase time.
*/
{{ pit_outcome_history(
    outcome_keys="select order_id, seller_state || '>' || customer_state as k from " ~ ref('int_orders__geo'),
    prediction_keys="select order_id, seller_state || '>' || customer_state as k from " ~ ref('int_orders__geo'),
    prefix="lane"
) }}
