/*
    Time-travel guard: nothing in the outcome model may be dated after the warehouse "now".
    Combined with running the project with `--vars '{as_of: ...}'` (done in CI), this proves
    the pipeline can be replayed as of any past date without seeing later events.
*/
select order_id, purchased_at, delivered_to_customer_at, outcome_known_at
from {{ ref('int_orders__delivery_outcome') }}
where purchased_at > {{ as_of_timestamp() }}
   or delivered_to_customer_at > {{ as_of_timestamp() }}
   or outcome_known_at > {{ as_of_timestamp() }}
