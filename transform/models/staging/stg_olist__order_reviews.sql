-- Grain: one row per (review_id, order_id).
-- review_id is NOT unique on its own: the same survey answer is attached to several orders
-- of the same purchase. An order can also have several reviews; `is_latest_for_order`
-- marks the one downstream models should use.
with source as (
    select
        review_id,
        order_id,
        review_score::smallint                    as review_score,
        nullif(trim(review_comment_title), '')    as review_comment_title,
        nullif(trim(review_comment_message), '')  as review_comment_message,
        review_creation_date::timestamp           as review_created_at,
        review_answer_timestamp::timestamp        as review_answered_at
    from {{ source('olist', 'order_reviews') }}
)

select
    *,
    row_number() over (
        partition by order_id
        order by review_answered_at desc nulls last, review_created_at desc, review_id
    ) = 1 as is_latest_for_order
from source
