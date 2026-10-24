-- Grain: one row per calendar day covering the whole order history and promise horizon.
-- `business_day_index` is a running count of business days: the number of business days
-- between two dates is a simple difference of indexes (no per-row range scan).
with bounds as (
    select min(purchased_at)::date as d0, max(estimated_delivery_date) as d1
    from {{ ref('stg_olist__orders') }}
),

days as (
    select d::date as date_day
    from bounds, generate_series(d0, d1, interval '1 day') as d
),

flagged as (
    select
        d.date_day,
        h.holiday_name,
        h.holiday_date is not null                              as is_holiday,
        extract(isodow from d.date_day) in (6, 7)               as is_weekend
    from days as d
    left join {{ ref('br_national_holidays') }} as h on h.holiday_date = d.date_day
)

select
    date_day,
    extract(isoyear from date_day)::int                         as iso_year,
    extract(week from date_day)::int                            as iso_week,
    extract(year from date_day)::int                            as year,
    extract(quarter from date_day)::int                         as quarter,
    extract(month from date_day)::int                           as month,
    to_char(date_day, 'YYYY-MM')                                as year_month,
    extract(isodow from date_day)::int                          as iso_day_of_week,
    to_char(date_day, 'Dy')                                     as day_name,
    is_weekend,
    is_holiday,
    holiday_name,
    not is_weekend and not is_holiday                           as is_business_day,
    sum((not is_weekend and not is_holiday)::int) over (order by date_day)::int
                                                                as business_day_index
from flagged
