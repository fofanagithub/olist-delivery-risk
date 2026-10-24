/*
    Grain: one row per (model version, purchase week).

    Closes the ML loop inside the warehouse: predictions are compared with outcomes as soon as
    they become known. ROC-AUC is computed in pure SQL with the Mann-Whitney U statistic
    (average ranks for ties), so monitoring needs no Python job.
*/
with scored as (
    select
        p.model_name,
        p.model_version,
        p.order_id,
        p.late_probability,
        p.is_alert,
        date_trunc('week', f.purchased_at)::date   as week_start,
        f.is_late
    from {{ source('serving', 'predictions') }} as p
    join {{ ref('ml_order_features') }} as f using (order_id)
),

ranked as (
    select
        *,
        -- average rank within (version, week): ties share the mean of their rank positions
        rank() over w_prob
            + (count(*) over (partition by model_version, week_start, late_probability) - 1) / 2.0
            as avg_rank
    from scored
    where is_late is not null
    window w_prob as (partition by model_version, week_start order by late_probability)
),

auc as (
    select
        model_version,
        week_start,
        case when count(*) filter (where is_late) > 0 and count(*) filter (where not is_late) > 0
        then (sum(avg_rank) filter (where is_late)
              - count(*) filter (where is_late) * (count(*) filter (where is_late) + 1) / 2.0)
             / (count(*) filter (where is_late)::numeric * count(*) filter (where not is_late))
        end as roc_auc
    from ranked
    group by 1, 2
)

select
    s.model_name,
    s.model_version,
    s.week_start,
    count(*)                                                        as n_scored,
    count(s.is_late)                                                as n_labelled,
    round(avg(s.late_probability)::numeric, 4)                      as mean_predicted,
    round(avg(s.is_late::int)::numeric, 4)                          as observed_late_rate,
    round(avg(power(s.late_probability - s.is_late::int, 2))::numeric, 5)
                                                                    as brier_score,
    count(*) filter (where s.is_alert)                              as n_alerts,
    round(avg(s.is_late::int) filter (where s.is_alert)::numeric, 4) as alert_precision,
    round((count(*) filter (where s.is_alert and s.is_late))::numeric
          / nullif(count(*) filter (where s.is_late), 0), 4)        as alert_recall,
    round(a.roc_auc, 4)                                             as roc_auc
from scored as s
left join auc as a using (model_version, week_start)
group by s.model_name, s.model_version, s.week_start, a.roc_auc
