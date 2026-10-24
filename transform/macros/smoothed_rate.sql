{#
    Empirical-Bayes (additive) smoothing of a rate:
        (events + m * prior) / (trials + m)
    A seller with 2 late orders out of 2 should not be scored as "100 % late": with few
    observations the estimate shrinks toward the prior; with many it converges to the
    seller's own rate. `m` is the prior's weight expressed in pseudo-observations.
#}
{% macro smoothed_rate(events, trials, prior, m=var('smoothing_m')) -%}
    ((coalesce({{ events }}, 0) + {{ m }} * ({{ prior }}))
        / (coalesce({{ trials }}, 0) + {{ m }})::numeric)
{%- endmacro %}
