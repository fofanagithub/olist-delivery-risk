"""Figures for the README's data findings, computed from the dbt marts (not from notebooks).

Usage: python scripts/make_eda_figures.py   (after `dbt build`)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from olist.db import read_sql
from olist.ml.plots import GRID, INK, INK_2, NEUTRAL, SERIES, SURFACE, _style
from olist.settings import get_settings


def monthly_panels(out) -> None:
    m = read_sql(
        """
        select purchase_month, n_orders_labelled, late_rate, avg_promised_days, p50_delivery_days,
               avg_review_on_time, avg_review_late
        from marts.mart_delivery_performance_monthly
        where purchase_month >= '2017-01-01' and n_orders_labelled >= 500
        order by 1
        """
    )
    m["purchase_month"] = pd.to_datetime(m["purchase_month"])
    # Two measures with different units -> two aligned panels, never a dual axis.
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True, height_ratios=[1.1, 1])
    a1.plot(
        m.purchase_month, m.late_rate * 100, color=SERIES[1], linewidth=2, marker="o", markersize=4
    )
    for _, r in m.nlargest(2, "late_rate").iterrows():
        a1.annotate(
            f"{r.late_rate:.0%}",
            (r.purchase_month, r.late_rate * 100),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
            color=INK,
        )
    a1.set_ylim(0, None)
    _style(
        a1, "Late deliveries swing with the season and the promise policy", "", "Late orders (%)"
    )

    a2.plot(
        m.purchase_month, m.avg_promised_days, color=SERIES[0], linewidth=2, label="promised (avg)"
    )
    a2.plot(
        m.purchase_month, m.p50_delivery_days, color=SERIES[2], linewidth=2, label="actual (median)"
    )
    for col, lab in [("avg_promised_days", "promised"), ("p50_delivery_days", "actual")]:
        last = m.iloc[-1]
        a2.text(last.purchase_month, last[col], f"  {lab}", color=INK_2, fontsize=8, va="center")
    a2.set_ylim(0, None)
    a2.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _style(a2, "", "Purchase month", "Days from purchase")
    fig.tight_layout()
    fig.savefig(out / "late_rate_and_promise_by_month.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def review_impact(out) -> None:
    r = read_sql(
        """
        select is_late, review_score, count(*) as n
        from marts.fct_orders
        where is_late is not null and review_score is not null
        group by 1, 2
        """
    )
    share = r.pivot(index="review_score", columns="is_late", values="n").fillna(0)
    share = share / share.sum()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = share.index.to_numpy()
    w = 0.38
    ax.bar(x - w / 2 - 0.01, share[False] * 100, width=w, color=NEUTRAL, label="on time")
    ax.bar(x + w / 2 + 0.01, share[True] * 100, width=w, color=SERIES[1], label="late")
    ax.set_xticks(x, [f"{int(s)}★" for s in x])
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _style(
        ax, "A late parcel turns 5★ reviews into 1★ reviews", "Review score", "Share of orders (%)"
    )
    ax.grid(axis="x", visible=False)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout()
    fig.savefig(out / "review_score_late_vs_on_time.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    out = get_settings().report_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    monthly_panels(out)
    review_impact(out)
    print(f"figures written to {out}")
