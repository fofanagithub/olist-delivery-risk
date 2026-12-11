"""Analyse exploratoire (EDA) en français, calculée depuis l'entrepôt PostgreSQL.

Produit les figures du rapport et de la présentation dans reports/figures_fr/ et un résumé
chiffré dans reports/eda_summary.json. Tout est requêté en SQL sur les couches dbt :
aucune donnée n'est lue depuis un notebook ou un CSV.

Usage (après `dbt build`) :
    python scripts/eda_fr.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from olist.db import read_sql
from olist.ml.features import (
    BOOLEAN_FEATURES,
    CANDIDATE_FEATURES_V2,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES_V1,
)
from olist.ml.plots import GRID, INK, INK_2, NEUTRAL, SERIES, SURFACE, _style
from olist.settings import get_settings

OUT = get_settings().report_dir / "figures_fr"
SUMMARY: dict = {}


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=170, facecolor=SURFACE)
    plt.close(fig)


def volumes() -> None:
    tables = read_sql(
        """
        select table_schema, table_name,
               (xpath('/row/n/text()',
                      query_to_xml(format('select count(*) as n from %%I.%%I', table_schema, table_name),
                                   false, true, '')))[1]::text::bigint as n_rows
        from information_schema.tables
        where table_schema in ('raw', 'marts', 'ml')
          and table_type = 'BASE TABLE'
        order by 1, 2
        """
    )
    SUMMARY["volumes"] = tables.to_dict(orient="records")
    layers = read_sql(
        """
        select table_schema, count(*) as n_objects
        from information_schema.tables
        where table_schema not in ('pg_catalog', 'information_schema')
        group by 1 order by 1
        """
    )
    SUMMARY["objets_par_schema"] = layers.to_dict(orient="records")


def label_stats() -> None:
    s = read_sql(
        """
        select delivery_outcome, count(*) as n
        from intermediate.int_orders__delivery_outcome
        group by 1 order by 2 desc
        """
    )
    SUMMARY["issues_livraison"] = s.to_dict(orient="records")
    d = read_sql(
        """
        select
          avg(case when delivery_outcome in ('late','on_time') then (delivery_outcome='late')::int end)
              as taux_retard_avec_censure,
          avg(case when delivered_to_customer_at is not null
                    and delivery_outcome in ('late','on_time')
                   then (delivery_outcome='late')::int end) as taux_retard_livrees_seulement,
          count(*) filter (where delivery_outcome = 'late' and delivered_to_customer_at is null)
              as jamais_livrees_promesse_expiree
        from intermediate.int_orders__delivery_outcome
        """
    )
    SUMMARY["label"] = d.iloc[0].to_dict()


def missing_values() -> None:
    feats = NUMERIC_FEATURES_V1 + CANDIDATE_FEATURES_V2 + BOOLEAN_FEATURES + CATEGORICAL_FEATURES
    cols = ", ".join(f"avg(({c} is null)::int) as {c}" for c in feats)
    m = read_sql(f"select {cols} from ml.ml_order_features where purchased_at >= '2017-01-01'").T[0]
    m = m.sort_values(ascending=True)
    SUMMARY["taux_nan_features"] = {k: round(float(v), 4) for k, v in m.items() if v > 0}
    nz = m[m > 0]
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.28 * len(nz) + 1)))
    colors = [SERIES[1] if c in CANDIDATE_FEATURES_V2 else SERIES[0] for c in nz.index]
    ax.barh(nz.index, nz.values * 100, color=colors)
    for y, v in enumerate(nz.values):
        ax.text(
            v * 100,
            y,
            f" {v:.1%}" if v >= 0.001 else " < 0,1 %",
            va="center",
            fontsize=7.5,
            color=INK,
        )
    ax.set_xlim(0, max(nz.values * 100) * 1.18)
    _style(
        ax,
        "Valeurs manquantes : rares et structurelles",
        "% de lignes à NULL (commandes 2017–2018) · orange = nouvelles features v2",
        "",
    )
    ax.grid(axis="y", visible=False)
    _save(fig, "valeurs_manquantes.png")


def monthly() -> None:
    m = read_sql(
        """
        select purchase_month, n_orders_labelled, late_rate, avg_promised_days, p50_delivery_days
        from marts.mart_delivery_performance_monthly
        where purchase_month >= '2017-01-01' and n_orders_labelled >= 500
        order by 1
        """
    )
    m["purchase_month"] = pd.to_datetime(m["purchase_month"])
    SUMMARY["taux_retard_mensuel"] = {
        str(r.purchase_month.date()): round(float(r.late_rate), 4) for r in m.itertuples()
    }
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.6, 5.4), sharex=True, height_ratios=[1.1, 1])
    a1.plot(m.purchase_month, m.late_rate * 100, color=SERIES[1], lw=2, marker="o", ms=4)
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
        a1, "Le taux de retard varie fortement d'un mois à l'autre", "", "Commandes en retard (%)"
    )
    a2.plot(
        m.purchase_month, m.avg_promised_days, color=SERIES[0], lw=2, label="délai promis (moyenne)"
    )
    a2.plot(
        m.purchase_month, m.p50_delivery_days, color=SERIES[2], lw=2, label="délai réel (médiane)"
    )
    a2.set_ylim(0, None)
    a2.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _style(a2, "", "Mois d'achat", "Jours depuis l'achat")
    _save(fig, "taux_retard_mensuel.png")


def reviews() -> None:
    r = read_sql(
        """
        select is_late, review_score, count(*) as n
        from marts.fct_orders
        where is_late is not null and review_score is not null
        group by 1, 2
        """
    )
    share = r.pivot(index="review_score", columns="is_late", values="n").fillna(0)
    avg = (share.mul(share.index, axis=0).sum() / share.sum()).to_dict()
    SUMMARY["note_moyenne"] = {"a_l_heure": round(avg[False], 2), "en_retard": round(avg[True], 2)}
    share = share / share.sum()
    SUMMARY["part_1_etoile"] = {
        "a_l_heure": round(float(share.loc[1, False]), 4),
        "en_retard": round(float(share.loc[1, True]), 4),
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = share.index.to_numpy()
    w = 0.38
    ax.bar(x - w / 2 - 0.01, share[False] * 100, width=w, color=NEUTRAL, label="à l'heure")
    ax.bar(x + w / 2 + 0.01, share[True] * 100, width=w, color=SERIES[1], label="en retard")
    ax.set_xticks(x, [f"{int(s)}★" for s in x])
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _style(
        ax,
        "Un colis en retard transforme les 5★ en 1★",
        "Note de l'avis client",
        "Part des commandes (%)",
    )
    ax.grid(axis="x", visible=False)
    _save(fig, "avis_retard_vs_heure.png")


def risk_by_slack() -> None:
    d = read_sql(
        """
        select width_bucket(promise_slack_vs_lane_days, -10, 30, 8) as b,
               min(promise_slack_vs_lane_days) as lo, max(promise_slack_vs_lane_days) as hi,
               avg(is_late::int) as late_rate, count(*) as n
        from ml.ml_order_features
        where is_late is not null and purchased_at >= '2017-01-01'
          and promise_slack_vs_lane_days is not null
        group by 1 order by 1
        """
    )
    d = d[d.n >= 200]
    labels = [f"{lo:.0f} à {hi:.0f}" for lo, hi in zip(d.lo, d.hi, strict=True)]
    SUMMARY["retard_par_marge_trajet"] = dict(zip(labels, d.late_rate.round(4), strict=True))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(range(len(d)), d.late_rate * 100, color=SERIES[0])
    ax.set_xticks(range(len(d)), labels, fontsize=7.5)
    for i, v in enumerate(d.late_rate):
        ax.text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
    _style(
        ax,
        "Promesse serrée = risque de retard élevé",
        "Marge de la promesse vs délai habituel du trajet (jours)",
        "Commandes en retard (%)",
    )
    ax.grid(axis="x", visible=False)
    _save(fig, "retard_par_marge.png")


def risk_by_state() -> None:
    d = read_sql(
        """
        select customer_state, avg(is_late::int) as late_rate, count(*) as n
        from ml.ml_order_features
        where is_late is not null and purchased_at >= '2017-01-01'
        group by 1 having count(*) >= 500 order by 2 desc
        """
    )
    SUMMARY["retard_par_etat"] = dict(zip(d.customer_state, d.late_rate.round(4), strict=True))
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.bar(
        d.customer_state,
        d.late_rate * 100,
        color=[
            SERIES[1] if s in ("AL", "MA", "BA", "SE", "CE", "PI") else SERIES[0]
            for s in d.customer_state
        ],
    )
    _style(
        ax, "Taux de retard par État du client (≥ 500 commandes)", "État", "Commandes en retard (%)"
    )
    ax.grid(axis="x", visible=False)
    _save(fig, "retard_par_etat.png")


def correlations() -> None:
    cols = list(NUMERIC_FEATURES_V1 + CANDIDATE_FEATURES_V2)
    df = read_sql(
        f"select {', '.join(cols)} from ml.ml_order_features "
        "where purchased_at >= '2017-01-01' and is_late is not null"
    )
    corr = df.corr(method="spearman")
    pairs = (
        corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        .stack()
        .rename("rho")
        .reset_index()
    )
    pairs = pairs.reindex(pairs.rho.abs().sort_values(ascending=False).index).head(10)
    SUMMARY["paires_tres_correlees"] = [
        {"a": r.level_0, "b": r.level_1, "rho_spearman": round(float(r.rho), 3)}
        for r in pairs.itertuples()
    ]
    desc = df.describe(percentiles=[0.01, 0.5, 0.99]).T
    SUMMARY["stats_descriptives"] = desc.round(3).to_dict(orient="index")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for step in (
        volumes,
        label_stats,
        missing_values,
        monthly,
        reviews,
        risk_by_slack,
        risk_by_state,
        correlations,
    ):
        step()
    path = get_settings().report_dir / "eda_summary.json"
    path.write_text(
        json.dumps(SUMMARY, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    print(f"figures -> {OUT}\nrésumé -> {path}")
    _ = (GRID, INK_2)
