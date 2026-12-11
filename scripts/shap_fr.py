"""Principaux facteurs de risque du modèle champion (SHAP), en français.

Charge le modèle `@champion` depuis MLflow, calcule les contributions SHAP exactes (TreeSHAP)
sur les commandes de la période de test, et écrit :
  * reports/figures_fr/shap_fr.png  (importance moyenne |SHAP|, 12 premières features)
  * reports/shap_fr.json            (les mêmes valeurs, pour le rapport)

Usage (après `olist train`) :
    python scripts/shap_fr.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow

from olist.ml.dataset import SplitPlan, load_feature_table, purchased_between
from olist.ml.explain import explain
from olist.ml.features import FEATURES, NUMERIC_FEATURES_V2
from olist.ml.plots import INK, INK_2, SERIES, SURFACE, _style
from olist.settings import get_settings

LIBELLES = {
    "promised_days": "Délai promis (jours)",
    "promised_business_days": "Jours ouvrés dans la promesse",
    "promised_non_business_days": "Week-ends et fériés dans la promesse",
    "promise_slack_vs_lane_days": "Marge vs délai habituel du trajet",
    "promise_slack_vs_region_days": "Marge vs délai habituel de la région",
    "promise_slack_vs_network_days": "Marge vs délai actuel du réseau",
    "promise_slack_vs_seller_days": "Marge vs délai habituel du vendeur (v2)",
    "region_late_rate_prior": "Taux de retard de la région du client",
    "region_avg_delay_days_prior": "Retard moyen de la région",
    "seller_avg_delay_days_prior": "Retard moyen du vendeur",
    "lane_avg_delay_days_prior": "Retard moyen du trajet",
    "net_avg_delay_days_30d": "Retard moyen du réseau (30 j)",
    "seller_late_rate_prior": "Taux de retard du vendeur",
    "seller_avg_dispatch_days_prior": "Délai d'expédition habituel du vendeur",
    "net_late_rate_30d": "Taux de retard du réseau (30 j)",
    "lane_late_rate_prior": "Taux de retard du trajet",
    "distance_km": "Distance vendeur–client",
    "freight_ratio": "Frais de port / valeur",
    "seller_deadline_days": "Délai d'expédition accordé au vendeur",
    "net_volume_surge": "Pic de volume (7 j vs 4 semaines)",
    "seller_n_orders_7d": "Commandes du vendeur (7 j)",
    "lane_avg_lead_days_prior": "Délai habituel du trajet",
    "freight_value": "Frais de port",
    "items_value": "Valeur de la commande",
    "main_category": "Catégorie de produit",
    "main_payment_type": "Mode de paiement",
    "max_installments": "Nombre d'échéances",
    "total_weight_kg": "Poids total",
    "max_item_weight_kg": "Article le plus lourd",
    "total_volume_l": "Volume du colis",
    "net_in_transit_ratio": "Colis bloqués chez les transporteurs (réseau)",
    "state_in_transit_ratio": "Colis bloqués (État du client)",
    "customer_state": "État du client",
    "seller_state": "État du vendeur",
    "purchase_hour": "Heure d'achat",
    "purchase_dow": "Jour de la semaine",
    "seller_n_orders_prior": "Expérience du vendeur",
}


def main() -> None:
    settings = get_settings()
    plan = SplitPlan()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(
        f"models:/{settings.registered_model_name}@{settings.champion_alias}"
    )
    df = load_feature_table(
        f"purchased_at >= '{plan.test_start}' and purchased_at < '{plan.test_end}'"
    )
    test = purchased_between(df, plan.test_start, plan.test_end)
    contrib = explain(model, test[list(FEATURES)])
    imp = contrib.drop(columns="_bias").abs().mean().sort_values()
    top = imp.tail(12)

    out = settings.report_dir / "figures_fr"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    labels = [LIBELLES.get(c, c) for c in top.index]
    colors = [SERIES[1] if c in NUMERIC_FEATURES_V2 else SERIES[0] for c in top.index]
    ax.barh(labels, top.values, color=colors, height=0.62)
    for y, v in enumerate(top.values):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=7.5, color=INK_2)
    _style(
        ax,
        "Ce qui pèse le plus sur le risque prédit",
        "Moyenne |SHAP| (log-odds), commandes juin–août 2018",
        "",
    )
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", colors=INK)
    fig.tight_layout()
    fig.savefig(out / "shap_fr.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)

    rang = {c: i + 1 for i, c in enumerate(imp.sort_values(ascending=False).index)}
    (settings.report_dir / "shap_fr.json").write_text(
        json.dumps(
            {
                "top12": [
                    {"feature": c, "libelle": LIBELLES.get(c, c), "shap_moyen": round(float(v), 4)}
                    for c, v in top[::-1].items()
                ],
                "rang_features_v2": {c: rang.get(c) for c in NUMERIC_FEATURES_V2},
                "n_commandes": len(test),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"écrit {out / 'shap_fr.png'}")


if __name__ == "__main__":
    main()
