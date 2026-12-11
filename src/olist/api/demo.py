"""Interface de démonstration (en français) servie par l'API : http://localhost:8000/demo

Trois onglets, pensés pour une soutenance « Database for Machine Learning » :

1. Explorer la base : schémas de l'entrepôt PostgreSQL (raw -> staging -> intermediate ->
   marts -> ml -> serving), colonnes, nombre de lignes et premières lignes de chaque table.
2. Requêtes SQL : console en lecture seule (transaction READ ONLY + délai maximal) avec des
   requêtes d'exemple prêtes à lancer.
3. Prédire un retard : choisir une commande de la période de test (juin–août 2018), obtenir
   la probabilité de retard, l'alerte et les 3 raisons principales (SHAP), puis comparer avec
   ce qui s'est réellement passé.

Usage local uniquement : la console SQL ne peut pas écrire, mais elle n'a pas d'authentification.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from psycopg import sql
from pydantic import BaseModel

from olist.ml.features import FEATURES
from olist.settings import get_settings

router = APIRouter(include_in_schema=False)

_PAGE = Path(__file__).parent / "static" / "demo.html"
MAX_ROWS = 500
TEST_START, TEST_END = "2018-06-01", "2018-09-01"

# Ordre du pipeline et rôle de chaque schéma de l'entrepôt.
SCHEMAS: dict[str, str] = {
    "raw": "Données brutes : les 9 fichiers CSV d'Olist chargés tels quels",
    "staging": "Vues dbt de nettoyage : types, noms de colonnes, dédoublonnage",
    "intermediate": "Calculs intermédiaires : géographie, agrégats, historiques point-in-time",
    "marts": "Tables analytiques : faits, dimensions, indicateurs de qualité",
    "ml": "Table d'apprentissage : une ligne par commande, contrat de schéma",
    "serving": "Prédictions écrites par le modèle (scoring par lots)",
    "audit": "Journal des chargements",
    "analytics": "Référentiels (jours fériés brésiliens)",
}

LIBELLES: dict[str, str] = {
    "promised_days": "Délai promis (jours)",
    "promised_business_days": "Jours ouvrés dans la promesse",
    "promised_non_business_days": "Week-ends et fériés dans la promesse",
    "promise_slack_vs_lane_days": "Marge vs délai habituel du trajet (jours)",
    "promise_slack_vs_region_days": "Marge vs délai habituel de la région (jours)",
    "promise_slack_vs_network_days": "Marge vs délai actuel du réseau (jours)",
    "promise_slack_vs_seller_days": "Marge vs délai habituel du vendeur (jours)",
    "region_late_rate_prior": "Taux de retard de la région du client",
    "region_avg_delay_days_prior": "Retard moyen de la région (jours)",
    "seller_avg_delay_days_prior": "Retard moyen du vendeur (jours)",
    "lane_avg_delay_days_prior": "Retard moyen du trajet (jours)",
    "net_avg_delay_days_30d": "Retard moyen du réseau sur 30 jours",
    "seller_late_rate_prior": "Taux de retard du vendeur",
    "seller_avg_dispatch_days_prior": "Délai d'expédition habituel du vendeur (jours)",
    "net_late_rate_30d": "Taux de retard du réseau sur 30 jours",
    "lane_late_rate_prior": "Taux de retard du trajet État → État",
    "distance_km": "Distance vendeur–client (km)",
    "freight_ratio": "Frais de port / valeur des articles",
    "seller_deadline_days": "Délai accordé au vendeur pour expédier (jours)",
    "net_volume_surge": "Pic de commandes (7 j vs 4 semaines)",
    "seller_n_orders_7d": "Commandes du vendeur sur 7 jours",
    "lane_avg_lead_days_prior": "Délai habituel du trajet (jours)",
    "freight_value": "Frais de port (R$)",
    "items_value": "Valeur des articles (R$)",
    "main_category": "Catégorie de produit",
    "main_payment_type": "Mode de paiement",
    "max_installments": "Nombre d'échéances",
    "total_weight_kg": "Poids total (kg)",
    "max_item_weight_kg": "Article le plus lourd (kg)",
    "total_volume_l": "Volume du colis (L)",
    "n_items": "Nombre d'articles",
    "n_sellers": "Nombre de vendeurs",
    "n_distinct_products": "Produits différents",
    "n_payments": "Nombre de paiements",
    "purchase_hour": "Heure d'achat",
    "purchase_dow": "Jour de la semaine",
    "seller_n_orders_prior": "Expérience du vendeur (commandes reçues)",
    "customer_n_orders_prior": "Commandes précédentes du client",
    "is_same_state": "Vendeur et client dans le même État",
    "is_geo_imputed": "Localisation approximative",
    "uses_voucher": "Payé avec un bon d'achat",
    "net_in_transit_ratio": "Colis en attente chez les transporteurs (réseau)",
    "state_in_transit_ratio": "Colis en attente dans l'État du client",
    "customer_state": "État du client",
    "seller_state": "État du vendeur",
}


# ------------------------------------------------------------------------------- utilitaires
def _clean(v: Any) -> Any:  # noqa: PLR0911
    """Valeur Python -> valeur JSON (dates en ISO, NaN -> null, Decimal -> float)."""
    if v is None:
        return None
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, datetime | date):
        return v.isoformat()
    if isinstance(v, bool | int | str):
        return v
    if hasattr(v, "item"):  # scalaires numpy
        return _clean(v.item())
    if v is pd.NaT:
        return None
    return str(v)


def _json(payload: Any) -> Response:
    return Response(
        json.dumps(payload, ensure_ascii=False, default=_clean, allow_nan=False),
        media_type="application/json",
    )


def _connect() -> psycopg.Connection:
    return psycopg.connect(get_settings().pg_dsn, connect_timeout=5)


def _run(query: str | sql.Composable, params: dict | None = None) -> tuple[list[str], list[list]]:
    """Exécute une requête en lecture seule et renvoie (colonnes, lignes nettoyées)."""
    with _connect() as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute("set local statement_timeout = '20s'")
            cur.execute(query, params)
            if cur.description is None:
                return [], []
            cols = [d.name for d in cur.description]
            rows = [[_clean(x) for x in r] for r in cur.fetchmany(MAX_ROWS + 1)]
    return cols, rows


def _frame(rows: list[list], cols: list[str]) -> list[dict]:
    return [dict(zip(cols, r, strict=True)) for r in rows]


# ------------------------------------------------------------------------------- page
@router.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/demo")


@router.get("/demo", response_class=HTMLResponse)
def page() -> HTMLResponse:
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- 1. explorer
@router.get("/demo/api/schemas")
def schemas() -> Response:
    cols, rows = _run(
        """
        select n.nspname as schema, c.relname as name,
               case c.relkind when 'v' then 'vue' else 'table' end as kind,
               case when c.relkind = 'v' then null
                    else greatest(c.reltuples, 0)::bigint end as approx_rows,
               (select count(*) from pg_attribute a
                 where a.attrelid = c.oid and a.attnum > 0 and not a.attisdropped) as n_columns
        from pg_class c join pg_namespace n on n.oid = c.relnamespace
        where c.relkind in ('r', 'v', 'p', 'm') and n.nspname = any(%(schemas)s)
        order by n.nspname, c.relname
        """,
        {"schemas": list(SCHEMAS)},
    )
    tables = _frame(rows, cols)
    out = [
        {"schema": s, "description": d, "tables": [t for t in tables if t["schema"] == s]}
        for s, d in SCHEMAS.items()
    ]
    return _json([s for s in out if s["tables"]])


def _check_table(schema: str, table: str) -> None:
    _, rows = _run(
        "select 1 from information_schema.tables where table_schema = %(s)s and table_name = %(t)s",
        {"s": schema, "t": table},
    )
    if schema not in SCHEMAS or not rows:
        raise HTTPException(404, f"table inconnue : {schema}.{table}")


@router.get("/demo/api/table/{schema}/{table}")
def table(schema: str, table: str, limit: int = Query(50, ge=1, le=200)) -> Response:
    _check_table(schema, table)
    _, col_rows = _run(
        """
        select column_name, data_type, is_nullable
        from information_schema.columns
        where table_schema = %(s)s and table_name = %(t)s
        order by ordinal_position
        """,
        {"s": schema, "t": table},
    )
    ident = sql.Identifier(schema, table)
    _, count = _run(sql.SQL("select count(*) from {}").format(ident))
    cols, rows = _run(sql.SQL("select * from {} limit {}").format(ident, sql.Literal(limit)))
    return _json(
        {
            "schema": schema,
            "table": table,
            "n_rows": count[0][0],
            "columns": [{"name": c, "type": t, "nullable": n == "YES"} for c, t, n in col_rows],
            "preview": {"columns": cols, "rows": rows[:limit]},
        }
    )


# ------------------------------------------------------------------------------- 2. SQL
class SqlQuery(BaseModel):
    sql: str


@router.post("/demo/api/sql")
def run_sql(q: SqlQuery) -> Response:
    text = q.sql.strip()
    if not text:
        raise HTTPException(400, "requête vide")
    try:
        cols, rows = _run(text)
    except psycopg.Error as exc:
        msg = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        if isinstance(exc, psycopg.errors.ReadOnlySqlTransaction):
            msg = "Console en lecture seule : seules les requêtes SELECT sont autorisées."
        elif isinstance(exc, psycopg.errors.QueryCanceled):
            msg = "Requête interrompue : plus de 20 secondes."
        return _json({"error": msg})
    truncated = len(rows) > MAX_ROWS
    return _json({"columns": cols, "rows": rows[:MAX_ROWS], "truncated": truncated})


# ------------------------------------------------------------------------------- 3. prédiction
ORDER_COLS = """
    f.order_id, f.purchased_at, f.customer_state, f.seller_state, f.main_category,
    f.items_value, f.freight_value, f.promised_days, f.distance_km, f.is_late,
    f.delivery_delay_days
"""


@router.get("/demo/api/orders")
def orders(kind: str = Query("hasard", pattern="^(hasard|retard|a_l_heure|risque)$")) -> Response:
    """Commandes de la période de test, pour choisir quoi prédire."""
    where = {
        "hasard": "",
        "retard": "and f.is_late",
        "a_l_heure": "and not f.is_late",
        "risque": "",
    }[kind]
    n = 3000 if kind == "risque" else 12
    cols, rows = _run(
        f"""
        select {ORDER_COLS}
        from ml.ml_order_features f
        where f.purchased_at >= %(a)s and f.purchased_at < %(b)s
          and f.is_late is not null {where}
        order by random() limit {n}
        """,
        {"a": TEST_START, "b": TEST_END},
    )
    items = _frame(rows, cols)
    if kind == "risque":
        from olist.api.main import store

        model = store.current
        if model is None:
            raise HTTPException(503, "modèle non chargé")
        ids = [r["order_id"] for r in items]
        feats = _features(ids)
        proba = model.pipeline.predict_proba(feats[list(FEATURES)])[:, 1]
        by_id = dict(zip(feats["order_id"], proba, strict=True))
        for r in items:
            r["late_probability"] = float(by_id[r["order_id"]])
        items = sorted(items, key=lambda r: -r["late_probability"])[:12]
    return _json(items)


def _features(order_ids: list[str]) -> pd.DataFrame:
    from olist.db import read_sql

    return read_sql(
        f"select order_id, {', '.join(FEATURES)} from ml.ml_order_features "
        "where order_id = any(%(ids)s)",
        {"ids": order_ids},
    )


@router.get("/demo/api/predict/{order_id}")
def predict(order_id: str) -> Response:
    from olist.api.main import _decide, _predict, store

    model = store.current
    if model is None:
        raise HTTPException(503, "modèle non chargé : vérifier MLflow puis relancer l'API")
    feats = _features([order_id])
    if feats.empty:
        raise HTTPException(404, f"commande {order_id} absente de ml.ml_order_features")
    frame = feats[list(FEATURES)]
    p, reasons = _predict(model, frame, top_k=5)[0]
    pct, alert, rule = _decide(model, p)

    cols, rows = _run(
        """
        select o.purchased_at, o.estimated_delivery_date, o.delivered_to_customer_at,
               o.delivery_outcome, o.is_late, o.delivery_delay_days, o.review_score,
               o.customer_state, o.seller_state, o.main_category, o.items_value,
               o.freight_value, o.distance_km, o.n_items
        from marts.fct_orders o where o.order_id = %(id)s
        """,
        {"id": order_id},
    )
    order = _frame(rows, cols)[0] if rows else {}
    base_rate = _run(
        "select avg(is_late::int) from ml.ml_order_features "
        "where purchased_at >= %(a)s and purchased_at < %(b)s",
        {"a": TEST_START, "b": TEST_END},
    )[1][0][0]

    return _json(
        {
            "order_id": order_id,
            "late_probability": p,
            "base_rate": base_rate,
            "risk_percentile": pct,
            "is_alert": alert,
            "alert_rule": rule,
            "alert_threshold": model.threshold,
            "model_version": model.version,
            "reasons": [
                {
                    "feature": r.feature,
                    "label": LIBELLES.get(r.feature, r.label),
                    "value": r.value,
                    "contribution": r.contribution,
                }
                for r in reasons
            ],
            "order": order,
        }
    )


@router.get("/demo/api/status")
def status() -> Response:
    from olist.api.main import store

    m = store.current
    try:
        _, rows = _run("select count(*) from ml.ml_order_features")
        db = {"ok": True, "n_features_rows": rows[0][0]}
    except psycopg.Error as exc:
        db = {"ok": False, "error": str(exc).splitlines()[0]}
    return _json(
        {
            "db": db,
            "model": {"loaded": m is not None, "version": m.version if m else None},
            "mlflow_url": "http://localhost:5000",
        }
    )
