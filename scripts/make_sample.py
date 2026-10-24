"""Build the small, referentially-consistent fixture dataset used by CI.

A deterministic hash-based sample of orders (same orders on every run, on every machine),
plus every row they reference: items, payments, reviews, customers, the sellers and products
they touch, and a few geolocation points per referenced zip prefix. Header and quoting are
preserved, so the fixture exercises exactly the same loader and dbt code paths as the real
files - just ~15x faster.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from olist.ingestion.contracts import CONTRACTS_BY_TABLE as C


def _read(src: Path, table: str) -> pd.DataFrame:
    return pd.read_csv(
        src / C[table].filename, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )


def _write(df: pd.DataFrame, dest: Path, table: str) -> None:
    df.to_csv(dest / C[table].filename, index=False, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--share", type=float, default=0.08, help="fraction of orders to keep")
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    orders = _read(args.source, "orders")
    keep = orders["order_id"].map(
        lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    )
    orders = orders[keep < args.share]
    ids = set(orders.order_id)

    items = _read(args.source, "order_items").query("order_id in @ids")
    payments = _read(args.source, "order_payments").query("order_id in @ids")
    reviews = _read(args.source, "order_reviews").query("order_id in @ids")
    customers = _read(args.source, "customers").query("customer_id in @orders.customer_id")
    sellers = _read(args.source, "sellers").query("seller_id in @items.seller_id")
    products = _read(args.source, "products").query("product_id in @items.product_id")

    zips = set(customers.customer_zip_code_prefix.str.zfill(5)) | set(
        sellers.seller_zip_code_prefix.str.zfill(5)
    )
    geo = _read(args.source, "geolocation")
    geo = (
        geo[geo.geolocation_zip_code_prefix.str.zfill(5).isin(zips)]
        .groupby("geolocation_zip_code_prefix")
        .head(2)
    )

    for table, df in {
        "orders": orders,
        "order_items": items,
        "order_payments": payments,
        "order_reviews": reviews,
        "customers": customers,
        "sellers": sellers,
        "products": products,
        "geolocation": geo,
        "product_category_translation": _read(args.source, "product_category_translation"),
    }.items():
        _write(df, args.dest, table)
        print(f"{table:30s} {len(df):>7,}")


if __name__ == "__main__":
    main()
