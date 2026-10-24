"""Source data contracts.

Each source file has an explicit contract: target table, exact column list (in file order)
and a pinned SHA-256. The loader refuses any file whose header drifts from the contract,
and the downloader refuses any file whose checksum differs from the pinned one. Pinning the
upstream commit + checksums makes every run reproducible bit-for-bit.

Source: https://github.com/olist/work-at-olist-data (MIT licence).
"""

from __future__ import annotations

from dataclasses import dataclass

UPSTREAM_COMMIT = "d9e49802f3e92d09ee94ab9ccc5e457f207a8959"
UPSTREAM_BASE_URL = (
    f"https://raw.githubusercontent.com/olist/work-at-olist-data/{UPSTREAM_COMMIT}/datasets"
)

RAW_SCHEMA = "raw"


@dataclass(frozen=True, slots=True)
class SourceContract:
    filename: str
    table: str
    columns: tuple[str, ...]
    sha256: str

    @property
    def url(self) -> str:
        return f"{UPSTREAM_BASE_URL}/{self.filename}"

    @property
    def qualified_table(self) -> str:
        return f"{RAW_SCHEMA}.{self.table}"


CONTRACTS: tuple[SourceContract, ...] = (
    SourceContract(
        filename="olist_customers_dataset.csv",
        table="customers",
        columns=(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
        sha256="c26c17f59f3027a6a0dbeb8f1fa373c38f3323ecc84f225a8f4820e5bb288df8",
    ),
    SourceContract(
        filename="olist_geolocation_dataset.csv",
        table="geolocation",
        columns=(
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
        sha256="b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6",
    ),
    SourceContract(
        filename="olist_order_items_dataset.csv",
        table="order_items",
        columns=(
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
        sha256="4f6abdbbc94036d0df4a76fa0520c072e31a40119d70f7f370fba1e2285d2bcb",
    ),
    SourceContract(
        filename="olist_order_payments_dataset.csv",
        table="order_payments",
        columns=(
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
        sha256="61674868ed7b872aac3dcd95bf774448a88f6426b183f21be55f75af021ffdec",
    ),
    SourceContract(
        filename="olist_order_reviews_dataset.csv",
        table="order_reviews",
        columns=(
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
        sha256="012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7",
    ),
    SourceContract(
        filename="olist_orders_dataset.csv",
        table="orders",
        columns=(
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
        sha256="8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    ),
    SourceContract(
        filename="olist_products_dataset.csv",
        table="products",
        columns=(
            "product_id",
            "product_category_name",
            # Upstream typo ("lenght") is preserved in raw and fixed in staging.
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
        sha256="3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    ),
    SourceContract(
        filename="olist_sellers_dataset.csv",
        table="sellers",
        columns=("seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"),
        sha256="31eb9bd50d684526a78f2389413ce61841e97692de7b828fe7d956b534586312",
    ),
    SourceContract(
        filename="product_category_name_translation.csv",
        table="product_category_translation",
        columns=("product_category_name", "product_category_name_english"),
        sha256="a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278",
    ),
)

CONTRACTS_BY_TABLE: dict[str, SourceContract] = {c.table: c for c in CONTRACTS}
