"""Feature specification and the preprocessing step shared by training and serving.

The feature table (`ml.ml_order_features`) is an enforced dbt contract; this module is the
Python side of that contract. Keeping the list explicit (rather than "all columns except
the label") prevents accidental leakage when someone adds a column to the table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ID_COL = "order_id"
TIME_COL = "purchased_at"
KNOWN_AT_COL = "outcome_known_at"
LABEL_COL = "is_late"
# Auxiliary target (delay vs promise, days) and the time it becomes known. Never features.
DELAY_COL = "delivery_delay_days"
DELIVERED_AT_COL = "delivered_at"

# Deliberately *excluded* although present in the table: cumulative, marketplace-wide
# quantities (all-time late rate, raw order volume, lane/region outcome counts) grow or drift
# monotonically with calendar time. Trees use them as a clock - "which period is this?" -
# and memorise period-specific base rates instead of learning transferable patterns.
# Their stationary counterparts (30-day rates, volume surge ratio, smoothed rates) are used.
NUMERIC_FEATURES_V1: tuple[str, ...] = (
    "n_items",
    "n_distinct_products",
    "n_sellers",
    "items_value",
    "freight_value",
    "freight_ratio",
    "total_weight_kg",
    "max_item_weight_kg",
    "total_volume_l",
    "n_payments",
    "max_installments",
    "purchase_hour",
    "purchase_dow",
    "promised_days",
    "promised_business_days",
    "promised_non_business_days",
    "seller_deadline_days",
    "distance_km",
    "seller_n_orders_prior",
    "seller_late_rate_prior",
    "seller_avg_dispatch_days_prior",
    "seller_n_orders_7d",
    "seller_avg_delay_days_prior",
    "lane_late_rate_prior",
    "lane_avg_lead_days_prior",
    "lane_avg_delay_days_prior",
    "promise_slack_vs_lane_days",
    "region_late_rate_prior",
    "region_avg_delay_days_prior",
    "promise_slack_vs_region_days",
    "net_late_rate_30d",
    "net_avg_delay_days_30d",
    "promise_slack_vs_network_days",
    "net_volume_surge",
    "net_in_transit_ratio",
    "state_in_transit_ratio",
    "customer_n_orders_prior",
)

# Feature engineering v2 (point-in-time, calculées dans ml_order_features.sql). Chacune a été
# évaluée par validation croisée temporelle (scripts/experiment_features.py) AVANT tout
# passage sur le jeu de test ; seules celles retenues entrent dans NUMERIC_FEATURES.
CANDIDATE_FEATURES_V2: tuple[str, ...] = (
    "promise_slack_vs_seller_days",
    "carrier_window_days",
    "dispatch_slack_days",
    "seller_late_rate_60d",
    "category_late_rate_prior",
    "promise_slack_vs_category_days",
)
NUMERIC_FEATURES_V2: tuple[str, ...] = ("promise_slack_vs_seller_days",)

NUMERIC_FEATURES: tuple[str, ...] = NUMERIC_FEATURES_V1 + NUMERIC_FEATURES_V2

BOOLEAN_FEATURES: tuple[str, ...] = (
    "uses_voucher",
    "is_same_state",
    "is_geo_imputed",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "main_category",
    "main_payment_type",
    "customer_state",
    "seller_state",
)

FEATURES: tuple[str, ...] = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES

# Human-readable labels used for reason codes in the API and in plots.
FEATURE_LABELS: dict[str, str] = {
    "promised_days": "Promised delivery window (days)",
    "promise_slack_vs_lane_days": "Promise slack vs. this lane's usual lead time",
    "promise_slack_vs_region_days": "Promise slack vs. this region's usual lead time",
    "promise_slack_vs_network_days": "Promise slack vs. current marketplace lead time",
    "region_late_rate_prior": "Late rate in the customer's postal region",
    "region_avg_delay_days_prior": "Usual delay in the customer's postal region",
    "seller_avg_delay_days_prior": "Seller's usual delay vs. promise",
    "lane_avg_delay_days_prior": "Usual delay vs. promise on this lane",
    "net_avg_delay_days_30d": "Marketplace delay vs. promise, last 30 days",
    "seller_late_rate_prior": "Seller's historical late rate",
    "seller_avg_dispatch_days_prior": "Seller's usual dispatch time",
    "net_late_rate_30d": "Marketplace late rate, last 30 days",
    "lane_late_rate_prior": "Late rate on this state-to-state lane",
    "distance_km": "Seller-to-customer distance",
    "freight_ratio": "Freight / item value",
    "seller_deadline_days": "Seller's hand-off deadline (days)",
    "net_volume_surge": "Order volume surge (7 days vs. prior 4 weeks)",
    "seller_n_orders_7d": "Seller's order volume, last 7 days",
    "promised_business_days": "Business days in the promise window",
    "lane_avg_lead_days_prior": "Usual delivery time on this lane",
    "freight_value": "Freight paid",
    "items_value": "Order value",
    "main_category": "Product category",
    "main_payment_type": "Payment type",
    "max_installments": "Number of instalments",
    "total_weight_kg": "Total weight",
    "max_item_weight_kg": "Heaviest item",
    "total_volume_l": "Parcel volume",
    "n_items": "Number of items",
    "n_sellers": "Number of sellers",
    "n_distinct_products": "Distinct products",
    "n_payments": "Number of payments",
    "purchase_hour": "Hour of purchase",
    "purchase_dow": "Day of week of purchase",
    "seller_n_orders_prior": "Seller's experience (orders received)",
    "customer_n_orders_prior": "Customer's previous orders",
    "is_same_state": "Seller and customer in the same state",
    "is_geo_imputed": "Approximate location",
    "uses_voucher": "Paid with a voucher",
    "promised_non_business_days": "Weekends and holidays in the promise window",
    "net_in_transit_ratio": "Parcels piling up with carriers (network)",
    "state_in_transit_ratio": "Parcels piling up with carriers (customer's state)",
    "customer_state": "Customer state",
    "seller_state": "Seller state",
    "promise_slack_vs_seller_days": "Promise slack vs. this seller's usual lead time",
    "carrier_window_days": "Days left for the carrier after the seller's deadline",
    "dispatch_slack_days": "Seller's deadline vs. their usual dispatch time",
    "seller_late_rate_60d": "Seller's late rate, last 60 days",
    "category_late_rate_prior": "Late rate of the product category",
    "promise_slack_vs_category_days": "Promise slack vs. the category's usual lead time",
}


class FeatureFrame(BaseEstimator, TransformerMixin):
    """Select the contract columns and fix dtypes deterministically.

    * numerics -> float64 (nulls stay NaN: LightGBM learns a direction for missing values),
    * booleans -> float {0, 1},
    * categoricals -> pandas `category` with the categories *seen at fit time*; unseen levels
      at serving time become NaN instead of silently shifting category codes (a classic
      train/serve skew bug with LightGBM's native categorical support).
    """

    def __init__(self, min_category_count: int = 30):
        self.min_category_count = min_category_count

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 - sklearn convention
        self.categories_: dict[str, list[str]] = {}
        for col in CATEGORICAL_FEATURES:
            counts = X[col].astype("string").value_counts()
            # Rare levels are pooled into NaN: too few rows to learn from, high overfit risk.
            self.categories_[col] = sorted(counts[counts >= self.min_category_count].index)
        self.feature_names_out_ = np.array(FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        missing = set(FEATURES) - set(X.columns)
        if missing:
            raise KeyError(f"missing feature columns: {sorted(missing)}")
        out = pd.DataFrame(index=X.index)
        for col in NUMERIC_FEATURES:
            out[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
        for col in BOOLEAN_FEATURES:
            out[col] = X[col].astype("float64")
        for col in CATEGORICAL_FEATURES:
            out[col] = pd.Categorical(X[col].astype("string"), categories=self.categories_[col])
        return out[list(FEATURES)]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_
