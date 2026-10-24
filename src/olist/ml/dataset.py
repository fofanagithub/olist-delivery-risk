"""Loading the feature table and building leakage-free temporal splits.

The split rule that matters
---------------------------
A model trained "at" cutoff T may only learn from orders whose label was *known* before T:

    train(T) = { orders : purchased_at < T  and  outcome_known_at < T }

Filtering on `purchased_at < T` alone (the usual temporal split) leaks: an order bought on
T - 2 days whose delivery result arrived on T + 10 days would be in the training set although
nobody could have known its label at T. This bias is not cosmetic: the orders whose labels
arrive *late* are disproportionately the *late* orders, so the naive split over-represents
recent lateness relative to what production would see.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from olist.db import read_sql
from olist.ml.features import (
    DELAY_COL,
    DELIVERED_AT_COL,
    FEATURES,
    KNOWN_AT_COL,
    LABEL_COL,
    TIME_COL,
)

FEATURE_TABLE = "ml.ml_order_features"

# How long after the end of a purchase month its labels can be considered complete.
# Measured on this data: at month end only 43-67 % of that month's labels are known and their
# late rate is wildly biased (0.7-13 % vs a true 6-21 %: on-time parcels resolve fast, late ones
# only when the promise expires); one month later >= 98.8 % are known with unbiased rates.
LABEL_MATURITY = pd.DateOffset(months=1)


def load_feature_table(where: str = "true") -> pd.DataFrame:
    meta = [
        "order_id",
        TIME_COL,
        KNOWN_AT_COL,
        "delivery_outcome",
        LABEL_COL,
        DELIVERED_AT_COL,
        DELAY_COL,
    ]
    cols = ", ".join([*meta, *FEATURES])
    df = read_sql(f"select {cols} from {FEATURE_TABLE} where {where} order by {TIME_COL}, order_id")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    df[KNOWN_AT_COL] = pd.to_datetime(df[KNOWN_AT_COL])
    df[DELIVERED_AT_COL] = pd.to_datetime(df[DELIVERED_AT_COL])
    return df


def known_before(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Rows usable for training at `cutoff`: purchased and labelled strictly before it."""
    mask = (df[TIME_COL] < cutoff) & df[KNOWN_AT_COL].notna() & (df[KNOWN_AT_COL] < cutoff)
    return df.loc[mask]


def purchased_between(
    df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, labelled_only: bool = True
) -> pd.DataFrame:
    mask = (df[TIME_COL] >= start) & (df[TIME_COL] < end)
    if labelled_only:
        mask &= df[LABEL_COL].notna()
    return df.loc[mask]


@dataclass(frozen=True)
class SplitPlan:
    """The evaluation protocol, fixed before looking at any test result.

    * tune:   fit on train(valid_start), select on purchases in [valid_start, test_start)
              whose labels were known by test_start;
    * refit:  the selected configuration is refit on train(test_start);
    * test:   purchases in [test_start, test_end), evaluated once.
    """

    valid_start: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2018-04-01"))
    test_start: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2018-06-01"))
    test_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2018-09-01"))
    min_train_start: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2017-01-01"))

    def as_dict(self) -> dict[str, str]:
        return {k: str(v.date()) for k, v in self.__dict__.items()}


@dataclass
class Splits:
    train_inner: pd.DataFrame
    valid: pd.DataFrame
    train_full: pd.DataFrame
    test: pd.DataFrame

    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.__dict__.items()}


def make_splits(df: pd.DataFrame, plan: SplitPlan) -> Splits:
    # 2016 is a handful of orders from the platform's launch with atypical promises.
    df = df.loc[df[TIME_COL] >= plan.min_train_start]
    train_inner = known_before(df, plan.valid_start)
    valid = known_before(purchased_between(df, plan.valid_start, plan.test_start), plan.test_start)
    train_full = known_before(df, plan.test_start)
    test = purchased_between(df, plan.test_start, plan.test_end)
    return Splits(train_inner=train_inner, valid=valid, train_full=train_full, test=test)
