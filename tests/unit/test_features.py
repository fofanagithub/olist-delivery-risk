import numpy as np
import pandas as pd
import pytest

from olist.ml.features import CATEGORICAL_FEATURES, FEATURES, FeatureFrame


def test_output_columns_and_dtypes(feature_frame):
    out = FeatureFrame().fit(feature_frame).transform(feature_frame)
    assert list(out.columns) == list(FEATURES)
    for col in CATEGORICAL_FEATURES:
        assert isinstance(out[col].dtype, pd.CategoricalDtype)
    assert all(out[c].dtype == np.float64 for c in FEATURES if c not in CATEGORICAL_FEATURES)


def test_unseen_category_becomes_missing_not_a_shifted_code(feature_frame):
    ff = FeatureFrame().fit(feature_frame)
    row = feature_frame.head(1).copy()
    row["customer_state"] = "XX"
    out = ff.transform(row)
    assert pd.isna(out["customer_state"].iloc[0])
    assert list(out["customer_state"].cat.categories) == ff.categories_["customer_state"]


def test_rare_levels_are_pooled(feature_frame):
    df = feature_frame.copy()
    df.loc[df.index[:5], "main_category"] = "very_rare"
    ff = FeatureFrame(min_category_count=30).fit(df)
    assert "very_rare" not in ff.categories_["main_category"]


def test_missing_feature_column_fails_loudly(feature_frame):
    ff = FeatureFrame().fit(feature_frame)
    with pytest.raises(KeyError, match="promised_days"):
        ff.transform(feature_frame.drop(columns="promised_days"))


def test_nullable_booleans_and_numerics(feature_frame):
    ff = FeatureFrame().fit(feature_frame)
    row = feature_frame.head(2).copy().astype(object)
    row.loc[row.index[0], "uses_voucher"] = None
    row.loc[row.index[0], "distance_km"] = None
    out = ff.transform(row)
    assert np.isnan(out["uses_voucher"].iloc[0]) and np.isnan(out["distance_km"].iloc[0])
