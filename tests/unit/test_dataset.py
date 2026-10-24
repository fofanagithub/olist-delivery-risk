import pandas as pd

from olist.ml.dataset import SplitPlan, known_before, make_splits


def _frame():
    return pd.DataFrame(
        {
            "order_id": ["a", "b", "c", "d"],
            "purchased_at": pd.to_datetime(
                ["2018-01-01", "2018-01-20", "2018-01-25", "2018-02-05"]
            ),
            # b was bought before the cutoff but its outcome only became known after it
            "outcome_known_at": pd.to_datetime(["2018-01-10", "2018-02-10", None, "2018-02-20"]),
            "is_late": [False, True, None, False],
        }
    )


def test_known_before_requires_label_availability_not_just_purchase_date():
    train = known_before(_frame(), pd.Timestamp("2018-02-01"))
    assert list(train.order_id) == ["a"]  # b (label known later) and c (unlabelled) excluded


def test_splits_are_temporally_ordered(feature_frame):
    plan = SplitPlan(
        valid_start=pd.Timestamp("2018-01-01"),
        test_start=pd.Timestamp("2018-03-01"),
        test_end=pd.Timestamp("2018-06-01"),
    )
    s = make_splits(feature_frame, plan)
    assert s.train_full["outcome_known_at"].max() < plan.test_start
    assert s.test["purchased_at"].min() >= plan.test_start
    assert (
        s.valid["purchased_at"].between(plan.valid_start, plan.test_start, inclusive="left").all()
    )
    assert s.train_inner["outcome_known_at"].max() < plan.valid_start
    assert set(s.train_full.order_id).isdisjoint(s.test.order_id)
