import numpy as np
import pytest

from olist.ml.metrics import (
    block_bootstrap_ci,
    classification_report,
    expected_calibration_error,
    precision_recall_at_capacity,
)


def test_ece_is_near_zero_for_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.3, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.005


def test_ece_detects_overconfidence():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.3, 50_000)
    y = (rng.random(p.size) < p / 2).astype(int)
    assert expected_calibration_error(y, p) > 0.05


def test_precision_recall_at_capacity():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05])
    prec, rec = precision_recall_at_capacity(y, p, capacity=0.3)
    assert prec == pytest.approx(2 / 3)
    assert rec == pytest.approx(2 / 3)


def test_report_threshold_fields():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    r = classification_report(y, p, threshold=0.5)
    assert r["roc_auc"] == pytest.approx(0.75)
    assert r["alert_rate"] == 0.25 and r["alert_precision"] == 1.0 and r["alert_recall"] == 0.5


def test_block_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    n = 3000
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(0.1 + 0.2 * y + rng.normal(0, 0.1, n), 0, 1)
    blocks = np.repeat(np.arange(100), n // 100)
    point = classification_report(y, p)["roc_auc"]
    lo, hi = block_bootstrap_ci(
        y, p, blocks, lambda a, b: classification_report(a, b)["roc_auc"], n_boot=200
    )
    assert lo < point < hi
