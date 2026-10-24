"""Evaluation metrics, including uncertainty and the operational view.

Why these metrics
-----------------
* PR-AUC (average precision) is the headline metric: the positive class is ~5-15 % and the
  business acts on the *top* of the ranking, which ROC-AUC under-weights.
* ROC-AUC is reported for comparability with the literature.
* Brier score and expected calibration error (ECE) because the probability itself is consumed
  (alert thresholds, expected-cost reasoning), not just the ranking.
* Precision/recall at a fixed alert *capacity* (top-k %) is what an operations team can
  actually staff, so it is the most decision-relevant number.

Confidence intervals use a *block* bootstrap over purchase days: orders from the same day share
carriers, weather and strikes, so they are not independent and an i.i.d. bootstrap would
produce intervals that are too narrow.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-frequency bins (robust when probabilities concentrate near 0)."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def precision_recall_at_capacity(
    y: np.ndarray, p: np.ndarray, capacity: float
) -> tuple[float, float]:
    """Precision and recall when alerting on the top `capacity` share of orders."""
    k = max(1, round(capacity * len(p)))
    top = np.argsort(-p, kind="stable")[:k]
    hits = y[top].sum()
    return float(hits / k), float(hits / max(1, y.sum()))


def classification_report(
    y: np.ndarray, p: np.ndarray, threshold: float | None = None
) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    prec5, rec5 = precision_recall_at_capacity(y, p, 0.05)
    prec10, rec10 = precision_recall_at_capacity(y, p, 0.10)
    report = {
        "n": float(len(y)),
        "prevalence": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": expected_calibration_error(y, p),
        "mean_predicted": float(p.mean()),
        "precision_at_5pct": prec5,
        "recall_at_5pct": rec5,
        "precision_at_10pct": prec10,
        "recall_at_10pct": rec10,
        # Lift of the top decile over random alerting.
        "lift_at_10pct": prec10 / float(y.mean()) if y.mean() > 0 else float("nan"),
    }
    if threshold is not None:
        alert = p >= threshold
        report |= {
            "alert_rate": float(alert.mean()),
            "alert_precision": float(y[alert].mean()) if alert.any() else float("nan"),
            "alert_recall": float(y[alert].sum() / max(1, y.sum())),
        }
    return report


def daily_capacity_alerts(
    y: np.ndarray, p: np.ndarray, days: np.ndarray, capacity: float
) -> dict[str, float]:
    """Alert on the riskiest `capacity` share of *each day's* orders (rank-based).

    Under drift, a fixed probability threshold tuned on past months can flag 40 % of orders in
    a calm month (or 2 % in a crisis). A daily quota matches how a support team is staffed
    and depends only on the ranking, which is far more stable than calibration.
    """
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    alert = np.zeros(len(p), dtype=bool)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        k = max(1, round(capacity * len(idx)))
        alert[idx[np.argsort(-p[idx], kind="stable")[:k]]] = True
    return {
        "daily_alert_rate": float(alert.mean()),
        "daily_alert_precision": float(y[alert].mean()),
        "daily_alert_recall": float(y[alert].sum() / max(1, y.sum())),
    }


def block_bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    blocks: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI of `metric`, resampling whole blocks (e.g. purchase days) with replacement."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    codes, uniques = pd.factorize(blocks)
    index_by_block = [np.flatnonzero(codes == b) for b in range(len(uniques))]
    stats = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(index_by_block), len(index_by_block))
        idx = np.concatenate([index_by_block[b] for b in chosen])
        if 0 < y[idx].sum() < len(idx):
            stats.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    order = np.argsort(p)
    rows = []
    for b in np.array_split(order, n_bins):
        rows.append({"mean_predicted": p[b].mean(), "observed_rate": y[b].mean(), "n": len(b)})
    return pd.DataFrame(rows)
