"""Static evaluation figures (PNG) logged to MLflow and embedded in the docs.

One visual system for every figure: a light chart surface, recessive grid, ink-colored text,
2 px lines, and a fixed categorical order (the champion is always slot 1, baselines follow)
so a model keeps the same color on every chart. The categorical slots are taken from a
palette validated for color-vision deficiencies; no figure relies on color alone (legends
plus direct labels).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from olist.ml.features import FEATURE_LABELS
from olist.ml.metrics import reliability_table

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]  # fixed order, never cycled
NEUTRAL = "#8a8984"


def _style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, (name, p) in enumerate(scores.items()):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=SERIES[i], linewidth=2, label=name)
    ax.axhline(y.mean(), color=NEUTRAL, linewidth=1.2, linestyle="--")
    ax.text(
        0.5,
        y.mean(),
        f"random ({y.mean():.1%})",
        color=INK_2,
        fontsize=8,
        ha="center",
        va="bottom",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    _style(ax, "Precision-recall on the held-out period", "Recall", "Precision")
    return _save(fig, path)


def reliability(y: np.ndarray, p: np.ndarray, path: Path, n_bins: int = 10) -> Path:
    t = reliability_table(y, p, n_bins)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    hi = max(t.mean_predicted.max(), t.observed_rate.max()) * 1.1
    ax.plot([0, hi], [0, hi], color=NEUTRAL, linewidth=1.2, linestyle="--")
    ax.text(hi * 0.97, hi * 0.9, "perfect calibration", color=INK_2, fontsize=8, ha="right")
    ax.plot(
        t.mean_predicted,
        t.observed_rate,
        color=SERIES[0],
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
    )
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    _style(
        ax, "Calibration (equal-count deciles)", "Mean predicted probability", "Observed late rate"
    )
    return _save(fig, path)


def shap_importance(contrib: pd.DataFrame, path: Path, top: int = 15) -> Path:
    imp = contrib.drop(columns="_bias").abs().mean().sort_values().tail(top)
    labels = [FEATURE_LABELS.get(c, c) for c in imp.index]
    fig, ax = plt.subplots(figsize=(6.8, 0.32 * top + 1.2))
    ax.barh(labels, imp.values, color=SERIES[0], height=0.6)
    for yy, v in enumerate(imp.values):
        ax.text(v, yy, f" {v:.3f}", va="center", fontsize=7, color=INK_2)
    _style(ax, "Top drivers of predicted risk", "Mean |SHAP value| (log-odds), test sample", "")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def monthly_backtest(
    table: pd.DataFrame,
    metric: str,
    path: Path,
    title: str,
    ylabel: str,
    *,
    baseline: float | None = None,
    baseline_label: str = "random",
) -> Path:
    """`table` columns: month, model, <metric>. One line per model, direct-labelled."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ends = []
    for i, (name, group) in enumerate(table.groupby("model", sort=False)):
        g = group.sort_values("month")
        ax.plot(
            g.month, g[metric], color=SERIES[i], linewidth=2, marker="o", markersize=4, label=name
        )
        ends.append((float(g[metric].iloc[-1]), name, g.month.iloc[-1]))
    if baseline is not None:
        ax.axhline(baseline, color=NEUTRAL, linewidth=1.2, linestyle="--")
        ax.text(
            table.month.min(), baseline, f" {baseline_label}", color=INK_2, fontsize=8, va="bottom"
        )
    lo = min(table[metric].min(), baseline if baseline is not None else np.inf)
    hi = table[metric].max()
    pad = (hi - lo) * 0.08
    ax.set_ylim(lo - pad, hi + pad)
    # direct labels at line ends, nudged apart so they never collide
    gap = (hi - lo + 2 * pad) * 0.06
    placed: list[float] = []
    for y, name, x in sorted(ends):
        y_lab = max([y, *[p + gap for p in placed]]) if placed else y
        placed.append(y_lab)
        ax.text(x, y_lab, f"  {name}", color=INK_2, fontsize=7, va="center")
    ax.legend(
        frameon=False,
        fontsize=8,
        labelcolor=INK,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=len(ends),
    )
    ax.set_xlim(
        table.month.min() - pd.Timedelta(days=10), table.month.max() + pd.Timedelta(days=75)
    )
    _style(ax, title, "Month scored (model retrained before each month)", ylabel)
    fig.autofmt_xdate()
    return _save(fig, path)
