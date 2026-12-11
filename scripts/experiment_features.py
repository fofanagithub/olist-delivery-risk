"""Expériences de feature engineering et de traitement des valeurs manquantes.

Toutes les comparaisons utilisent le protocole de sélection du projet (ADR 0004) :
8 plis mensuels « rolling origin », labels mûris d'un mois, métrique principale = PR-AUC lift
moyen, différences *appariées* avec leur erreur standard. Le jeu de test (juin–août 2018)
n'est JAMAIS utilisé ici : il n'est évalué qu'une fois, par `olist train`.

Usage (après `dbt build`) :
    python scripts/experiment_features.py            # écrit reports/feature_experiments.csv
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Iterator

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import olist.ml.dataset as D
import olist.ml.features as F
import olist.ml.models as M
from olist.ml.dataset import SplitPlan, known_before, load_feature_table, purchased_between
from olist.ml.features import LABEL_COL
from olist.ml.metrics import classification_report
from olist.ml.train import LABEL_MATURITY, selection_folds
from olist.settings import PROJECT_ROOT

log = logging.getLogger("experiments")

# Configuration du modèle retenu en v1 (lgbm_09), figée pour isoler l'effet des features.
BASE_CFG = M.LgbmConfig(
    n_estimators=800,
    learning_rate=0.03,
    num_leaves=7,
    min_child_samples=200,
    colsample_bytree=1.0,
    subsample=0.7,
    reg_lambda=1.0,
    cat_smooth=10.0,
    monotone=True,
)

V1_NUMERIC = tuple(F.NUMERIC_FEATURES_V1)
GROUPS: dict[str, tuple[str, ...]] = {
    "marge_vs_vendeur": ("promise_slack_vs_seller_days",),
    "fenetre_transporteur": ("carrier_window_days", "dispatch_slack_days"),
    "vendeur_recent_60j": ("seller_late_rate_60d",),
    "categorie": ("category_late_rate_prior", "promise_slack_vs_category_days"),
}


@contextlib.contextmanager
def feature_set(numeric: tuple[str, ...]) -> Iterator[None]:
    """Remplace temporairement la liste des features numériques dans les modules du projet."""
    saved = (F.NUMERIC_FEATURES, F.FEATURES, M.NUMERIC_FEATURES, M.FEATURES)
    feats = numeric + F.BOOLEAN_FEATURES + F.CATEGORICAL_FEATURES
    F.NUMERIC_FEATURES, F.FEATURES = numeric, feats
    M.NUMERIC_FEATURES, M.FEATURES = numeric, feats
    try:
        yield
    finally:
        F.NUMERIC_FEATURES, F.FEATURES, M.NUMERIC_FEATURES, M.FEATURES = saved


class MedianImputedLgbm:
    """Variante « NaN imputés » : médiane du train + indicateur de valeur manquante."""

    def __init__(self, cfg: M.LgbmConfig):
        self.cfg = cfg

    def fit(self, train: pd.DataFrame, y: np.ndarray, cutoff: pd.Timestamp):
        self.ff = F.FeatureFrame().fit(train)
        x = self.ff.transform(train)
        num = list(F.NUMERIC_FEATURES)
        self.medians = x[num].median()
        self.with_na = [c for c in num if x[c].isna().any()]
        params = self.cfg.lgbm_params(seed=42)
        params["monotone_constraints"] = params["monotone_constraints"] + [0] * len(self.with_na)
        self.model = lgb.LGBMClassifier(**params).fit(self._prep(x), y)
        return self

    def _prep(self, x: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        for c in self.with_na:
            out[f"{c}__na"] = x[c].isna().astype(float)
        out[list(F.NUMERIC_FEATURES)] = out[list(F.NUMERIC_FEATURES)].fillna(self.medians)
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._prep(self.ff.transform(df)))


def run_cv(df: pd.DataFrame, folds: list[pd.Timestamp], fit) -> list[dict[str, float]]:
    reports = []
    for start in folds:
        end = start + pd.offsets.MonthBegin(1)
        train = known_before(df, start)
        valid = known_before(purchased_between(df, start, end), end + LABEL_MATURITY)
        y_tr = train[LABEL_COL].astype(int).to_numpy()
        y_va = valid[LABEL_COL].astype(int).to_numpy()
        model = fit(train, y_tr, start)
        reports.append(classification_report(y_va, model.predict_proba(valid)[:, 1]))
    return reports


def lgbm_fit(train, y, cutoff) -> Pipeline:
    return M.fit_lgbm(BASE_CFG, train, y, cutoff, seed=42)


def summarise(name: str, reports: list[dict], ref: list[dict] | None) -> dict:
    lift = np.array([r["pr_auc"] / r["prevalence"] for r in reports])
    roc = np.array([r["roc_auc"] for r in reports])
    row = {
        "experience": name,
        "pr_lift_moyen": lift.mean(),
        "roc_auc_moyen": roc.mean(),
        "brier_moyen": np.mean([r["brier"] for r in reports]),
    }
    if ref is not None:
        d = lift - np.array([r["pr_auc"] / r["prevalence"] for r in ref])
        d_roc = roc - np.array([r["roc_auc"] for r in ref])
        row |= {
            "delta_pr_lift": d.mean(),
            "se_delta_pr_lift": d.std(ddof=1) / np.sqrt(len(d)),
            "delta_roc_auc": d_roc.mean(),
            "se_delta_roc_auc": d_roc.std(ddof=1) / np.sqrt(len(d_roc)),
            "plis_gagnes": int((d > 0).sum()),
        }
    log.info(
        "%s", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    )
    return row


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t0 = time.time()
    # Charge aussi les colonnes candidates v2 (load_feature_table lit la liste FEATURES du module).
    D.FEATURES = tuple(dict.fromkeys(F.FEATURES + F.CANDIDATE_FEATURES_V2))
    df = load_feature_table()
    df = df.loc[df[F.TIME_COL] >= SplitPlan().min_train_start]
    folds = selection_folds(SplitPlan(), 8)
    log.info("plis : %s", [str(f.date()) for f in folds])

    rows = []
    with feature_set(V1_NUMERIC):
        ref = run_cv(df, folds, lgbm_fit)
        rows.append(summarise("v1 (référence, 44 features)", ref, None))
        rows.append(
            summarise(
                "v1 + NaN imputés (médiane + indicateur)",
                run_cv(df, folds, lambda tr, y, c: MedianImputedLgbm(BASE_CFG).fit(tr, y, c)),
                ref,
            )
        )

    for name, cols in GROUPS.items():
        with feature_set(V1_NUMERIC + cols):
            rows.append(summarise(f"v1 + {name}", run_cv(df, folds, lgbm_fit), ref))

    all_new = tuple(c for cols in GROUPS.values() for c in cols)
    with feature_set(V1_NUMERIC + all_new):
        rows.append(summarise("v1 + toutes les nouvelles", run_cv(df, folds, lgbm_fit), ref))
        rows.append(
            summarise(
                "v1 + toutes les nouvelles + NaN imputés",
                run_cv(df, folds, lambda tr, y, c: MedianImputedLgbm(BASE_CFG).fit(tr, y, c)),
                ref,
            )
        )

    out = PROJECT_ROOT / "reports" / "feature_experiments.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("écrit %s en %.0f s", out, time.time() - t0)


if __name__ == "__main__":
    main()
