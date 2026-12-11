"""Combinaisons des groupes de features v2 retenus individuellement (même protocole CV).

Règle de décision fixée avant de lancer : on garde la combinaison au plus fort lift de PR-AUC
moyen dont la ROC-AUC moyenne ne baisse pas par rapport à la référence v1.
"""

from __future__ import annotations

import logging

import pandas as pd
from experiment_features import GROUPS, V1_NUMERIC, feature_set, lgbm_fit, run_cv, summarise

import olist.ml.dataset as D
import olist.ml.features as F
from olist.ml.dataset import SplitPlan, load_feature_table
from olist.ml.train import selection_folds
from olist.settings import PROJECT_ROOT

COMBOS = {
    "v1 + marge_vs_vendeur + categorie": ("marge_vs_vendeur", "categorie"),
    "v1 + marge_vs_vendeur + fenetre_transporteur": ("marge_vs_vendeur", "fenetre_transporteur"),
    "v1 + marge + fenetre + categorie (sans 60 j)": (
        "marge_vs_vendeur",
        "fenetre_transporteur",
        "categorie",
    ),
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    D.FEATURES = tuple(dict.fromkeys(F.FEATURES + F.CANDIDATE_FEATURES_V2))
    df = load_feature_table()
    df = df.loc[df[F.TIME_COL] >= SplitPlan().min_train_start]
    folds = selection_folds(SplitPlan(), 8)
    with feature_set(V1_NUMERIC):
        ref = run_cv(df, folds, lgbm_fit)
    rows = [summarise("v1 (référence, 44 features)", ref, None)]
    for name, groups in COMBOS.items():
        cols = tuple(c for g in groups for c in GROUPS[g])
        with feature_set(V1_NUMERIC + cols):
            rows.append(summarise(name, run_cv(df, folds, lgbm_fit), ref))
    pd.DataFrame(rows).to_csv(PROJECT_ROOT / "reports" / "feature_combos.csv", index=False)


if __name__ == "__main__":
    main()
