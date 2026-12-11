"""Réentraîne la version 1 (44 features d'origine) pour vérifier la reproductibilité.

Désactive les features v2 AVANT que les autres modules n'importent la liste des features,
puis lance `olist train`. Rapports dans OLIST_REPORT_DIR (ex. reports/v1).
"""

import sys

import olist.ml.features as F

F.NUMERIC_FEATURES_V2 = ()
F.NUMERIC_FEATURES = F.NUMERIC_FEATURES_V1
F.FEATURES = F.NUMERIC_FEATURES + F.BOOLEAN_FEATURES + F.CATEGORICAL_FEATURES

from olist.cli import main  # noqa: E402

sys.exit(main(["train"]))
