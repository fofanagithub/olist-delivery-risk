"""Month-by-month backtest of the champion recipe: how would monthly retraining have fared?

Before each month m the recipe is retrained on `train(m)` (purchased and labelled before m)
and scored on the orders purchased during m. This is a *stability diagnostic* across
regimes (peak season, strikes, promise-policy changes), not an unbiased performance
estimate: the earlier months were also used for model selection. The unbiased estimate is
the single held-out evaluation logged by `olist train`.
"""

from __future__ import annotations

import logging

import mlflow
import pandas as pd

from olist.ml import plots
from olist.ml.dataset import SplitPlan, known_before, load_feature_table, purchased_between
from olist.ml.features import LABEL_COL, TIME_COL
from olist.ml.metrics import classification_report
from olist.ml.recipe import champion_summary, make_fit
from olist.settings import get_settings

log = logging.getLogger(__name__)


def run_backtest(n_months: int = 12) -> pd.DataFrame:
    settings = get_settings()
    summary = champion_summary()
    plan = SplitPlan()
    df = load_feature_table()
    df = df.loc[df[TIME_COL] >= plan.min_train_start]

    recipes = {
        f"champion ({summary['selected_candidate']})": make_fit(
            summary["selected_candidate"], summary["selected_params"], settings.random_seed
        ),
        "logistic regression": make_fit("logistic", {"C": 0.1}, settings.random_seed),
        "seller-history heuristic": make_fit("heuristic", {}, settings.random_seed),
    }
    months = pd.date_range(
        end=plan.test_end - pd.offsets.MonthBegin(1), periods=n_months, freq="MS"
    )

    rows = []
    for month in months:
        end = month + pd.offsets.MonthBegin(1)
        train = known_before(df, month)
        test = purchased_between(df, month, end)
        y_tr, y_te = train[LABEL_COL].astype(int).to_numpy(), test[LABEL_COL].astype(int).to_numpy()
        for name, fit in recipes.items():
            p = fit(train, y_tr, month).predict_proba(test)[:, 1]
            r = classification_report(y_te, p)
            rows.append({"month": month, "model": name, "n_train": len(train)} | r)
        log.info("%s  n_test=%d  prevalence=%.3f", f"{month:%Y-%m}", len(test), y_te.mean())

    table = pd.DataFrame(rows)
    table["pr_lift"] = table["pr_auc"] / table["prevalence"]

    figures = settings.report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    roc_png = plots.monthly_backtest(
        table,
        "roc_auc",
        figures / "backtest_roc_auc.png",
        "Monthly backtest: ranking quality under drift",
        "ROC-AUC",
        baseline=0.5,
    )
    lift_png = plots.monthly_backtest(
        table,
        "pr_lift",
        figures / "backtest_pr_lift.png",
        "Monthly backtest: precision-recall lift over random",
        "PR-AUC / prevalence",
        baseline=1.0,
    )
    table.to_csv(settings.report_dir / "backtest.csv", index=False)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name=f"backtest-v{summary['model_version']}"):
        mlflow.set_tags({"stage": "backtest", "model_version": summary["model_version"]})
        mlflow.log_table(table.assign(month=table.month.dt.strftime("%Y-%m")), "backtest.json")
        for png in (roc_png, lift_png):
            mlflow.log_artifact(str(png), "figures")
        agg = table.groupby("model")[["roc_auc", "pr_lift"]].mean()
        for name, r in agg.iterrows():
            key = name.split()[0].replace("(", "")
            mlflow.log_metrics({f"mean_roc_auc_{key}": r.roc_auc, f"mean_pr_lift_{key}": r.pr_lift})
    return table
