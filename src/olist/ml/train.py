"""Model selection, final evaluation and registration, fully tracked in MLflow.

Protocol (fixed before any test number was looked at)
-----------------------------------------------------
1. **Selection by rolling-origin cross-validation.** For each month m in the selection
   window, every candidate is trained on `train(m)` (orders purchased *and labelled* before
   the first day of m) and scored on the orders purchased in m, using the labels known by
   the end of m. This reproduces, month after month, what a monthly retraining job would
   have experienced - including the regime shifts.
2. **Primary metric = mean PR-AUC lift** (average precision / prevalence) across folds.
   Plain PR-AUC would let the high-prevalence months (Feb-Mar 2018) dominate the average.
3. **Paired one-standard-error rule.** Among candidates whose per-fold gap to the best is
   within one standard error (of the paired differences), keep the simplest. Differences
   smaller than the noise are not evidence; pairing removes the shared "hard month" variance.
4. **Refit** the selected recipe on everything known at the test start, **evaluate once** on
   the held-out months with day-block bootstrap confidence intervals, next to baselines.
5. **Alerting is capacity-based**: the riskiest 10 % of each day's orders (the assumed
   capacity of the customer-care team). A static probability threshold (from out-of-fold
   predictions of the last selection months, never from the test set) is logged as well, to
   document why it fails under drift.
6. **Champion / challenger.** The new model is promoted to the `champion` alias only if it
   beats the current champion re-scored on the *same* test set.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

import olist
from olist.ml import plots
from olist.ml.dataset import (
    LABEL_MATURITY,
    SplitPlan,
    known_before,
    load_feature_table,
    make_splits,
    purchased_between,
)
from olist.ml.explain import explain
from olist.ml.features import FEATURES, LABEL_COL, TIME_COL
from olist.ml.metrics import block_bootstrap_ci, classification_report, daily_capacity_alerts
from olist.ml.models import (
    SellerHistoryHeuristic,
    build_logistic,
    fit_lgbm,
    sample_lgbm_configs,
)
from olist.ml.recipe import STACK_VARIANTS, make_fit
from olist.settings import PROJECT_ROOT, get_settings

log = logging.getLogger(__name__)

ALERT_CAPACITY = get_settings().alert_capacity
CHAMPION = "selected model"

FitFn = Callable[[pd.DataFrame, np.ndarray, pd.Timestamp], Any]


@dataclass
class Candidate:
    name: str
    family: str  # heuristic | logistic | lightgbm | stacked
    params: dict[str, Any]
    fit: FitFn
    complexity: int
    fold_reports: list[dict[str, float]] = field(default_factory=list)
    oof: list[pd.DataFrame] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        lifts = np.array([r["pr_auc"] / r["prevalence"] for r in self.fold_reports])
        rocs = np.array([r["roc_auc"] for r in self.fold_reports])
        briers = np.array([r["brier"] for r in self.fold_reports])
        return {
            "cv_pr_lift_mean": float(lifts.mean()),
            "cv_pr_lift_se": float(lifts.std(ddof=1) / np.sqrt(len(lifts))),
            "cv_roc_auc_mean": float(rocs.mean()),
            "cv_brier_mean": float(briers.mean()),
        }


def _y(df: pd.DataFrame) -> np.ndarray:
    return df[LABEL_COL].astype(int).to_numpy()


def build_candidates(n_lgbm: int, seed: int, n_stacked: int | None = None) -> list[Candidate]:
    cands = [
        Candidate(
            "heuristic_seller_rate",
            "heuristic",
            {},
            lambda tr, y, cutoff: SellerHistoryHeuristic().fit(tr, y),
            0,
        )
    ]
    for c in (0.01, 0.1):
        cands.append(
            Candidate(
                f"logistic_C{c}",
                "logistic",
                {"C": c},
                lambda tr, y, cutoff, c=c: build_logistic(c).fit(tr, y),
                1,
            )
        )
    for i, cfg in enumerate(sample_lgbm_configs(n_lgbm, seed)):
        cands.append(
            Candidate(
                f"lgbm_{i:02d}",
                "lightgbm",
                cfg.as_params(),
                lambda tr, y, cutoff, cfg=cfg: fit_lgbm(cfg, tr, y, cutoff, seed=seed),
                cfg.complexity,
            )
        )
    for i, params in enumerate(STACK_VARIANTS[:n_stacked]):
        fit = make_fit("stacked", params, seed)
        complexity = (
            params["clf__num_leaves"] * params["clf__n_estimators"]
            + params["reg__num_leaves"] * params["reg__n_estimators"]
            + 1
        )
        cands.append(Candidate(f"stacked_{i:02d}", "stacked", params, fit, complexity))
    return cands


def selection_folds(plan: SplitPlan, n_folds: int) -> list[pd.Timestamp]:
    """Monthly folds whose labels have *matured* by the test start.

    A fold [m, m+1) is evaluated on labels known by m+1+LABEL_MATURITY, which must not be
    after the test start: the last usable fold therefore starts two months before it.
    """
    last = plan.test_start - pd.offsets.MonthBegin(1) - LABEL_MATURITY
    return list(pd.date_range(end=last, periods=n_folds, freq="MS"))


def cross_validate(cand: Candidate, df: pd.DataFrame, folds: list[pd.Timestamp]) -> None:
    for start in folds:
        end = start + pd.offsets.MonthBegin(1)
        train = known_before(df, start)
        # Evaluate on *matured* labels: right after the month ends, the known labels are a
        # heavily biased sample (fast on-time parcels), see dataset.LABEL_MATURITY.
        valid = known_before(purchased_between(df, start, end), end + LABEL_MATURITY)
        model = cand.fit(train, _y(train), start)
        p = model.predict_proba(valid)[:, 1]
        cand.fold_reports.append(classification_report(_y(valid), p))
        cand.oof.append(
            pd.DataFrame(
                {"order_id": valid["order_id"].to_numpy(), "fold": start, "p": p, "y": _y(valid)}
            )
        )


def _fold_lifts(c: Candidate) -> np.ndarray:
    return np.array([r["pr_auc"] / r["prevalence"] for r in c.fold_reports])


def select(cands: list[Candidate]) -> Candidate:
    """Best mean PR-lift, then a *paired* one-standard-error rule toward simpler models.

    All candidates are scored on the same folds, and fold difficulty dominates the variance
    (a strike month is hard for every model). Comparing each candidate with the best one
    through the per-fold *differences* removes that shared component; a candidate is
    "statistically indistinguishable" from the best when the mean difference is within one
    standard error of the differences. Among those, the simplest wins.
    """
    learned = [c for c in cands if c.family != "heuristic"]
    best = max(learned, key=lambda c: c.summary()["cv_pr_lift_mean"])
    best_lifts = _fold_lifts(best)
    eligible = []
    for c in learned:
        d = best_lifts - _fold_lifts(c)
        se = d.std(ddof=1) / np.sqrt(len(d)) if c is not best else 0.0
        if d.mean() <= se:
            eligible.append(c)
    chosen = min(eligible, key=lambda c: (c.complexity, -c.summary()["cv_pr_lift_mean"]))
    log.info(
        "best=%s chosen (paired 1-SE rule)=%s among %d eligible: %s",
        best.name,
        chosen.name,
        len(eligible),
        [c.name for c in eligible],
    )
    return chosen


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _fingerprint(df: pd.DataFrame) -> str:
    return f"{pd.util.hash_pandas_object(df, index=False).sum() & 0xFFFFFFFFFFFF:012x}"


def _champion_score(
    client: MlflowClient, name: str, alias: str, test: pd.DataFrame
) -> tuple[str | None, float | None]:
    try:
        mv = client.get_model_version_by_alias(name, alias)
    except mlflow.exceptions.MlflowException:
        return None, None
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    # Le champion peut avoir été entraîné sur une autre liste de features
    # (ex. v1 = 44 colonnes, v2 = 45) : on lui donne exactement ses colonnes.
    try:
        frame = model[:-1].transform(test)
        final = model[-1]
        cols = getattr(final, "feature_names_in_", None)
        if cols is not None and isinstance(frame, pd.DataFrame) and set(cols) <= set(frame.columns):
            frame = frame[list(cols)]
        p = final.predict_proba(frame)[:, 1]
    except Exception as exc:  # schéma incompatible : champion non comparable
        log.warning("champion v%s not comparable on current features: %s", mv.version, exc)
        return mv.version, None
    return mv.version, classification_report(_y(test), p)["pr_auc"]


def run_training(*, quick: bool = False) -> dict[str, Any]:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    client = MlflowClient()
    seed = settings.random_seed

    plan = SplitPlan()
    df = load_feature_table()
    df = df.loc[df[TIME_COL] >= plan.min_train_start]
    splits = make_splits(df, plan)
    folds = selection_folds(plan, 3 if quick else 8)
    cands = build_candidates(2 if quick else 10, seed, n_stacked=1 if quick else None)
    n_boot = 100 if quick else 1000

    figures = settings.report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=f"train-{pd.Timestamp.now():%Y%m%d-%H%M}") as parent:
        mlflow.set_tags({"git_sha": _git_sha(), "quick": str(quick), "stage": "training"})
        mlflow.log_params(
            {f"plan_{k}": v for k, v in plan.as_dict().items()}
            | {
                "n_features": len(FEATURES),
                "n_folds": len(folds),
                "folds": ",".join(f"{f:%Y-%m}" for f in folds),
                "alert_capacity": ALERT_CAPACITY,
                "feature_table_fingerprint": _fingerprint(df),
                "seed": seed,
            }
        )
        mlflow.log_dict({"features": list(FEATURES)}, "features.json")
        mlflow.log_metrics({f"rows_{k}": v for k, v in splits.sizes().items()})
        mlflow.log_input(
            mlflow.data.from_pandas(splits.train_full, name="ml_order_features", targets=LABEL_COL),
            context="training",
        )
        mlflow.log_input(
            mlflow.data.from_pandas(splits.test, name="ml_order_features", targets=LABEL_COL),
            context="test",
        )

        # ---------------------------------------------------------------- 1-3. selection
        rows = []
        for cand in cands:
            t0 = time.perf_counter()
            cross_validate(cand, df, folds)
            with mlflow.start_run(run_name=cand.name, nested=True):
                mlflow.set_tag("family", cand.family)
                mlflow.log_params(cand.params or {"rule": "seller_late_rate_prior"})
                for i, r in enumerate(cand.fold_reports):
                    mlflow.log_metrics(
                        {
                            "fold_pr_auc": r["pr_auc"],
                            "fold_roc_auc": r["roc_auc"],
                            "fold_pr_lift": r["pr_auc"] / r["prevalence"],
                        },
                        step=i,
                    )
                mlflow.log_metrics(cand.summary() | {"fit_seconds": time.perf_counter() - t0})
            rows.append(
                {"candidate": cand.name, "family": cand.family, **cand.summary(), **cand.params}
            )
            log.info("%-22s %s", cand.name, {k: round(v, 4) for k, v in cand.summary().items()})

        cv_table = pd.DataFrame(rows).sort_values("cv_pr_lift_mean", ascending=False)
        chosen = select(cands)
        mlflow.log_table(cv_table, "cv_results.json")
        mlflow.set_tags({"selected_candidate": chosen.name, "selected_family": chosen.family})

        # ---------------------------------------------------------------- 4. refit & test
        y_test = _y(splits.test)
        blocks = splits.test[TIME_COL].dt.date.to_numpy()
        reference = {c.name: c for c in cands}
        compared = {
            CHAMPION: chosen,
            "logistic regression": reference["logistic_C0.1"],
            "seller-history heuristic": reference["heuristic_seller_rate"],
        }
        test_scores: dict[str, np.ndarray] = {}
        final_model = None
        for label, cand in compared.items():
            model = cand.fit(splits.train_full, _y(splits.train_full), plan.test_start)
            test_scores[label] = model.predict_proba(splits.test)[:, 1]
            if cand is chosen:
                final_model = model

        # 5. threshold from out-of-fold predictions of the last 3 selection months
        oof = pd.concat(chosen.oof[-3:])
        threshold = float(np.quantile(oof["p"], 1 - ALERT_CAPACITY))

        # Static threshold kept for reference: it shows why alerting must be rank-based.
        test_report = classification_report(y_test, test_scores[CHAMPION], threshold)
        test_report |= daily_capacity_alerts(y_test, test_scores[CHAMPION], blocks, ALERT_CAPACITY)
        for metric, fn in {
            "pr_auc": lambda yy, pp: classification_report(yy, pp)["pr_auc"],
            "roc_auc": lambda yy, pp: classification_report(yy, pp)["roc_auc"],
        }.items():
            lo, hi = block_bootstrap_ci(
                y_test, test_scores[CHAMPION], blocks, fn, n_boot=n_boot, seed=seed
            )
            test_report[f"{metric}_ci_low"], test_report[f"{metric}_ci_high"] = lo, hi
        mlflow.log_metrics({f"test_{k}": v for k, v in test_report.items()})
        mlflow.log_metric("alert_threshold", threshold)
        baselines = {}
        for label, p in test_scores.items():
            if label != CHAMPION:
                r = classification_report(y_test, p)
                key = label.split()[0]
                baselines[label] = r
                mlflow.log_metrics(
                    {
                        f"test_baseline_{key}_pr_auc": r["pr_auc"],
                        f"test_baseline_{key}_roc_auc": r["roc_auc"],
                    }
                )

        # ---------------------------------------------------------------- figures
        figs = [
            plots.pr_curves(y_test, test_scores, figures / "pr_curves_test.png"),
            plots.reliability(y_test, test_scores[CHAMPION], figures / "calibration_test.png"),
        ]
        sample = splits.test.sample(min(5000, len(splits.test)), random_state=seed)
        contrib = explain(final_model, sample)
        if contrib is not None:
            figs.append(plots.shap_importance(contrib, figures / "shap_importance.png"))
        if hasattr(final_model, "stacker_weights"):
            mlflow.log_params(
                {f"stacker_{k}": round(v, 6) for k, v in final_model.stacker_weights.items()}
            )
        for f in figs:
            mlflow.log_artifact(str(f), "figures")

        # ---------------------------------------------------------------- 6. register & promote
        example = splits.test[list(FEATURES)].head(5)
        signature = infer_signature(example, final_model.predict_proba(example)[:, 1])
        info = mlflow.sklearn.log_model(
            sk_model=final_model,
            name="model",
            signature=signature,
            input_example=example,
            pyfunc_predict_fn="predict_proba",
            code_paths=[str(Path(olist.__file__).parent)],
            registered_model_name=settings.registered_model_name,
            skops_trusted_types=_trusted_types(final_model),
            metadata={
                "alert_threshold": threshold,
                "alert_capacity": ALERT_CAPACITY,
                "train_cutoff": str(plan.test_start.date()),
            },
        )
        version = info.registered_model_version
        client.set_model_version_tag(
            settings.registered_model_name, version, "alert_threshold", f"{threshold:.6f}"
        )
        client.set_model_version_tag(
            settings.registered_model_name, version, "candidate", chosen.name
        )
        client.set_model_version_tag(
            settings.registered_model_name, version, "test_pr_auc", f"{test_report['pr_auc']:.4f}"
        )

        old_version, old_score = _champion_score(
            client, settings.registered_model_name, settings.champion_alias, splits.test
        )
        promoted = old_score is None or test_report["pr_auc"] > old_score
        alias = settings.champion_alias if promoted else "challenger"
        client.set_registered_model_alias(settings.registered_model_name, alias, version)
        mlflow.set_tags(
            {
                "promoted": str(promoted),
                "previous_champion": str(old_version),
                "registered_version": str(version),
            }
        )
        log.info(
            "registered v%s as @%s (previous champion v%s pr_auc=%s, new=%.4f)",
            version,
            alias,
            old_version,
            old_score,
            test_report["pr_auc"],
        )

        summary = {
            "run_id": parent.info.run_id,
            "model_version": version,
            "alias": alias,
            "selected_candidate": chosen.name,
            "selected_params": chosen.params,
            "alert_threshold": threshold,
            "splits": splits.sizes(),
            "cv": cv_table.to_dict(orient="records"),
            "test": test_report,
            "test_baselines": baselines,
        }
        _write_report(summary)
        mlflow.log_dict(summary, "training_summary.json")
        return summary


_TRUSTED_PREFIXES = ("olist.", "lightgbm.", "sklearn.", "numpy.", "collections.")


def _trusted_types(model: Any) -> list[str]:
    """Types to whitelist for MLflow's safe (skops) serialisation, restricted to known packages.

    MLflow refuses to pickle arbitrary code by default. Rather than disabling that protection,
    we list the types the artefact contains and fail loudly if anything outside our own
    package and well-known libraries shows up.
    """
    import skops.io

    found = skops.io.get_untrusted_types(data=skops.io.dumps(model))
    unknown = [t for t in found if not t.startswith(_TRUSTED_PREFIXES)]
    if unknown:
        raise TypeError(f"refusing to serialise unexpected types: {unknown}")
    return found


def _write_report(summary: dict[str, Any]) -> None:
    report_dir = get_settings().report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=report_dir, delete=False, suffix=".tmp") as fh:
        json.dump(summary, fh, indent=2, default=str)
    Path(fh.name).replace(report_dir / "training_summary.json")
