"""End-to-end training pipeline.

    1. Prepare data (M1): validate, de-duplicate, remove conflicts, stratified split.
    2. Tune every candidate with stratified k-fold GridSearchCV on the TRAIN split.
    3. Select the best model by mean CV F1 (phishing). Validation/test are not used.
    4. Calibrate its probabilities on the VALIDATION split (Platt/sigmoid scaling).
    5. Evaluate the calibrated model ONCE on the untouched TEST split.
    6. Explain it with SHAP (global importance on the test split).
    7. Save a versioned bundle; run the acceptance gate (absolute thresholds and,
       if a champion exists, a comparison on the same test split); promote only if
       the gate passes.
    8. Track everything in MLflow and write the reports used by the dashboard.

Run:  python main.py          (or python -m networksecurity.pipeline.training_pipeline)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV

from networksecurity.components import model_evaluation as ev
from networksecurity.components.data_validation import LABEL_NAMES
from networksecurity.components.model_trainer import (
    CANDIDATES,
    CandidateResult,
    comparison_table,
    run_experiments,
    select_best,
)
from networksecurity.config import Settings, load_params
from networksecurity.logging.logger import get_logger
from networksecurity.pipeline.data_pipeline import PreparedData, prepare_data
from networksecurity.registry import tracking
from networksecurity.registry.model_store import ModelStore, assess_candidate
from networksecurity.utils.main_utils.utils import write_json

logger = get_logger(__name__)


@dataclass
class TrainingResult:
    version: str
    selected_model: str
    promoted: bool
    gate: dict[str, Any]
    test_metrics: dict[str, Any]
    validation_metrics: dict[str, Any]
    comparison: pd.DataFrame
    mlflow_run_id: str | None
    mlflow_model_version: str | None
    run_dir: Path
    reports: dict[str, str] = field(default_factory=dict)


def _champion_metrics_on(store: ModelStore, X_test, y_test, threshold: float):
    """Re-score the current champion on THIS test split, so the comparison is fair."""
    version = store.champion_version()
    if version is None:
        return None, None
    bundle = store.load_bundle(version)
    proba = bundle["model"].predict_proba(X_test)[:, 1]
    return version, ev.rounded(ev.binary_metrics(y_test, proba, threshold))


def write_model_reports(
    reports_dir: Path,
    table: pd.DataFrame,
    candidate_curves: dict[str, Any],
    evaluation: dict[str, Any],
    calibration_curves: dict[str, Any],
) -> dict[str, str]:
    figures = reports_dir / "figures" / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(reports_dir / "model_comparison.csv", index=False)
    paths = {"comparison_csv": str(reports_dir / "model_comparison.csv")}
    write_json(reports_dir / "model_comparison.json", table.to_dict(orient="records"))
    write_json(reports_dir / "evaluation.json", evaluation)
    (reports_dir / "classification_report.txt").write_text(
        evaluation["test"]["classification_report"], encoding="utf-8")

    test_cm = evaluation["test"]["metrics"]["confusion_matrix"]
    model_name = evaluation["selected_model"]["display_name"]
    paths.update({
        "cv_comparison": str(ev.plot_cv_comparison(table, figures / "cv_comparison.png")),
        "roc_validation": str(ev.plot_curves(
            candidate_curves, "roc", "ROC curves: tuned candidates (validation split)",
            figures / "roc_validation.png")),
        "pr_validation": str(ev.plot_curves(
            {k: {**v, "score": v["pr_auc"]} for k, v in candidate_curves.items()}, "pr",
            "Precision-recall: tuned candidates (validation split)",
            figures / "pr_validation.png")),
        "confusion_test": str(ev.plot_confusion_matrix(
            test_cm, f"{model_name}: confusion matrix (test split)",
            figures / "confusion_matrix_test.png")),
        "roc_test": str(ev.plot_curves(
            {model_name: {"points": evaluation["test"]["curves"],
                          "score": evaluation["test"]["metrics"]["roc_auc"]}},
            "roc", f"{model_name}: ROC curve (test split)", figures / "roc_test.png")),
        "pr_test": str(ev.plot_curves(
            {model_name: {"points": evaluation["test"]["curves"],
                          "score": evaluation["test"]["metrics"]["pr_auc"]}},
            "pr", f"{model_name}: precision-recall (test split)", figures / "pr_test.png")),
        "calibration_test": str(ev.plot_calibration(
            calibration_curves, figures / "calibration_test.png")),
        "threshold_validation": str(ev.plot_threshold_analysis(
            evaluation["validation"]["threshold_table"], evaluation["decision_threshold"],
            figures / "threshold_validation.png")),
    })
    return paths


def run_training(
    settings: Settings | None = None,
    params: dict[str, Any] | None = None,
    prepared: PreparedData | None = None,
    candidates: list[str] | None = None,
    promote: bool = True,
    write_reports: bool = True,
    trigger: str = "manual",
) -> TrainingResult:
    settings = settings or Settings.from_env()
    params = params or load_params(settings.params_path)
    profile = settings.training_profile
    train_cfg = params["training"]
    threshold = float(train_cfg["decision_threshold"])
    seed = params["seed"]
    started = time.perf_counter()

    # 1. Data --------------------------------------------------------------------
    data = prepared or prepare_data(settings, params)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = settings.artifacts_dir / run_stamp
    data.split.save(run_dir / "data")
    write_json(run_dir / "data" / "data_summary.json", data.summary())
    X_train, y_train = data.xy("train")
    X_val, y_val = data.xy("validation")
    X_test, y_test = data.xy("test")

    # 2-3. Cross-validated tuning and selection (train split only) ---------------
    results = run_experiments(X_train, y_train, data.schema, params, profile, candidates)
    best = select_best(results, train_cfg["selection_metric"], train_cfg["tie_breaker"])
    table = comparison_table(results)
    logger.info("Selected %s (CV F1 %.4f)", best.display_name, best.cv_mean["f1"])

    # Candidate curves on the validation split (reporting only; selection is done).
    candidate_curves = {}
    for r in results:
        if not r.eligible:
            continue
        proba = r.best_estimator.predict_proba(X_val)[:, 1]
        m = ev.binary_metrics(y_val, proba, threshold)
        candidate_curves[r.display_name] = {"points": ev.curve_points(y_val, proba),
                                            "score": m["roc_auc"], "pr_auc": m["pr_auc"]}

    # 4. Calibration on the validation split -------------------------------------
    calibrated = CalibratedClassifierCV(best.best_estimator, method=train_cfg["calibration_method"],
                                        cv="prefit")
    calibrated.fit(X_val, y_val)
    val_uncal = best.best_estimator.predict_proba(X_val)[:, 1]
    val_cal = calibrated.predict_proba(X_val)[:, 1]
    validation = {
        "uncalibrated": ev.rounded(ev.binary_metrics(y_val, val_uncal, threshold)),
        "calibrated": ev.rounded(ev.binary_metrics(y_val, val_cal, threshold)),
        "threshold_table": ev.threshold_table(y_val, val_cal),
    }

    # 5. Single final evaluation on the untouched test split ---------------------
    test_cal = calibrated.predict_proba(X_test)[:, 1]
    test_uncal = best.best_estimator.predict_proba(X_test)[:, 1]
    test_metrics = ev.rounded(ev.binary_metrics(y_test, test_cal, threshold))
    test_uncal_metrics = ev.rounded(ev.binary_metrics(y_test, test_uncal, threshold))
    test_block = {
        "metrics": test_metrics,
        "uncalibrated_metrics": test_uncal_metrics,
        "classification_report": ev.report_text(y_test, test_cal, threshold),
        "curves": ev.curve_points(y_test, test_cal),
    }
    calibration_curves = {
        f"{best.display_name} (uncalibrated)": {"points": ev.curve_points(y_test, test_uncal),
                                                "brier": test_uncal_metrics["brier_score"]},
        f"{best.display_name} (calibrated)": {"points": test_block["curves"],
                                              "brier": test_metrics["brier_score"]},
    }

    # 6. Explainability (SHAP) on the selected model ------------------------------
    from networksecurity.components.explainability import global_explanation

    background = X_train.sample(n=min(200, len(X_train)), random_state=seed)
    explain_rows = X_test.sample(n=min(500, len(X_test)), random_state=seed)
    shap_global = global_explanation(best.best_estimator, background, explain_rows, data.schema)

    # 7. Versioned bundle, acceptance gate, promotion ----------------------------
    store = ModelStore(settings.model_store_dir)
    champion_version, champion_metrics = _champion_metrics_on(store, X_test, y_test, threshold)
    decision = assess_candidate(test_metrics, best.cv_mean["f1"], params["acceptance"],
                                champion_metrics)
    revision = tracking.git_revision()
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "trigger": trigger,
        "selected_model": {"key": best.key, "display_name": best.display_name,
                           "encoding": best.encoding,
                           "best_params": {k.replace("model__", ""): v
                                           for k, v in best.best_params.items()}},
        "feature_columns": list(data.schema.feature_columns),
        "allowed_values": {k: list(v) for k, v in data.schema.allowed_values.items()},
        "label_names": LABEL_NAMES,
        "positive_class": "phishing (1)",
        "decision_threshold": threshold,
        "calibration": train_cfg["calibration_method"],
        "training_profile": profile,
        "seed": seed,
        "data": data.summary(),
        "cv_metrics": {k: round(v, 4) for k, v in best.cv_mean.items()},
        "validation_metrics": validation["calibrated"],
        "test_metrics": test_metrics,
        "gate": decision.as_dict(),
        "compared_with_champion": champion_version,
        "code_version": revision,
        "library_versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__,
                             "pandas": pd.__version__},
    }
    bundle = {
        "model": calibrated,
        "base_model": best.best_estimator,
        "background": background.reset_index(drop=True),
        "shap_global": shap_global,
        "reference_profile": data.reference_profile,
        "metadata": metadata,
    }
    version = store.save_candidate(bundle, {
        "model": best.display_name, "test_f1": test_metrics["f1"],
        "test_recall": test_metrics["recall"], "test_roc_auc": test_metrics["roc_auc"],
        "cv_f1": round(best.cv_mean["f1"], 4), "trigger": trigger,
        "data_sha256": data.clean_sha256,
    })
    write_json(store.version_dir(version) / "reference_profile.json", data.reference_profile)
    store.record_decision(version, decision)
    promoted = False
    if decision.approved and promote:
        store.promote(version, reason=f"{trigger}: passed acceptance gate")
        promoted = True
    logger.info("Version %s %s%s", version, "approved" if decision.approved else "rejected",
                " and promoted to champion" if promoted else "")

    # 8. Reports and MLflow ---------------------------------------------------------
    evaluation = {
        "generated_at": metadata["created_at"],
        "model_version": version,
        "selected_model": metadata["selected_model"],
        "selection_rule": f"highest mean {train_cfg['cv_folds']}-fold CV "
                          f"{train_cfg['selection_metric']} on the training split "
                          f"(tie-breaker {train_cfg['tie_breaker']})",
        "decision_threshold": threshold,
        "calibration": train_cfg["calibration_method"],
        "data": data.summary(),
        "validation": validation,
        "test": test_block,
        "candidate_validation_curves": {k: {"roc_auc": round(v["score"], 4),
                                            "pr_auc": round(v["pr_auc"], 4),
                                            **v["points"]} for k, v in candidate_curves.items()},
        "gate": decision.as_dict(),
        "promoted": promoted,
    }
    report_paths: dict[str, str] = {}
    if write_reports:
        report_paths = write_model_reports(settings.reports_dir, table, candidate_curves,
                                           evaluation, calibration_curves)
        from networksecurity.components.explainability import write_global_reports

        report_paths.update(write_global_reports(shap_global, settings.reports_dir))
        from networksecurity.pipeline.data_pipeline import data_quality_report, write_data_quality

        write_data_quality(data_quality_report(data, params), settings.reports_dir)

    tracking.setup_mlflow(settings)
    tags = {"model_version": version, "trigger": trigger, "data_sha256": data.clean_sha256,
            "raw_data_sha256": data.raw_sha256, "training_profile": profile, **revision}
    mlflow_version = None
    with mlflow.start_run(run_name=f"training {version}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params({"seed": seed, "cv_folds": train_cfg["cv_folds"],
                           "selection_metric": train_cfg["selection_metric"],
                           "calibration": train_cfg["calibration_method"],
                           "decision_threshold": threshold,
                           "conflict_strategy": params["data"]["conflict_strategy"],
                           "train_rows": len(X_train), "validation_rows": len(X_val),
                           "test_rows": len(X_test), "selected_model": best.display_name})
        for r in results:
            tracking.log_candidate_run(r, {"model_version": version})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()
                            if isinstance(v, (int, float))})
        mlflow.log_metrics({f"validation_{k}": v for k, v in validation["calibrated"].items()
                            if isinstance(v, (int, float))})
        mlflow.log_metrics({f"cv_{k}": v for k, v in best.cv_mean.items()})
        mlflow.log_dict(decision.as_dict(), "gate_decision.json")
        mlflow.log_dict(data.summary(), "data_summary.json")
        mlflow.log_text(table.to_csv(index=False), "model_comparison.csv")
        for path in report_paths.values():
            if str(path).endswith(".png"):
                mlflow.log_artifact(path, artifact_path="figures")
        mlflow_version = tracking.log_final_model(calibrated, X_train.head(50),
                                                  settings.registered_model_name)
        run_id = run.info.run_id
    tracking.tag_model_version(settings, mlflow_version, {
        "local_version": version, "approval_status": "approved" if decision.approved else "rejected",
        "model": best.display_name})
    if promoted:
        tracking.set_champion_alias(settings, mlflow_version)

    registry = json.loads(store.registry_path.read_text(encoding="utf-8"))
    registry["versions"][version]["mlflow_run_id"] = run_id
    registry["versions"][version]["mlflow_model_version"] = mlflow_version
    store._write(registry)

    logger.info("Training finished in %.1fs", time.perf_counter() - started)
    return TrainingResult(version, best.display_name, promoted, decision.as_dict(), test_metrics,
                          validation["calibrated"], table, run_id, mlflow_version, run_dir,
                          report_paths)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train, evaluate and register a phishing model.")
    parser.add_argument("--profile", choices=["full", "quick"], help="hyperparameter grid size")
    parser.add_argument("--no-promote", action="store_true",
                        help="register and assess the model but never make it the champion")
    parser.add_argument("--models", nargs="+", choices=list(CANDIDATES),
                        help="train only these candidates")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.profile:
        settings = replace(settings, training_profile=args.profile)
    result = run_training(settings, candidates=args.models, promote=not args.no_promote)

    print("\nModel comparison (5-fold CV on the training split):")
    print(result.comparison[["model", "cv_f1_mean", "cv_f1_std", "cv_roc_auc_mean",
                             "cv_recall_mean", "cv_fpr_mean", "overfit_gap_f1"]].to_string(index=False))
    print(f"\nSelected: {result.selected_model}  ->  version {result.version}")
    print("Test metrics (calibrated, threshold "
          f"{result.test_metrics['threshold']}):")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                "false_positive_rate", "brier_score"):
        print(f"  {key:>20}: {result.test_metrics[key]:.4f}")
    status = "PROMOTED to champion" if result.promoted else (
        "approved (not promoted)" if result.gate["approved"] else "REJECTED by acceptance gate")
    print(f"\nGate: {status}")
    for check in result.gate["checks"]:
        print(f"  [{'pass' if check['passed'] else 'FAIL'}] {check['name']}: "
              f"{check['value']} ({check['rule']} {check['limit']})")


if __name__ == "__main__":
    main()


__all__ = ["run_training", "TrainingResult", "CandidateResult"]
