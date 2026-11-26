"""M2: candidate models, CV-only selection, calibration, evaluation, serialization, MLflow."""
import json

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.model_selection import GridSearchCV

from networksecurity.components import model_evaluation as ev
from networksecurity.components.model_trainer import (
    CANDIDATES,
    CandidateResult,
    false_positive_rate,
    run_experiments,
    select_best,
)
from networksecurity.registry.model_store import ModelStore


def test_five_algorithms_plus_baseline_are_defined():
    eligible = {k for k, s in CANDIDATES.items() if s.eligible}
    assert eligible == {"logistic_regression", "decision_tree", "random_forest",
                        "gradient_boosting", "adaboost"}
    assert CANDIDATES["dummy"].eligible is False
    assert CANDIDATES["logistic_regression"].encoding == "onehot"
    assert all(CANDIDATES[k].encoding == "ordinal" for k in eligible - {"logistic_regression"})


def test_every_full_grid_targets_a_real_model_parameter(params, schema):
    from networksecurity.components.model_trainer import build_pipeline

    for key, grid in params["profiles"]["full"].items():
        pipeline = build_pipeline(CANDIDATES[key], schema, seed=0)
        valid = pipeline.get_params()
        for name in grid:
            assert name in valid, f"{key}: unknown hyperparameter {name}"


def _result(key, f1, auc, eligible=True):
    return CandidateResult(key, key, "ordinal", eligible, {}, {"f1": f1, "roc_auc": auc},
                           {}, {"f1": f1}, 1, 0.0, 0.0, 0.0, None)


def test_selection_uses_cv_metric_and_ignores_baseline():
    results = [_result("a", 0.90, 0.95), _result("b", 0.93, 0.94),
               _result("dummy", 0.99, 0.99, eligible=False)]
    assert select_best(results, "f1", "roc_auc").key == "b"


def test_selection_tie_breaker():
    results = [_result("a", 0.93001, 0.95), _result("b", 0.92999, 0.97)]
    assert select_best(results, "f1", "roc_auc").key == "b"  # equal F1 at 4 dp


def test_false_positive_rate_helper():
    assert false_positive_rate([0, 0, 0, 1], [1, 0, 0, 1]) == pytest.approx(1 / 3)


def test_binary_metrics_hand_computed():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    proba = [0.9, 0.8, 0.3, 0.6, 0.2, 0.1, 0.1, 0.05]
    m = ev.binary_metrics(y, proba, 0.5)
    assert m["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 1, "tp": 2}
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["false_positive_rate"] == pytest.approx(1 / 5)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert 0 <= m["brier_score"] <= 1


def test_model_selection_only_ever_sees_the_training_split(prepared, params, schema, monkeypatch):
    """Spy on every GridSearchCV.fit call: the rows must be exactly the training rows."""
    seen = []
    original_fit = GridSearchCV.fit

    def spy(self, X, y=None, **kw):
        seen.append(X)
        return original_fit(self, X, y, **kw)

    monkeypatch.setattr(GridSearchCV, "fit", spy)
    X_train, y_train = prepared.xy("train")
    run_experiments(X_train, y_train, schema, params, "quick", ["decision_tree", "dummy"])
    X_val, _ = prepared.xy("validation")
    X_test, _ = prepared.xy("test")
    held_out = pd.concat([X_val, X_test])
    for X in seen:
        assert len(X) == len(X_train)
        assert X.merge(held_out, how="inner").empty


def test_cv_results_are_reproducible(prepared, params, schema):
    X, y = prepared.xy("train")
    a = run_experiments(X, y, schema, params, "quick", ["random_forest"])[0]
    b = run_experiments(X, y, schema, params, "quick", ["random_forest"])[0]
    assert a.cv_mean == b.cv_mean


# ---------------------------------------------------------------- trained pipeline

def test_training_result_and_gate(trained_env):
    settings, result = trained_env
    assert result.selected_model in {s.display_name for s in CANDIDATES.values() if s.eligible}
    assert {c["name"] for c in result.gate["checks"]} >= {"f1", "recall", "roc_auc",
                                                          "false_positive_rate", "cv_test_f1_gap"}
    assert set(result.comparison["key"]) == set(CANDIDATES)
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                   "false_positive_rate"):
        assert 0.0 <= result.test_metrics[metric] <= 1.0
    # Every model clearly beats the no-skill baseline in cross-validation.
    table = result.comparison.set_index("key")
    assert (table.drop("dummy")["cv_roc_auc_mean"] > table.loc["dummy", "cv_roc_auc_mean"] + 0.3).all()


def test_selected_model_is_the_best_cv_candidate(trained_env):
    _, result = trained_env
    eligible = result.comparison[result.comparison["eligible"]]
    assert eligible.iloc[0]["model"] == result.selected_model
    assert eligible.iloc[0]["cv_f1_mean"] == eligible["cv_f1_mean"].max()


def test_reports_and_figures_are_written(trained_env):
    settings, result = trained_env
    reports = settings.reports_dir
    for name in ("model_comparison.csv", "model_comparison.json", "evaluation.json",
                 "classification_report.txt", "shap_global.json"):
        assert (reports / name).exists(), name
    for key in ("cv_comparison", "roc_validation", "pr_validation", "confusion_test", "roc_test",
                "pr_test", "calibration_test", "threshold_validation", "shap_importance",
                "shap_summary"):
        assert result.reports[key].endswith(".png") and (reports / "figures").exists()
    evaluation = json.loads((reports / "evaluation.json").read_text())
    assert evaluation["selection_rule"].startswith("highest mean 5-fold CV f1")
    assert "phishing" in (reports / "classification_report.txt").read_text()


def test_saved_bundle_round_trip_gives_identical_predictions(trained_env, prepared):
    settings, result = trained_env
    bundle = ModelStore(settings.model_store_dir).load_bundle(result.version)
    X_test, y_test = prepared.xy("test")
    proba = bundle["model"].predict_proba(X_test)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    recomputed = ev.binary_metrics(y_test, proba, bundle["metadata"]["decision_threshold"])
    assert recomputed["f1"] == pytest.approx(result.test_metrics["f1"], abs=1e-4)
    assert bundle["metadata"]["feature_columns"] == list(X_test.columns)
    assert bundle["metadata"]["code_version"]["git_commit"]
    assert bundle["metadata"]["data"]["clean_sha256"] == prepared.clean_sha256


def test_calibrated_model_wraps_the_selected_pipeline(trained_env):
    settings, result = trained_env
    bundle = ModelStore(settings.model_store_dir).load_bundle(result.version)
    calibrated = bundle["model"]
    assert type(calibrated).__name__ == "CalibratedClassifierCV"
    assert calibrated.calibrated_classifiers_[0].estimator is not None
    assert bundle["metadata"]["calibration"] == "sigmoid"


def test_prediction_is_consistent_for_the_same_input(trained_env, prepared):
    settings, result = trained_env
    bundle = ModelStore(settings.model_store_dir).load_bundle()
    X, _ = prepared.xy("test")
    np.testing.assert_array_equal(bundle["model"].predict_proba(X.head(20)),
                                  bundle["model"].predict_proba(X.head(20)))


def test_mlflow_run_and_registered_version(trained_env):
    settings, result = trained_env
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    run = client.get_run(result.mlflow_run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    assert experiment.name == settings.mlflow_experiment  # not MLflow's "Default"
    assert run.data.tags["model_version"] == result.version
    assert "test_f1" in run.data.metrics and "cv_f1" in run.data.metrics
    children = client.search_runs([run.info.experiment_id],
                                  filter_string=f"tags.mlflow.parentRunId = '{run.info.run_id}'")
    assert len(children) == len(CANDIDATES)
    version = client.get_model_version(settings.registered_model_name, result.mlflow_model_version)
    assert version.tags["local_version"] == result.version
    assert version.tags["approval_status"] in {"approved", "rejected"}
    if result.promoted:
        alias = client.get_model_version_by_alias(settings.registered_model_name, "champion")
        assert str(alias.version) == result.mlflow_model_version
