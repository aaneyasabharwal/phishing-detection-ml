"""MLflow experiment tracking and model registry.

One parent run per training execution, with a nested run per candidate algorithm
(its hyperparameters, CV metrics and timings). The final model is logged with a
signature and registered as a new version of the registered model; version tags
mirror the approval status in the local model store, and the alias "champion"
points at the served version.

Default backend: a local SQLite database (mlflow.db), which supports the model
registry without running a server. View with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
logging.getLogger("alembic").setLevel(logging.WARNING)
from typing import Any

import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from networksecurity.config import REPO_ROOT, Settings
from networksecurity.logging.logger import get_logger

logger = get_logger(__name__)


def git_revision() -> dict[str, str]:
    """Commit hash and whether the working tree had uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return {"git_commit": commit, "git_dirty": str(bool(dirty)).lower()}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def setup_mlflow(settings: Settings) -> str:
    """Point MLflow at the configured backend and return the experiment id."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    experiment = mlflow.get_experiment_by_name(settings.mlflow_experiment)
    if experiment is not None:
        experiment_id = experiment.experiment_id
    else:
        artifact_root = (settings.artifacts_dir.parent / "mlartifacts").resolve()
        if settings.mlflow_tracking_uri.startswith("sqlite:///"):
            db_path = Path(settings.mlflow_tracking_uri.removeprefix("sqlite:///"))
            artifact_root = (db_path.parent / "mlartifacts").resolve()
        experiment_id = mlflow.create_experiment(settings.mlflow_experiment,
                                                 artifact_location=artifact_root.as_uri())
    mlflow.set_experiment(experiment_id=experiment_id)  # runs go here, not to "Default"
    return experiment_id


def log_candidate_run(result, parent_tags: dict[str, str]) -> None:
    with mlflow.start_run(run_name=result.display_name, nested=True):
        mlflow.set_tags({**parent_tags, "candidate": result.key, "encoding": result.encoding,
                         "eligible": str(result.eligible)})
        mlflow.log_params({k.replace("model__", ""): v for k, v in result.best_params.items()})
        mlflow.log_param("configurations_tried", result.n_configurations)
        mlflow.log_metrics({f"cv_{k}": v for k, v in result.cv_mean.items()})
        mlflow.log_metrics({f"cv_{k}_std": v for k, v in result.cv_std.items()})
        mlflow.log_metrics({"train_f1": result.train_mean["f1"],
                            "overfit_gap_f1": result.overfit_gap_f1,
                            "search_seconds": result.search_seconds,
                            "inference_ms_per_1000_rows": result.inference_ms_per_1000})


def log_final_model(model, X_example, registered_model_name: str) -> str | None:
    """Log the calibrated pipeline with a signature and register a new version."""
    import warnings

    with warnings.catch_warnings():
        # Inputs are validated integer codes and can never be missing, so MLflow's hint
        # about integer columns and missing values does not apply.
        warnings.filterwarnings("ignore", message=".*Integer columns in Python.*")
        signature = infer_signature(X_example, model.predict_proba(X_example)[:, 1])
        info = mlflow.sklearn.log_model(
            model, artifact_path="model", signature=signature,
            input_example=X_example.head(3), registered_model_name=registered_model_name,
        )
    version = getattr(info, "registered_model_version", None)
    return str(version) if version is not None else None


def tag_model_version(settings: Settings, mlflow_version: str | None, tags: dict[str, Any]) -> None:
    if not mlflow_version:
        return
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    for key, value in tags.items():
        client.set_model_version_tag(settings.registered_model_name, mlflow_version, key, str(value))


def set_champion_alias(settings: Settings, mlflow_version: str | None) -> None:
    if not mlflow_version:
        return
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.set_registered_model_alias(settings.registered_model_name, "champion", mlflow_version)
