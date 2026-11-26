"""Paths, settings and parameters, resolved from environment variables and config files.

Paths default to locations inside the repository, so the project works from a fresh
clone, and every one can be overridden with an environment variable (used by Docker
and by the tests).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Create a fresh instance with `Settings.from_env()`."""

    data_source: str
    data_file_path: Path
    schema_path: Path
    params_path: Path
    artifacts_dir: Path
    model_store_dir: Path
    reports_dir: Path
    monitoring_dir: Path
    mlflow_tracking_uri: str
    mlflow_experiment: str
    registered_model_name: str
    training_profile: str
    admin_api_key: str | None = field(repr=False, default=None)
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> "Settings":
        model_store = _path_from_env("MODEL_STORE_DIR", REPO_ROOT / "model_store")
        default_tracking = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
        origins = os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
        return cls(
            data_source=os.getenv("DATA_SOURCE", "csv").strip().lower(),
            data_file_path=_path_from_env(
                "DATA_FILE_PATH", REPO_ROOT / "Network_Data" / "phisingData.csv"
            ),
            schema_path=_path_from_env("SCHEMA_PATH", REPO_ROOT / "data_schema" / "schema.yaml"),
            params_path=_path_from_env("PARAMS_PATH", REPO_ROOT / "config" / "params.yaml"),
            artifacts_dir=_path_from_env("ARTIFACTS_DIR", REPO_ROOT / "Artifacts"),
            model_store_dir=model_store,
            reports_dir=_path_from_env("REPORTS_DIR", REPO_ROOT / "reports"),
            monitoring_dir=_path_from_env("MONITORING_DIR", REPO_ROOT / "monitoring"),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", default_tracking),
            mlflow_experiment=os.getenv("MLFLOW_EXPERIMENT", "phishing-detection"),
            registered_model_name=os.getenv("REGISTERED_MODEL_NAME", "phishing-detector"),
            training_profile=os.getenv("TRAINING_PROFILE", "full"),
            admin_api_key=os.getenv("ADMIN_API_KEY") or None,
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
        )


@lru_cache(maxsize=8)
def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_params(path: Path | None = None) -> dict[str, Any]:
    """Load config/params.yaml (cached; returns a copy safe to modify)."""
    import copy

    return copy.deepcopy(_load_yaml(str(path or Settings.from_env().params_path)))


def load_schema(path: Path | None = None) -> dict[str, Any]:
    import copy

    return copy.deepcopy(_load_yaml(str(path or Settings.from_env().schema_path)))
