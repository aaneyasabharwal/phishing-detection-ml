"""Shared fixtures for the test suite.

Tests never touch MongoDB, AWS or the network. Everything the pipeline writes
(artifacts, models, MLflow runs, reports, logs) goes into pytest's temporary
directories via environment variables, so the repository stays clean.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("LOG_DIR", str(Path(os.getenv("TMP", "/tmp")) / "phishing-test-logs"))

DATA_PATH = REPO_ROOT / "Network_Data" / "phisingData.csv"
SCHEMA_PATH = REPO_ROOT / "data_schema" / "schema.yaml"
SAMPLE_PREDICT_CSV = REPO_ROOT / "valid_data" / "test.csv"
TARGET = "Result"


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def schema_dict() -> dict:
    with open(SCHEMA_PATH, "rb") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def schema_columns(schema_dict) -> list[str]:
    """Column names in schema order (the schema stores a list of {name: dtype})."""
    return [next(iter(item)) for item in schema_dict["columns"]]


@pytest.fixture(scope="session")
def schema():
    from networksecurity.components.data_validation import DataSchema

    return DataSchema.load(SCHEMA_PATH)


@pytest.fixture(scope="session")
def params() -> dict:
    from networksecurity.config import load_params

    return load_params(REPO_ROOT / "config" / "params.yaml")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings whose every output directory lives in tmp_path."""
    from networksecurity.config import Settings

    monkeypatch.delenv("MONGO_DB_URL", raising=False)
    base = Settings.from_env()
    return replace(
        base,
        data_source="csv",
        data_file_path=DATA_PATH,
        artifacts_dir=tmp_path / "Artifacts",
        model_store_dir=tmp_path / "model_store",
        reports_dir=tmp_path / "reports",
        monitoring_dir=tmp_path / "monitoring",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        training_profile="quick",
        admin_api_key="test-admin-key",
    )


@pytest.fixture(scope="session")
def prepared(params):
    """The real M1 data preparation (clean + split) on the full dataset."""
    from networksecurity.config import Settings
    from networksecurity.pipeline.data_pipeline import prepare_data

    settings = replace(Settings.from_env(), data_source="csv", data_file_path=DATA_PATH)
    return prepare_data(settings, params)


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory, prepared, params):
    """Train once (quick grids) into a temporary model store / MLflow DB, reused by
    the model, explainability, API and retraining tests."""
    from networksecurity.config import Settings
    from networksecurity.pipeline.training_pipeline import run_training

    root = tmp_path_factory.mktemp("trained")
    settings = replace(
        Settings.from_env(),
        data_source="csv",
        data_file_path=DATA_PATH,
        artifacts_dir=root / "Artifacts",
        model_store_dir=root / "model_store",
        reports_dir=root / "reports",
        monitoring_dir=root / "monitoring",
        mlflow_tracking_uri=f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        training_profile="quick",
        admin_api_key="test-admin-key",
    )
    result = run_training(settings, params, prepared=prepared, trigger="test")
    # A small URL model (quick profile: 6,000 sites) in the same model store, for the
    # URL-model, API and dashboard tests.
    import copy

    from networksecurity.url_model.train import run_url_training

    # 6,000 sites are too few for the real URL gate, so the tests use a relaxed one to get a
    # champion to serve; the gate itself is tested separately.
    url_params = copy.deepcopy(params)
    url_params["url_model"]["acceptance"].update(min_f1=0.5, min_recall=0.4, min_roc_auc=0.7,
                                                 max_false_positive_rate=0.3)
    run_url_training(settings, url_params, profile="quick")
    return settings, result


@pytest.fixture
def sample_df(raw_df) -> pd.DataFrame:
    """A small, stratified, reproducible sample of the raw dataset."""
    return (
        raw_df.drop_duplicates()
        .groupby(TARGET, group_keys=False)
        .apply(lambda g: g.sample(n=200, random_state=0))
        .reset_index(drop=True)
    )


# Every test file belongs to exactly one CI stage (see .github/workflows/ci.yml).
_STAGES = {
    "unit": {"test_dataset", "test_validation", "test_data_pipeline", "test_drift", "test_ingestion",
             "test_model_store", "test_repository_hygiene", "test_url_features",
             "test_url_model_units"},
    "integration": {"test_model_training", "test_explainability", "test_retraining",
                    "test_url_model_training"},
    "api": {"test_api", "test_url_api"},
    "dashboard": {"test_dashboard"},
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        module = Path(str(item.fspath)).stem
        stage = next((s for s, files in _STAGES.items() if module in files), None)
        if stage is None:
            raise pytest.UsageError(f"{module}.py is not assigned to a CI stage in conftest.py")
        item.add_marker(getattr(pytest.mark, stage))
