"""Shared fixtures for the test suite.

Tests never touch MongoDB, AWS or the network. Anything the pipeline writes
(artifacts, models, MLflow runs) goes into pytest's temporary directories.
"""
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "Network_Data" / "phisingData.csv"
SCHEMA_PATH = REPO_ROOT / "data_schema" / "schema.yaml"
SAMPLE_PREDICT_CSV = REPO_ROOT / "valid_data" / "test.csv"
TARGET = "Result"


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def schema() -> dict:
    with open(SCHEMA_PATH, "rb") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def schema_columns(schema) -> list[str]:
    """Column names in schema order (the schema stores a list of {name: dtype})."""
    return [next(iter(item)) for item in schema["columns"]]


@pytest.fixture
def sample_df(raw_df) -> pd.DataFrame:
    """A small, stratified, reproducible sample of the real dataset."""
    return (
        raw_df.groupby(TARGET, group_keys=False)
        .apply(lambda g: g.sample(n=200, random_state=0))
        .reset_index(drop=True)
    )


@pytest.fixture
def pipeline_config(tmp_path):
    """A TrainingPipelineConfig whose artifact directory lives in tmp_path."""
    from networksecurity.entity.config_entity import TrainingPipelineConfig

    config = TrainingPipelineConfig(timestamp=datetime(2026, 1, 1, 12, 0, 0))
    config.artifact_dir = str(tmp_path / "Artifacts" / config.timestamp)
    return config
