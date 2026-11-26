"""Schema and data-validation behaviour.

Tests marked xfail(strict=True) record KNOWN BUGS found in the audit. They are
expected to fail today; when a later milestone fixes the bug they will start
passing, pytest will report XPASS as a failure, and the marker must be removed.
"""
import pytest
import yaml

from networksecurity.components.data_validation import DataValidation
from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataValidationConfig

from conftest import SCHEMA_PATH, TARGET


@pytest.fixture
def validator(pipeline_config, monkeypatch):
    monkeypatch.chdir(SCHEMA_PATH.parents[1])  # schema path is relative to the repo root
    config = DataValidationConfig(pipeline_config)
    artifact = DataIngestionArtifact(trained_file_path="unused", test_file_path="unused")
    return DataValidation(artifact, config)


def test_schema_file_parses_and_lists_31_columns(schema, schema_columns):
    assert len(schema_columns) == 31
    assert schema_columns[-1] == TARGET
    assert len(set(schema_columns)) == 31, "duplicate column names in schema"


def test_schema_declares_int64_for_every_column(schema):
    assert all(next(iter(item.values())) == "int64" for item in schema["columns"])


def test_numerical_columns_section_matches_columns(schema, schema_columns):
    assert [c.strip() for c in schema["numerical_columns"]] == schema_columns


@pytest.mark.xfail(strict=True, reason="Audit issue #5: column check compares with "
                   "len(schema)=2 top-level keys, so valid data always fails. Fix in M1.")
def test_column_count_check_accepts_valid_data(validator, raw_df):
    assert validator.validate_number_of_columns(raw_df) is True


def test_column_count_check_rejects_missing_column(validator, raw_df):
    assert validator.validate_number_of_columns(raw_df.drop(columns=["URL_Length"])) is False


def test_drift_report_written_for_every_column(validator, raw_df):
    half = len(raw_df) // 2
    validator.detect_dataset_drift(raw_df.iloc[:half], raw_df.iloc[half:])
    with open(validator.data_validation_config.drift_report_file_path) as f:
        report = yaml.safe_load(f)
    assert set(report) == set(raw_df.columns)
    assert all(0.0 <= entry["p_value"] <= 1.0 for entry in report.values())


def test_drift_check_finds_no_drift_between_identical_data(validator, raw_df):
    validator.detect_dataset_drift(raw_df, raw_df.copy())
    with open(validator.data_validation_config.drift_report_file_path) as f:
        report = yaml.safe_load(f)
    assert not any(entry["drift_status"] for entry in report.values())


@pytest.mark.xfail(strict=True, reason="Audit issue #6: detect_dataset_drift returns None, "
                   "so validation_status is never a real boolean. Fix in M1.")
def test_drift_check_returns_a_status(validator, raw_df):
    assert isinstance(validator.detect_dataset_drift(raw_df, raw_df.copy()), bool)
