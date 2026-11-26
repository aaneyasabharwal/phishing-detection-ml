"""Schema loading, target encoding and data validation."""
import numpy as np
import pandas as pd
import pytest

from networksecurity.components.data_validation import (
    LEGITIMATE,
    PHISHING,
    DataValidationError,
    validate_dataframe,
)

from conftest import TARGET


def test_schema_lists_30_features_in_dataset_order(schema, raw_df):
    assert len(schema.feature_columns) == 30
    assert list(schema.feature_columns) == [c for c in raw_df.columns if c != TARGET]
    assert schema.target_column == TARGET


def test_schema_allowed_values_cover_the_data(schema, raw_df):
    for column in schema.feature_columns:
        assert set(raw_df[column].unique()) <= set(schema.allowed_values[column]), column


def test_ternary_and_binary_feature_groups(schema):
    assert len(schema.ternary_features) == 8
    assert len(schema.binary_features) == 22
    assert "SSLfinal_State" in schema.ternary_features
    assert set(schema.allowed_values["Redirect"]) == {0, 1}


def test_target_encoding_phishing_is_one(schema):
    encoded = schema.encode_target(pd.Series([-1, 1, -1]))
    assert encoded.tolist() == [PHISHING, LEGITIMATE, PHISHING] == [1, 0, 1]


def test_target_decoding_round_trips(schema):
    raw = pd.Series([-1, 1, 1, -1])
    assert schema.decode_target(schema.encode_target(raw)).tolist() == raw.tolist()


def test_unknown_target_value_is_rejected(schema):
    with pytest.raises(DataValidationError, match="Unknown label"):
        schema.encode_target(pd.Series([-1, 1, 0]))


def test_valid_dataset_passes(schema, raw_df):
    report = validate_dataframe(raw_df, schema)
    assert report.is_valid, report.summary()
    assert report.n_rows == len(raw_df)


def test_features_only_mode_does_not_require_target(schema, raw_df):
    assert validate_dataframe(raw_df.drop(columns=[TARGET]), schema, require_target=False).is_valid
    # ...and tolerates a label column if one is present.
    assert validate_dataframe(raw_df, schema, require_target=False).is_valid


def _codes(report):
    return {issue.code for issue in report.issues}


def test_missing_and_unexpected_columns_are_both_reported(schema, raw_df):
    df = raw_df.drop(columns=["URL_Length", "SFH"]).assign(extra_col=1)
    report = validate_dataframe(df, schema)
    assert {"missing_columns", "unexpected_columns"} <= _codes(report)
    message = report.summary()
    assert "URL_Length" in message and "SFH" in message and "extra_col" in message


def test_invalid_code_reports_column_and_rows(schema, raw_df):
    df = raw_df.head(20).copy()
    df.loc[3, "Prefix_Suffix"] = 0  # Prefix_Suffix only allows -1 and 1
    report = validate_dataframe(df, schema)
    issue = next(i for i in report.issues if i.code == "invalid_value")
    assert issue.column == "Prefix_Suffix"
    assert issue.example_rows == (3,)
    assert "[-1, 1]" in issue.message


def test_missing_non_numeric_and_non_integer_values(schema, raw_df):
    df = raw_df.head(10).astype(object)
    df.loc[0, "port"] = np.nan
    df.loc[1, "Favicon"] = "yes"
    df.loc[2, "Iframe"] = 0.5
    codes = _codes(validate_dataframe(df, schema))
    assert {"missing_values", "non_numeric", "non_integer"} <= codes


def test_invalid_target_values(schema, raw_df):
    df = raw_df.head(10).copy()
    df.loc[0, TARGET] = 0
    assert "invalid_target" in _codes(validate_dataframe(df, schema))


def test_empty_frame_is_invalid(schema, raw_df):
    assert "empty" in _codes(validate_dataframe(raw_df.head(0), schema))


def test_raise_if_invalid_carries_the_report(schema, raw_df):
    report = validate_dataframe(raw_df.drop(columns=["port"]), schema)
    with pytest.raises(DataValidationError) as excinfo:
        report.raise_if_invalid()
    assert excinfo.value.report is report
