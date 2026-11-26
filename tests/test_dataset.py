"""Checks on the versioned dataset itself (UCI Phishing Websites).

These pin down the facts the audit and later milestones rely on, so any change
to the data file is noticed immediately.
"""
import hashlib

from conftest import DATA_PATH, TARGET

EXPECTED_ROWS = 11_055
EXPECTED_COLS = 31


def test_dataset_fingerprint_is_unchanged():
    # Normalise line endings so the hash is the same on Windows and Linux checkouts.
    content = DATA_PATH.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(content).hexdigest()
    assert digest == DATASET_SHA256, "Network_Data/phisingData.csv has changed"


def test_dataset_shape(raw_df):
    assert raw_df.shape == (EXPECTED_ROWS, EXPECTED_COLS)


def test_columns_match_schema_in_order(raw_df, schema_columns):
    assert list(raw_df.columns) == schema_columns


def test_all_columns_are_integers(raw_df):
    assert all(str(dtype) == "int64" for dtype in raw_df.dtypes)


def test_no_missing_values(raw_df):
    assert raw_df.isna().sum().sum() == 0


def test_feature_values_are_phishing_codes(raw_df):
    """Every feature is a rule output coded -1 (phishing), 0 (suspicious) or 1 (legitimate)."""
    features = raw_df.drop(columns=[TARGET])
    assert set(features.stack().unique()) <= {-1, 0, 1}


def test_label_values_and_balance(raw_df):
    counts = raw_df[TARGET].value_counts().to_dict()
    assert counts == {1: 6157, -1: 4898}
    # Mildly imbalanced (55.7% / 44.3%): no resampling such as SMOTE is needed.
    assert 0.40 < counts[-1] / len(raw_df) < 0.60


def test_label_1_means_legitimate(raw_df):
    """UCI coding: Result=1 is legitimate, -1 is phishing. A trusted SSL certificate
    (SSLfinal_State=1) must therefore correlate strongly and positively with Result."""
    assert raw_df["SSLfinal_State"].corr(raw_df[TARGET]) > 0.6


def test_duplicate_rows_documented(raw_df):
    """47% of rows are exact duplicates. M1 de-duplicates before splitting; until then
    this number explains why the baseline test scores are optimistic."""
    assert int(raw_df.duplicated().sum()) == 5206
    assert len(raw_df.drop_duplicates()) == 5849


DATASET_SHA256 = "e20bf913b6c2e669f4e875e5d223be2542cc7c79a7b62d284ae9d9627c3d9678"
