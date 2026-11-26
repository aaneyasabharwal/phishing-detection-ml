"""M1: duplicate and conflict handling, leakage-free stratified splitting, preprocessing."""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from networksecurity.components.data_quality import (
    clean_dataset,
    find_conflicts,
    overlap_between,
    profile_dataset,
)
from networksecurity.components.data_split import (
    DataLeakageError,
    DataSplit,
    assert_no_leakage,
    split_dataset,
)
from networksecurity.components.data_transformation import (
    build_preprocessor,
    original_feature_for,
)

from conftest import TARGET


# ---------- cleaning ----------

def test_profile_matches_known_dataset_facts(raw_df, schema):
    profile = profile_dataset(raw_df, schema)
    assert profile["rows"] == 11_055
    assert profile["feature_count"] == 30
    assert profile["exact_duplicate_rows"] == 5_206
    assert profile["unique_rows"] == 5_849
    assert profile["conflicting_feature_vectors"] == 64
    assert profile["missing_values_total"] == 0
    assert profile["class_distribution_raw"]["phishing"]["count"] == 4_898
    assert profile["class_distribution_raw"]["legitimate"]["count"] == 6_157


def test_clean_dataset_drop_strategy(raw_df, schema):
    clean, summary = clean_dataset(raw_df, schema, "drop")
    assert summary.exact_duplicate_rows_removed == 5_206
    assert summary.conflicting_feature_vectors == 64
    assert summary.conflicting_rows_removed == 128
    assert summary.clean_rows == len(clean) == 5_721
    # Every feature vector is now unique and no conflicts remain.
    assert not clean.duplicated(subset=list(schema.feature_columns)).any()
    assert not find_conflicts(clean, schema).any()


def test_cleaning_does_not_modify_the_raw_dataframe(raw_df, schema):
    before = raw_df.copy()
    clean_dataset(raw_df, schema, "drop")
    pd.testing.assert_frame_equal(raw_df, before)


def test_majority_strategy_keeps_one_label_per_vector(schema):
    base = {c: 1 for c in schema.feature_columns}
    other = {**base, "URL_Length": -1}
    df = pd.DataFrame([
        {**base, TARGET: -1}, {**base, TARGET: -1}, {**base, TARGET: 1},  # majority phishing
        {**other, TARGET: -1}, {**other, TARGET: 1},                      # tie -> dropped
    ])
    clean, summary = clean_dataset(df, schema, "majority")
    assert len(clean) == 1
    assert clean.iloc[0][TARGET] == -1
    assert summary.conflicting_feature_vectors == 2


def test_unknown_conflict_strategy(raw_df, schema):
    with pytest.raises(ValueError):
        clean_dataset(raw_df.head(10), schema, "average")


# ---------- splitting ----------

def test_split_sizes_and_stratification(prepared):
    sizes = prepared.split.sizes()
    assert sizes == {"train": 3_432, "validation": 1_144, "test": 1_145}
    shares = prepared.summary()["phishing_share_by_split"]
    assert max(shares.values()) - min(shares.values()) < 0.01


def test_no_feature_vector_shared_between_partitions(prepared, schema):
    split = prepared.split
    assert overlap_between(split.train, split.test, schema) == 0
    assert overlap_between(split.train, split.validation, schema) == 0
    assert overlap_between(split.validation, split.test, schema) == 0


def test_split_is_reproducible_with_the_same_seed(raw_df, schema):
    clean, _ = clean_dataset(raw_df, schema)
    a = split_dataset(clean, schema, 0.2, 0.2, seed=7)
    b = split_dataset(clean, schema, 0.2, 0.2, seed=7)
    c = split_dataset(clean, schema, 0.2, 0.2, seed=8)
    pd.testing.assert_frame_equal(a.test, b.test)
    assert not a.test.equals(c.test)


def test_leakage_check_detects_a_shared_row(prepared, schema):
    split = prepared.split
    leaky = DataSplit(split.train, split.validation,
                      pd.concat([split.test, split.train.head(1)], ignore_index=True))
    with pytest.raises(DataLeakageError, match="train and test"):
        assert_no_leakage(leaky, schema)


def test_invalid_split_fractions(raw_df, schema):
    with pytest.raises(ValueError):
        split_dataset(raw_df, schema, 0.6, 0.5, seed=1)


def test_split_save_and_load_round_trip(prepared, tmp_path):
    prepared.split.save(tmp_path)
    loaded = DataSplit.load(tmp_path)
    pd.testing.assert_frame_equal(loaded.test, prepared.split.test)


def test_xy_uses_schema_order_and_phishing_as_one(prepared, schema):
    X, y = prepared.xy("train")
    assert list(X.columns) == list(schema.feature_columns)
    raw_labels = prepared.split.train[TARGET]
    assert ((raw_labels == -1) == (y == 1)).all()


def test_reference_profile_is_built_from_training_split_only(prepared):
    ref = prepared.reference_profile
    assert ref["n_rows"] == len(prepared.split.train)
    props = ref["features"]["SSLfinal_State"]["proportions"]
    assert sum(props) == pytest.approx(1.0, abs=1e-4)


# ---------- preprocessing ----------

def test_ordinal_preprocessor_passes_codes_through(prepared, schema):
    X, _ = prepared.xy("train")
    out = build_preprocessor("ordinal", schema).fit_transform(X)
    np.testing.assert_array_equal(out, X.to_numpy())


def test_onehot_preprocessor_expands_only_ternary_features(prepared, schema):
    X, _ = prepared.xy("train")
    pre = build_preprocessor("onehot", schema).fit(X)
    out = pre.transform(X)
    assert out.shape[1] == 8 * 3 + 22
    names = pre.get_feature_names_out()
    assert {original_feature_for(n, schema) for n in names} == set(schema.feature_columns)


def test_preprocessor_is_fitted_on_training_rows_only(prepared, schema):
    """Inside a Pipeline, fitting on train must not look at the test rows."""
    X_train, y_train = prepared.xy("train")
    X_test, _ = prepared.xy("test")
    pipe = Pipeline([("preprocess", build_preprocessor("onehot", schema)),
                     ("model", DecisionTreeClassifier(random_state=0))]).fit(X_train, y_train)
    assert pipe.named_steps["preprocess"].n_features_in_ == 30
    # The same fitted pipeline transforms new data without refitting.
    assert len(pipe.predict(X_test)) == len(X_test)


def test_onehot_rejects_unknown_codes(prepared, schema):
    X, _ = prepared.xy("train")
    pre = build_preprocessor("onehot", schema).fit(X)
    bad = X.head(1).copy()
    bad["SSLfinal_State"] = 5
    with pytest.raises(ValueError):
        pre.transform(bad)


def test_unknown_encoding(schema):
    with pytest.raises(ValueError):
        build_preprocessor("target", schema)
