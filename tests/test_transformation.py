"""Preprocessing: imputer fitted on training data only, label encoding, outputs."""
import numpy as np
import pytest

from networksecurity.components.data_transformation import DataTransformation
from networksecurity.entity.artifact_entity import DataValidationArtifact
from networksecurity.entity.config_entity import DataTransformationConfig
from networksecurity.utils.main_utils.utils import load_numpy_array_data, load_object

from conftest import TARGET


@pytest.fixture
def transformed(sample_df, pipeline_config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the component also writes final_model/preprocessor.pkl
    train = sample_df.sample(frac=0.8, random_state=1)
    test = sample_df.drop(train.index).copy()
    test.iloc[0, 0] = np.nan  # one missing value that the imputer must fill
    train_path, test_path = tmp_path / "train.csv", tmp_path / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    validation_artifact = DataValidationArtifact(
        validation_status=True,
        valid_train_file_path=str(train_path),
        valid_test_file_path=str(test_path),
        invalid_train_file_path=None,
        invalid_test_file_path=None,
        drift_report_file_path="unused",
    )
    config = DataTransformationConfig(pipeline_config)
    artifact = DataTransformation(validation_artifact, config).initiate_data_transformation()
    return artifact, train, test, tmp_path


def test_outputs_have_30_features_plus_label(transformed):
    artifact, train, test, _ = transformed
    train_arr = load_numpy_array_data(artifact.transformed_train_file_path)
    test_arr = load_numpy_array_data(artifact.transformed_test_file_path)
    assert train_arr.shape == (len(train), 31)
    assert test_arr.shape == (len(test), 31)


def test_missing_values_are_imputed(transformed):
    artifact, *_ = transformed
    test_arr = load_numpy_array_data(artifact.transformed_test_file_path)
    assert not np.isnan(test_arr).any()


def test_imputer_is_fitted_on_training_rows_only(transformed):
    """No leakage: the KNN imputer must only have seen the training set."""
    artifact, train, _, _ = transformed
    preprocessor = load_object(artifact.transformed_object_file_path)
    imputer = preprocessor.named_steps["imputer"]
    assert imputer._fit_X.shape[0] == len(train)
    assert list(imputer.feature_names_in_) == list(train.drop(columns=[TARGET]).columns)


def test_preprocessor_also_saved_for_serving(transformed):
    *_, workdir = transformed
    assert (workdir / "final_model" / "preprocessor.pkl").exists()


def test_labels_are_encoded_as_0_and_1(transformed):
    artifact, train, *_ = transformed
    y = load_numpy_array_data(artifact.transformed_train_file_path)[:, -1]
    assert set(np.unique(y)) == {0.0, 1.0}


@pytest.mark.xfail(strict=True, reason="Audit issue #4: -1 (phishing) is mapped to 0, so the "
                   "positive class is 'legitimate' and P/R/F1 describe the wrong class. Fix in M1.")
def test_phishing_is_the_positive_class(transformed):
    artifact, train, *_ = transformed
    y = load_numpy_array_data(artifact.transformed_train_file_path)[:, -1]
    phishing_rows = (train[TARGET] == -1).to_numpy()
    assert (y[phishing_rows] == 1).all()
