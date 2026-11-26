"""Metric helper, model wrapper, persistence helpers and the custom exception."""
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.utils.main_utils.utils import load_object, save_object
from networksecurity.utils.ml_utils.metric.classification_metric import get_classification_score
from networksecurity.utils.ml_utils.model.estimator import NetworkModel

from conftest import TARGET


def test_classification_score_on_hand_computed_example():
    # TP=1, FN=1, TN=2, FP=0 -> precision 1.0, recall 0.5, F1 = 2*1*0.5/1.5 = 0.667
    result = get_classification_score(y_true=[1, 1, 0, 0], y_pred=[1, 0, 0, 0])
    assert result.precision_score == pytest.approx(1.0)
    assert result.recall_score == pytest.approx(0.5)
    assert result.f1_score == pytest.approx(2 / 3)


def test_network_model_applies_preprocessor_before_model(sample_df):
    X = sample_df.drop(columns=[TARGET])
    y = (sample_df[TARGET] == -1).astype(int)
    preprocessor = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]).fit(X)
    model = LogisticRegression(max_iter=1000).fit(preprocessor.transform(X), y)

    X_missing = X.copy()
    X_missing.iloc[0, 0] = np.nan  # the model alone could not handle this
    wrapped = NetworkModel(preprocessor=preprocessor, model=model)

    expected = model.predict(preprocessor.transform(X_missing))
    np.testing.assert_array_equal(wrapped.predict(X_missing), expected)


def test_save_and_load_object_round_trip(tmp_path):
    obj = {"weights": [1, 2, 3]}
    path = tmp_path / "nested" / "obj.pkl"
    save_object(str(path), obj)
    assert load_object(str(path)) == obj


def test_load_object_missing_file_raises_project_exception(tmp_path):
    with pytest.raises(NetworkSecurityException, match="not exists"):
        load_object(str(tmp_path / "missing.pkl"))


def test_exception_raised_outside_except_block_does_not_crash():
    error = NetworkSecurityException(ValueError("bad input"))
    assert "bad input" in str(error)
    assert error.lineno > 0


def test_exception_reports_where_the_original_error_happened():
    try:
        1 / 0
    except ZeroDivisionError as e:
        error = NetworkSecurityException(e)
    assert error.file_name.endswith("test_metrics_and_model.py")
    assert "division by zero" in str(error)
