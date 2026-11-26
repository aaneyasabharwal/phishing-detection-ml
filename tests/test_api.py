"""FastAPI app: starts without MongoDB and serves predictions from saved objects.

The original author's model files were removed, so the tests train a small model
on a data sample and hand it to the app in place of the files on disk.
"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline

from conftest import REPO_ROOT, SAMPLE_PREDICT_CSV, TARGET


@pytest.fixture
def client(sample_df, monkeypatch):
    monkeypatch.delenv("MONGO_DB_URL", raising=False)
    monkeypatch.chdir(REPO_ROOT)  # templates/ and prediction_output/ are relative paths
    import app as app_module

    X = sample_df.drop(columns=[TARGET])
    y = sample_df[TARGET].replace(-1, 0)
    preprocessor = Pipeline([("imputer", KNNImputer(n_neighbors=3))]).fit(X)
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(preprocessor.transform(X), y)
    objects = {"final_model/preprocessor.pkl": preprocessor, "final_model/model.pkl": model}
    monkeypatch.setattr(app_module, "load_object", lambda path: objects[path])

    return TestClient(app_module.app, raise_server_exceptions=False), app_module


def test_app_starts_without_mongodb(client):
    _, app_module = client
    assert app_module.client is None


def test_root_redirects_to_docs(client):
    test_client, _ = client
    response = test_client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


def test_openapi_lists_train_and_predict(client):
    test_client, _ = client
    paths = test_client.get("/openapi.json").json()["paths"]
    assert {"/train", "/predict"} <= set(paths)


def test_predict_returns_a_prediction_per_row(client):
    test_client, _ = client
    n_rows = len(pd.read_csv(SAMPLE_PREDICT_CSV))
    with open(SAMPLE_PREDICT_CSV, "rb") as f:
        response = test_client.post("/predict", files={"file": ("test.csv", f, "text/csv")})

    assert response.status_code == 200
    assert "predicted_column" in response.text
    # The endpoint also saves its output table; check one prediction per input row.
    saved = pd.read_csv(REPO_ROOT / "prediction_output" / "output.csv")
    assert len(saved) == n_rows
    assert set(saved["predicted_column"].unique()) <= {0, 1}


def _post_csv(test_client, df):
    return test_client.post(
        "/predict", files={"file": ("input.csv", df.to_csv(index=False).encode(), "text/csv")}
    )


def test_predict_rejects_csv_with_missing_columns(client):
    test_client, _ = client
    df = pd.read_csv(SAMPLE_PREDICT_CSV).drop(columns=["URL_Length"])
    assert _post_csv(test_client, df).status_code >= 400


def test_predict_rejects_csv_with_reordered_columns(client):
    """The fitted preprocessor remembers feature names, so a column-order mix-up
    cannot silently produce wrong predictions."""
    test_client, _ = client
    df = pd.read_csv(SAMPLE_PREDICT_CSV)
    assert _post_csv(test_client, df[df.columns[::-1]]).status_code >= 400


@pytest.mark.xfail(strict=True, reason="Audit issue #11: invalid input surfaces as a 500 server "
                   "error instead of a 422 validation error. Fix in M4.")
def test_predict_invalid_input_is_a_validation_error(client):
    test_client, _ = client
    df = pd.read_csv(SAMPLE_PREDICT_CSV).drop(columns=["URL_Length"])
    assert _post_csv(test_client, df).status_code == 422
