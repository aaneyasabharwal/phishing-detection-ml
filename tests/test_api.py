"""API: validation, predictions, explanations, CSV upload and prediction logging."""
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from conftest import SAMPLE_PREDICT_CSV, TARGET


@pytest.fixture
def api(trained_env, tmp_path):
    from app import create_app

    settings, _ = trained_env
    settings = replace(settings, monitoring_dir=tmp_path / "monitoring")
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, app


@pytest.fixture
def no_model_api(settings):
    from app import create_app

    with TestClient(create_app(settings)) as client:
        yield client


def _record(prepared, label_raw: int) -> dict:
    df = prepared.split.test
    row = df[df[TARGET] == label_raw].iloc[0].drop(TARGET)
    return {k: int(v) for k, v in row.items()}


def test_health_and_ready(api):
    client, _ = api
    assert client.get("/health").json()["model_loaded"] is True
    assert client.get("/ready").status_code == 200


def test_root_redirects_to_docs(api):
    client, _ = api
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307) and response.headers["location"] == "/docs"


def test_service_without_model_reports_unavailable(no_model_api, prepared):
    assert no_model_api.get("/health").json()["model_loaded"] is False
    assert no_model_api.get("/ready").status_code == 503
    response = no_model_api.post("/predict", json=_record(prepared, -1))
    assert response.status_code == 503
    assert "python main.py" in response.json()["detail"]


def test_model_info_and_schema(api):
    client, _ = api
    info = client.get("/model/info").json()
    assert info["positive_class"] == "phishing (1)"
    assert {"f1", "recall", "roc_auc"} <= set(info["test_metrics"])
    schema = client.get("/model/schema").json()
    assert len(schema["features"]) == 30
    assert sum(len(v) for v in schema["groups"].values()) == 30


def test_predict_phishing_and_legitimate_examples(api, prepared):
    client, _ = api
    phish = client.post("/predict", json=_record(prepared, -1)).json()
    legit = client.post("/predict", json=_record(prepared, 1)).json()
    assert 0 <= phish["phishing_probability"] <= 1
    assert phish["prediction"] in {"phishing", "legitimate"}
    assert phish["label"] == int(phish["phishing_probability"] >= phish["threshold"])
    assert phish["phishing_probability"] > legit["phishing_probability"]
    assert phish["explanation"]["contributions"]


def test_api_matches_the_saved_model_exactly(api, trained_env, prepared):
    """Same input -> same probability via the API as via the model bundle directly."""
    from networksecurity.registry.model_store import ModelStore

    client, _ = api
    settings, _ = trained_env
    bundle = ModelStore(settings.model_store_dir).load_bundle()
    X, _ = prepared.xy("test")
    records = X.head(15).to_dict(orient="records")
    response = client.post("/predict/batch", json={"records": records}).json()
    direct = bundle["model"].predict_proba(X.head(15))[:, 1]
    assert [p["phishing_probability"] for p in response["predictions"]] == \
        [round(float(p), 4) for p in direct]


def test_feature_order_in_request_does_not_matter(api, prepared):
    client, _ = api
    record = _record(prepared, -1)
    reversed_record = dict(reversed(list(record.items())))
    a = client.post("/predict?explain=false", json=record).json()
    b = client.post("/predict?explain=false", json=reversed_record).json()
    assert a["phishing_probability"] == b["phishing_probability"]


@pytest.mark.parametrize("mutate,expected", [
    (lambda r: r.pop("SSLfinal_State"), "SSLfinal_State"),
    (lambda r: r.update(SSLfinal_State=5), "SSLfinal_State"),
    (lambda r: r.update(Prefix_Suffix=0), "Prefix_Suffix"),
    (lambda r: r.update(unknown_feature=1), "unknown_feature"),
])
def test_invalid_requests_return_422(api, prepared, mutate, expected):
    client, _ = api
    record = _record(prepared, -1)
    mutate(record)
    response = client.post("/predict", json=record)
    assert response.status_code == 422
    assert expected in response.text


def test_batch_limits(api, prepared):
    client, _ = api
    assert client.post("/predict/batch", json={"records": []}).status_code == 422


def test_csv_upload_html_and_json(api):
    client, _ = api
    n = len(pd.read_csv(SAMPLE_PREDICT_CSV))
    with open(SAMPLE_PREDICT_CSV, "rb") as f:
        html = client.post("/predict/file", files={"file": ("test.csv", f, "text/csv")})
    assert html.status_code == 200 and "phishing_probability" in html.text
    with open(SAMPLE_PREDICT_CSV, "rb") as f:
        data = client.post("/predict/file?format=json",
                           files={"file": ("test.csv", f, "text/csv")}).json()
    assert data["count"] == n


def test_csv_upload_with_bad_columns_lists_every_issue(api):
    client, _ = api
    df = pd.read_csv(SAMPLE_PREDICT_CSV).drop(columns=["URL_Length"]).assign(extra=1)
    response = client.post("/predict/file",
                           files={"file": ("bad.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert response.status_code == 422
    codes = {i["code"] for i in response.json()["issues"]}
    assert codes == {"missing_columns", "unexpected_columns"}


def test_csv_upload_with_label_column_is_accepted(api, prepared):
    client, _ = api
    df = prepared.split.test.head(5)  # includes the Result column
    response = client.post("/predict/file?format=json",
                           files={"file": ("x.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert response.status_code == 200


def test_unreadable_csv(api):
    client, _ = api
    response = client.post("/predict/file", files={"file": ("x.csv", b"\x00\x01", "text/csv")})
    assert response.status_code in (400, 422)


def test_predictions_are_logged_without_personal_data(api, prepared):
    client, app = api
    client.post("/predict", json=_record(prepared, -1))
    records = app.state.prediction_log.read()
    assert len(records) == 1
    record = records[0]
    assert set(record) == {"timestamp", "request_id", "channel", "model_version", "prediction",
                           "phishing_probability", "features"}
    assert len(record["features"]) == 30


def test_cors_is_restricted(api):
    client, _ = api
    response = client.options("/predict", headers={"Origin": "https://evil.example",
                                                    "Access-Control-Request-Method": "POST"})
    assert response.headers.get("access-control-allow-origin") != "https://evil.example"
