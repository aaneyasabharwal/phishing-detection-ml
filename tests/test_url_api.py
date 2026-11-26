"""POST /predict/url and the partial-prediction logic behind it (offline, fake network)."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from networksecurity.url_analysis import UrlFeatureExtractor
from url_fakes import FakeNetwork, legit_network, phishing_network

PHISH_URL = "http://198.51.100.7/secure-update@paypal.com//account/verify/index.php?session=1234567890abcdef"


@pytest.fixture
def url_api(trained_env, tmp_path):
    from app import create_app

    settings, _ = trained_env
    app = create_app(replace(settings, monitoring_dir=tmp_path / "monitoring"))
    with TestClient(app) as client:
        yield client, app


def _use(app, network):
    app.state.url_extractor = UrlFeatureExtractor(network)


def test_url_prediction_returns_indicators_range_and_explanation(url_api):
    client, app = url_api
    url = "https://www.example.com/"
    _use(app, legit_network(url))
    response = client.post("/predict/url", json={"url": url})
    assert response.status_code == 200
    body = response.json()
    res = body["result"]
    assert len(body["indicators"]) == 30 and body["measured_count"] == 25
    assert res["filled_with_training_mode"] == body["unavailable"]
    rng = res["probability_range"]
    assert rng["min"] <= res["phishing_probability"] <= rng["max"]
    assert rng["exhaustive"] and rng["combinations"] == 3 * 2 * 2 * 3 * 2  # the 5 reputation indicators
    assert res["verdict"] in ("phishing", "legitimate", "uncertain")
    assert len(res["explanation"]["contributions"]) == 30
    assert "Experimental" in body["notice"]


def test_phishing_style_page_scores_higher_than_legitimate_page(url_api):
    client, app = url_api
    _use(app, legit_network("https://www.example.com/"))
    legit = client.post("/predict/url", json={"url": "https://www.example.com/"}).json()["result"]
    _use(app, phishing_network(PHISH_URL))
    phish = client.post("/predict/url", json={"url": PHISH_URL}).json()["result"]
    assert phish["phishing_probability"] > legit["phishing_probability"]


def test_verdict_is_uncertain_when_the_range_crosses_the_threshold(url_api):
    _, app = url_api
    svc = app.state.service
    # everything unknown: the range must span both sides of the threshold
    res = svc.predict_partial({f: None for f in svc.schema.feature_columns}, max_combinations=500)
    assert res["verdict"] == "uncertain"
    assert res["probability_range"]["exhaustive"] is False
    assert res["probability_range"]["combinations"] == 500


def test_fully_known_input_has_no_range(url_api, prepared):
    _, app = url_api
    svc = app.state.service
    row = prepared.split.test.iloc[0].drop("Result")
    res = svc.predict_partial({k: int(v) for k, v in row.items()})
    assert res["probability_range"]["min"] == res["probability_range"]["max"] == res["phishing_probability"]
    assert res["verdict"] == res["prediction"]


def test_unsafe_and_invalid_urls_are_rejected(url_api):
    client, app = url_api
    _use(app, FakeNetwork(blocked={"intranet.local"}))
    assert client.post("/predict/url", json={"url": "http://intranet.local/"}).status_code == 400
    assert client.post("/predict/url", json={"url": "ftp://example.com/"}).status_code == 400
    assert client.post("/predict/url", json={"url": "   "}).status_code == 422
    assert client.post("/predict/url", json={"url": ""}).status_code == 422
    assert client.post("/predict/url", json={"url": "x", "extra": 1}).status_code == 422


def test_url_predictions_are_not_written_to_the_prediction_log(url_api):
    client, app = url_api
    _use(app, legit_network("https://www.example.com/"))
    client.post("/predict/url", json={"url": "https://www.example.com/"})
    assert app.state.prediction_log.summary()["count"] == 0
