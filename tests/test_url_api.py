"""POST /predict/url: URL model verdict, allowlist, page indicators for comparison (offline)."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from networksecurity.url_analysis import UrlFeatureExtractor
from networksecurity.url_analysis.network import HostNotFoundError
from url_fakes import FakeNetwork, legit_network, phishing_network

PHISH_URL = "http://198.51.100.7/secure-update@paypal.com//account/verify/index.php?session=1234567890abcdef"


class OfflineNetwork(FakeNetwork):
    """Every host fails to resolve, as for a phishing site that has been taken down."""

    def check_url(self, url: str) -> None:
        super().check_url(url)
        raise HostNotFoundError("Host does not resolve (the site may be offline)")


@pytest.fixture
def url_api(trained_env, tmp_path):
    from app import create_app

    settings, _ = trained_env
    app = create_app(replace(settings, monitoring_dir=tmp_path / "monitoring"))
    with TestClient(app) as client:
        yield client, app


def _use(app, network):
    app.state.url_extractor = UrlFeatureExtractor(network)


def test_url_prediction_has_model_verdict_and_page_comparison(url_api):
    client, app = url_api
    url = "https://www.example.com/"
    _use(app, legit_network(url))
    response = client.post("/predict/url", json={"url": url})
    assert response.status_code == 200
    body = response.json()
    um = body["url_model"]
    assert body["verdict"] == um["verdict"] in ("phishing", "legitimate")
    # example.com is in the Tranco top 10,000, so the allowlist decides
    assert um["site"] == "example.com" and um["basis"] == "allowlist" and um["tranco_rank"]
    assert 0 <= um["phishing_probability"] <= 1 and um["explanation"]["available"]
    assert len(body["page_analysis"]["indicators"]) == 30
    assert body["page_analysis"]["measured_count"] == 25
    assert {"probability_range", "verdict"} <= set(body["indicator_model"])
    assert "URL model" in body["notice"]


def test_well_known_site_is_allowlisted(url_api):
    client, app = url_api
    _use(app, FakeNetwork())
    um = client.post("/predict/url", json={"url": "https://www.google.com/"}).json()["url_model"]
    assert um["allowlisted"] and um["basis"] == "allowlist" and um["verdict"] == "legitimate"
    assert um["tranco_rank"] == 1
    # sub-domains of a popular platform are judged by the model, not trusted
    um = client.post("/predict/url", json={"url": "https://sites.google.com/view/x"}).json()["url_model"]
    assert not um["allowlisted"] and um["basis"] == "model"


def test_offline_site_still_gets_a_url_model_verdict(url_api):
    client, app = url_api
    _use(app, OfflineNetwork())
    response = client.post("/predict/url", json={"url": "http://paypal-account-verify-login.xyz/"})
    assert response.status_code == 200
    body = response.json()
    assert body["page_analysis"] is None and "does not resolve" in body["page_analysis_error"]
    assert body["url_model"]["site"] == "paypal-account-verify-login.xyz"


def test_phishing_style_name_scores_higher_than_plain_name(url_api):
    client, app = url_api
    _use(app, FakeNetwork())
    score = lambda u: client.post("/predict/url", json={"url": u}).json()["url_model"]["phishing_probability"]  # noqa: E731
    assert score("http://paypal-secure-login-verify.xyz/") > score("http://www.example.com/")


def test_partial_prediction_range_and_uncertain_verdict(url_api, prepared):
    _, app = url_api
    svc = app.state.service
    res = svc.predict_partial({f: None for f in svc.schema.feature_columns}, max_combinations=500)
    assert res["verdict"] == "uncertain" and res["probability_range"]["exhaustive"] is False
    row = prepared.split.test.iloc[0].drop("Result")
    known = svc.predict_partial({k: int(v) for k, v in row.items()})
    assert known["probability_range"]["min"] == known["probability_range"]["max"]


def test_unsafe_and_invalid_urls_are_rejected(url_api):
    client, app = url_api
    _use(app, FakeNetwork(blocked={"intranet.local"}))
    assert client.post("/predict/url", json={"url": "http://intranet.local/"}).status_code == 400
    assert client.post("/predict/url", json={"url": "ftp://example.com/"}).status_code == 422
    assert client.post("/predict/url", json={"url": "   "}).status_code == 422
    assert client.post("/predict/url", json={"url": ""}).status_code == 422
    assert client.post("/predict/url", json={"url": "x", "extra": 1}).status_code == 422


def test_url_model_info_and_no_logging(url_api):
    client, app = url_api
    info = client.get("/model/url/info").json()
    assert info["selected_model"]["key"] in ("logistic_regression", "naive_bayes")
    assert {"f1", "recall", "roc_auc"} <= set(info["test_metrics"])
    _use(app, legit_network("https://www.example.com/"))
    client.post("/predict/url", json={"url": "https://www.example.com/"})
    assert app.state.prediction_log.summary()["count"] == 0


def test_phishing_page_comparison_codes(url_api):
    client, app = url_api
    _use(app, phishing_network(PHISH_URL))
    body = client.post("/predict/url", json={"url": PHISH_URL}).json()
    values = {i["feature"]: i["value"] for i in body["page_analysis"]["indicators"]}
    assert values["having_IP_Address"] == -1 and values["SFH"] == -1
