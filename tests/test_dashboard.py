"""Dashboard pages render without errors against a trained model (headless AppTest).

API calls made by the dashboard (`requests`) are routed to an in-process FastAPI
TestClient, so the Detect page performs a real prediction end to end.
"""
import sys
from dataclasses import replace

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from conftest import REPO_ROOT
from networksecurity.url_analysis import UrlFeatureExtractor
from url_fakes import legit_network

DASHBOARD = REPO_ROOT / "dashboard"


@pytest.fixture
def dashboard_env(trained_env, tmp_path, monkeypatch):
    from app import create_app

    settings, _ = trained_env
    settings = replace(settings, monitoring_dir=tmp_path / "monitoring")
    env = {
        "REPORTS_DIR": settings.reports_dir, "MODEL_STORE_DIR": settings.model_store_dir,
        "MONITORING_DIR": settings.monitoring_dir, "MLFLOW_TRACKING_URI": settings.mlflow_tracking_uri,
        "API_URL": "http://testserver",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.syspath_prepend(str(DASHBOARD))
    sys.modules.pop("common", None)  # re-read settings from the environment

    app = create_app(settings)
    app.state.url_extractor = UrlFeatureExtractor(legit_network("https://www.example.com/"))
    client = TestClient(app)
    client.__enter__()

    def fake_request(method, url, timeout=None, **kwargs):
        return client.request(method, url.replace("http://testserver", ""), **kwargs)

    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setattr(requests, "get", lambda url, timeout=None, **kw: fake_request("GET", url, **kw))
    yield settings
    client.__exit__(None, None, None)
    sys.modules.pop("common", None)


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(DASHBOARD / page), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_home_page(dashboard_env):
    at = _run("Home.py")
    text = " ".join(m.value for m in at.markdown)
    assert "PhishGuard ML" in at.title[0].value
    assert "F1-score" in text and "Clean unique rows" in text


def test_detect_page_predicts_and_explains(dashboard_env):
    at = _run("pages/1_Detect.py")
    next(b for b in at.button if b.label == "Phishing example").click().run()
    submit = next(b for b in at.button if b.label == "Analyse website")
    submit.click().run()
    assert not at.exception
    verdict = " ".join(m.value for m in at.markdown)
    assert "Likely" in verdict and "Calibrated probability of phishing" in verdict
    assert "Top signs of phishing" in verdict


def test_detect_page_analyses_a_url(dashboard_env):
    at = _run("pages/1_Detect.py")
    at.text_input[0].set_value("https://www.example.com/")
    next(b for b in at.button if b.label == "Analyse URL").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "example.com" in text and "URL model" in text
    assert "25 of 30 indicators measured" in text          # comparison section
    table = next(d.value for d in at.dataframe if "evidence" in d.value.columns)
    assert len(table) == 30 and (table["value"] == "unknown").sum() == 5


def test_performance_page(dashboard_env):
    at = _run("pages/2_Performance.py")
    assert any("Final model" in s.value for s in at.subheader)
    at.radio[0].set_value("All tuned candidates on the validation split").run()
    assert not at.exception


def test_explainability_page(dashboard_env):
    at = _run("pages/3_Explainability.py")
    assert any("Explain a single prediction" in s.value for s in at.subheader)


def test_monitoring_page_runs_a_simulated_drift_check(dashboard_env):
    at = _run("pages/4_Monitoring.py")
    at.radio[0].set_value("Simulated drift (demonstration only)").run()
    next(b for b in at.button if b.label == "Run drift check").click().run()
    assert not at.exception
    page_text = " ".join(m.value for m in at.markdown)
    assert "Dataset drift detected" in page_text or "Some indicators shifted" in page_text
    assert (dashboard_env.monitoring_dir / "drift_history.jsonl").exists()


def test_experiments_page(dashboard_env):
    at = _run("pages/5_Experiments.py")
    assert any("Model versions" in s.value for s in at.subheader)
    frames = [d.value for d in at.dataframe]
    runs = next(f for f in frames if "run id" in f.columns and "trigger" in f.columns)
    assert len(runs) >= 1, "MLflow runs table is empty"
    registry = next(f for f in frames if "aliases" in f.columns)
    if dashboard_env.model_store_dir.joinpath("registry.json").exists():
        assert "champion" in " ".join(registry["aliases"])
