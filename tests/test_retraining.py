"""M6: controlled retraining, promotion gate, admin endpoints, drift jobs."""
import shutil
import sys
import time
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from networksecurity.pipeline.retrain import merge_new_data, run_retraining
from networksecurity.registry.model_store import ModelStore

from conftest import REPO_ROOT, TARGET

ADMIN = {"X-API-Key": "test-admin-key"}


@pytest.fixture
def env(trained_env, tmp_path):
    """A private copy of the trained environment (model store + MLflow DB)."""
    settings, _ = trained_env
    root = settings.model_store_dir.parent
    copy = tmp_path / "env"
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns("Artifacts"))
    return replace(
        settings,
        model_store_dir=copy / "model_store",
        reports_dir=copy / "reports",
        monitoring_dir=copy / "monitoring",
        artifacts_dir=copy / "Artifacts",
        mlflow_tracking_uri=f"sqlite:///{(copy / 'mlflow.db').as_posix()}",
    )


# ---------------------------------------------------------------- merging new data

def test_new_data_is_added_to_train_only_without_leakage(prepared, schema):
    test_rows = prepared.split.test.head(5)
    conflicting = prepared.split.train.head(3).copy()
    conflicting[TARGET] = -conflicting[TARGET]          # same features, opposite label
    novel = prepared.split.train.head(4).copy()
    novel["having_IP_Address"] = -novel["having_IP_Address"]
    novel["port"] = -novel["port"]
    new_df = pd.concat([test_rows, conflicting, novel, novel], ignore_index=True)

    merged, stats = merge_new_data(prepared, new_df)
    assert stats["new_rows_received"] == 16
    assert stats["dropped_overlap_with_validation_or_test"] == 5
    assert stats["dropped_conflicting_label"] >= 3
    assert merged.split.test.equals(prepared.split.test)
    assert merged.split.validation.equals(prepared.split.validation)
    assert len(merged.split.train) == len(prepared.split.train) + stats["new_rows_added_to_train"]


def test_invalid_new_data_is_rejected(prepared):
    from networksecurity.components.data_validation import DataValidationError

    with pytest.raises(DataValidationError):
        merge_new_data(prepared, prepared.split.train.drop(columns=["SFH"]).head(5))


# ---------------------------------------------------------------- gate decisions

def test_retrain_with_same_data_matches_champion_and_is_promoted(env, params, prepared):
    store = ModelStore(env.model_store_dir)
    old = store.champion_version()
    result, stats = run_retraining(env, params)
    assert stats["new_rows_added_to_train"] == 0
    f1_check = next(c for c in result.gate["checks"] if c["name"] == "f1_vs_champion")
    assert f1_check["passed"]
    assert result.promoted and store.champion_version() == result.version != old
    assert store.list_versions()[old]["status"] == "retired"


def test_candidate_failing_absolute_threshold_is_rejected_and_champion_kept(env, params):
    strict = {**params, "acceptance": {**params["acceptance"], "min_f1": 0.999}}
    store = ModelStore(env.model_store_dir)
    champion = store.champion_version()
    result, _ = run_retraining(env, strict)
    assert not result.promoted
    assert store.champion_version() == champion
    assert store.list_versions()[result.version]["status"] == "rejected"
    assert "f1" in [c["name"] for c in result.gate["checks"] if not c["passed"]]


def test_candidate_worse_than_champion_is_rejected(env, params):
    # Require the candidate to beat the champion by 0.5 F1: impossible, so it must be rejected
    # specifically by the champion comparison.
    harsh = {**params, "acceptance": {**params["acceptance"], "max_f1_drop_vs_champion": -0.5}}
    store = ModelStore(env.model_store_dir)
    champion = store.champion_version()
    result, _ = run_retraining(env, harsh)
    failed = [c["name"] for c in result.gate["checks"] if not c["passed"]]
    assert failed == ["f1_vs_champion"]
    assert store.champion_version() == champion


# ---------------------------------------------------------------- admin API

@pytest.fixture
def admin_api(env):
    from app import create_app

    with TestClient(create_app(env)) as client:
        yield client


def test_admin_endpoints_require_the_key(admin_api):
    assert admin_api.post("/admin/reload").status_code == 401
    assert admin_api.post("/admin/reload", headers={"X-API-Key": "wrong"}).status_code == 401
    assert admin_api.get("/admin/retrain/status").status_code == 401
    assert admin_api.post("/admin/reload", headers=ADMIN).status_code == 200


def test_admin_disabled_without_configured_key(env):
    from app import create_app

    with TestClient(create_app(replace(env, admin_api_key=None))) as client:
        response = client.post("/admin/reload", headers=ADMIN)
    assert response.status_code == 503
    assert "ADMIN_API_KEY" in response.json()["detail"]


def test_old_public_train_endpoint_is_gone(admin_api):
    assert admin_api.get("/train").status_code == 404


def test_promote_rejects_unapproved_versions(admin_api, env, params):
    strict = {**params, "acceptance": {**params["acceptance"], "min_f1": 0.999}}
    rejected, _ = run_retraining(env, strict)
    response = admin_api.post(f"/admin/promote/{rejected.version}", headers=ADMIN)
    assert response.status_code == 409
    assert "rejected" in response.json()["detail"]
    assert admin_api.post("/admin/promote/v9999", headers=ADMIN).status_code == 409


def test_retrain_endpoint_runs_and_reports_status(admin_api):
    response = admin_api.post("/admin/retrain", headers=ADMIN)
    assert response.status_code == 202
    deadline = time.time() + 300
    status = {}
    while time.time() < deadline:
        status = admin_api.get("/admin/retrain/status", headers=ADMIN).json()
        if status["state"] != "running":
            break
        time.sleep(1)
    assert status["state"] == "succeeded", status
    assert status["candidate_version"].startswith("v")
    if status["promoted"]:
        assert admin_api.get("/health").json()["model_version"] == status["candidate_version"]


def test_retrain_endpoint_validates_uploaded_data(admin_api, prepared):
    bad = prepared.split.train.drop(columns=[TARGET]).head(10)
    response = admin_api.post("/admin/retrain", headers=ADMIN,
                              files={"file": ("new.csv", bad.to_csv(index=False).encode(), "text/csv")})
    assert response.status_code == 422


def test_drift_check_endpoint_on_logged_predictions(admin_api, prepared):
    assert admin_api.post("/admin/drift-check", headers=ADMIN).status_code == 409  # nothing logged
    records = prepared.xy("test")[0].head(120).to_dict(orient="records")
    admin_api.post("/predict/batch", json={"records": records})
    report = admin_api.post("/admin/drift-check", headers=ADMIN).json()
    assert report["current_rows"] == 120 and report["reliable"]
    assert report["summary"]["dataset_drift"] is False
    assert admin_api.get("/monitoring/drift/latest").json()["current_rows"] == 120
    assert admin_api.get("/monitoring/predictions/summary").json()["count"] == 120


# ---------------------------------------------------------------- drift job + simulation

def test_drift_cli_flags_simulated_drift(env, tmp_path):
    import json

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from simulate_drift import simulate

    from networksecurity.monitoring.run_drift import run

    store = ModelStore(env.model_store_dir)
    reference = json.loads((store.version_dir(store.champion_version()) /
                            "reference_profile.json").read_text())
    calm = simulate(reference, [], 0.0, 600, seed=1)
    # Indicators where code -1 is uncommon in training, so forcing -1 is a real shift.
    shifted = simulate(reference, ["SSLfinal_State", "URL_of_Anchor", "web_traffic",
                                   "having_Sub_Domain", "Links_in_tags", "Google_Index",
                                   "DNSRecord", "Statistical_report"], 0.7, 600, seed=1)
    calm.to_csv(tmp_path / "calm.csv", index=False)
    shifted.to_csv(tmp_path / "SIMULATED.csv", index=False)
    assert run(env, csv=tmp_path / "calm.csv")["summary"]["dataset_drift"] is False
    report = run(env, csv=tmp_path / "SIMULATED.csv")
    assert report["summary"]["dataset_drift"] is True
    assert "SIMULATED" in report["current_label"]
