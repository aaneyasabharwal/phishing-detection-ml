"""URL model training (quick profile, trained once in the session fixture)."""
from networksecurity.url_model.train import url_store


def test_url_model_was_trained_gated_and_stored(trained_env):
    settings, _ = trained_env
    store = url_store(settings)
    versions = store.list_versions()
    assert versions, "no URL model version saved"
    version, entry = next(iter(versions.items()))
    assert entry["status"] in ("champion", "approved", "rejected")
    meta = store.load_bundle(version)["metadata"]
    assert meta["model_type"] == "url" and meta["profile"] == "quick"
    split = meta["data"]["split_sizes"]
    assert split["train"] + split["validation"] + split["test"] == meta["data"]["sampled_sites"]
    assert meta["data"]["platform_sites_dropped"] > 0 and "google.com" in meta["data"]["platform_examples"]
    names = {row["key"] for row in meta["cv_table"]}
    assert names == {"baseline", "naive_bayes", "logistic_regression"}
    assert meta["selected_model"]["key"] != "baseline"
    assert 0.1 <= meta["decision_threshold"] <= 0.9
    assert {c["name"] for c in meta["gate"]["checks"]} >= {"f1", "recall", "roc_auc"}
    a = meta["allowlist"]
    assert a["top_n"] == 10_000 and a["phishing_share_allowlisted"] < 0.005


def test_url_model_beats_the_baseline_and_writes_reports(trained_env):
    settings, _ = trained_env
    meta = url_store(settings).load_bundle(next(iter(url_store(settings).list_versions())))["metadata"]
    baseline = next(r for r in meta["cv_table"] if r["key"] == "baseline")
    assert meta["cv_metrics"]["f1"] > baseline["cv_f1_mean"] + 0.3
    assert meta["test_metrics"]["roc_auc"] > 0.75
    assert (settings.reports_dir / "url_model" / "evaluation.json").exists()
