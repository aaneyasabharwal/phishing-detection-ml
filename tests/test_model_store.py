"""Model store and acceptance gate: versioning, approval, controlled promotion."""
import pytest

from networksecurity.registry.model_store import (
    GateDecision,
    ModelStore,
    PromotionError,
    assess_candidate,
)

GOOD = {"f1": 0.96, "recall": 0.95, "roc_auc": 0.99, "false_positive_rate": 0.03}


def test_gate_approves_a_good_model(params):
    decision = assess_candidate(GOOD, cv_f1=0.955, acceptance=params["acceptance"])
    assert decision.approved
    assert decision.failed_checks == []


@pytest.mark.parametrize("metric,value,check", [
    ("f1", 0.80, "f1"),
    ("recall", 0.70, "recall"),
    ("roc_auc", 0.90, "roc_auc"),
    ("false_positive_rate", 0.20, "false_positive_rate"),
])
def test_gate_rejects_each_threshold(params, metric, value, check):
    decision = assess_candidate({**GOOD, metric: value}, cv_f1=GOOD["f1"],
                                acceptance=params["acceptance"])
    assert not decision.approved
    assert check in decision.failed_checks


def test_gate_detects_overfitting_gap(params):
    decision = assess_candidate(GOOD, cv_f1=0.99 + 0.05, acceptance=params["acceptance"])
    assert "cv_test_f1_gap" in decision.failed_checks


def test_gate_rejects_a_model_worse_than_the_champion(params):
    champion = {**GOOD, "f1": 0.975}
    decision = assess_candidate(GOOD, 0.96, params["acceptance"], champion_test_metrics=champion)
    assert decision.failed_checks == ["f1_vs_champion"]


def test_gate_allows_tiny_noise_versus_champion(params):
    champion = {**GOOD, "f1": GOOD["f1"] + 0.004}
    assert assess_candidate(GOOD, 0.96, params["acceptance"], champion).approved


def _bundle():
    return {"model": "m", "metadata": {}}


def test_versions_are_numbered_and_persisted(tmp_path):
    store = ModelStore(tmp_path)
    assert store.save_candidate(_bundle(), {}) == "v0001"
    assert store.save_candidate(_bundle(), {}) == "v0002"
    assert ModelStore(tmp_path).list_versions()["v0002"]["status"] == "candidate"
    assert store.load_bundle("v0001")["metadata"]["version"] == "v0001"


def test_rejected_or_unassessed_versions_cannot_be_promoted(tmp_path):
    store = ModelStore(tmp_path)
    unassessed = store.save_candidate(_bundle(), {})
    with pytest.raises(PromotionError, match="candidate"):
        store.promote(unassessed)
    rejected = store.save_candidate(_bundle(), {})
    store.record_decision(rejected, GateDecision(False, [{"name": "f1", "passed": False}]))
    with pytest.raises(PromotionError, match="rejected"):
        store.promote(rejected)
    assert store.champion_version() is None


def test_promotion_retires_previous_champion_and_allows_rollback(tmp_path):
    store = ModelStore(tmp_path)
    v1, v2 = (store.save_candidate(_bundle(), {}) for _ in range(2))
    for v in (v1, v2):
        store.record_decision(v, GateDecision(True, []))
    store.promote(v1)
    store.promote(v2)
    versions = store.list_versions()
    assert store.champion_version() == v2
    assert versions[v1]["status"] == "retired"
    store.promote(v1, reason="rollback")  # a retired former champion may be restored
    assert store.champion_version() == v1
    actions = [e["action"] for e in store.events()]
    assert actions.count("promoted") == 3


def test_unknown_version(tmp_path):
    with pytest.raises(PromotionError, match="Unknown"):
        ModelStore(tmp_path).promote("v0099")


def test_no_champion_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train a model first"):
        ModelStore(tmp_path).load_bundle()
