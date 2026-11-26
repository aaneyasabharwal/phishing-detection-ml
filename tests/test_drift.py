"""Drift detection: PSI and chi-square on categorical features."""
import numpy as np
import pandas as pd
import pytest

from networksecurity.monitoring.drift import (
    DriftThresholds,
    build_reference_profile,
    detect_drift,
    load_history,
    population_stability_index,
    save_drift_report,
)


def test_psi_is_zero_for_identical_distributions():
    assert population_stability_index([0.3, 0.7], [0.3, 0.7]) == pytest.approx(0.0)


def test_psi_hand_computed_example():
    # (0.5-0.2)*ln(0.5/0.2) + (0.5-0.8)*ln(0.5/0.8)
    expected = 0.3 * np.log(2.5) + (-0.3) * np.log(0.625)
    assert population_stability_index([0.2, 0.8], [0.5, 0.5]) == pytest.approx(expected)


def test_psi_handles_an_empty_category():
    assert np.isfinite(population_stability_index([0.5, 0.5, 0.0], [0.4, 0.4, 0.2]))


@pytest.fixture
def reference(prepared, schema):
    return build_reference_profile(prepared.split.train, schema)


def test_held_out_data_from_same_distribution_shows_no_drift(reference, prepared, schema, params):
    report = detect_drift(reference, prepared.split.test, schema,
                          DriftThresholds.from_params(params), "test split")
    assert report["reliable"]
    assert report["summary"]["dataset_drift"] is False
    assert report["summary"]["features_alert"] == 0


def test_shifted_data_is_flagged(reference, prepared, schema, params):
    shifted = prepared.split.test.copy()
    # Simulate a shift: most sites now lack a trusted SSL certificate and anchors look bad.
    rng = np.random.default_rng(0)
    for column in ["SSLfinal_State", "URL_of_Anchor", "Prefix_Suffix", "web_traffic",
                   "having_Sub_Domain", "Request_URL", "Links_in_tags"]:
        flip = rng.random(len(shifted)) < 0.7
        shifted.loc[flip, column] = -1
    report = detect_drift(reference, shifted, schema, DriftThresholds.from_params(params))
    assert report["summary"]["dataset_drift"] is True
    assert "SSLfinal_State" in report["alerts"]
    assert report["features"]["SSLfinal_State"]["significant"]
    assert report["features"]["SSLfinal_State"]["status"] == "alert"


def test_small_batches_are_marked_unreliable(reference, prepared, schema, params):
    report = detect_drift(reference, prepared.split.test.head(10), schema,
                          DriftThresholds.from_params(params))
    assert report["reliable"] is False
    assert report["summary"]["dataset_drift"] is False


def test_thresholds_are_configurable(reference, prepared, schema):
    strict = DriftThresholds(psi_warning=0.0, psi_alert=0.0, dataset_alert_share=0.0, min_samples=1)
    report = detect_drift(reference, prepared.split.test, schema, strict)
    assert report["summary"]["dataset_drift"] is True


def test_report_and_history_are_saved(reference, prepared, schema, params, tmp_path):
    thresholds = DriftThresholds.from_params(params)
    for _ in range(2):
        save_drift_report(detect_drift(reference, prepared.split.test, schema, thresholds),
                          tmp_path)
    assert (tmp_path / "drift_report_latest.json").exists()
    history = load_history(tmp_path)
    assert len(history) == 2
    assert {"generated_at", "dataset_drift", "max_psi"} <= set(history[0])


def test_load_history_when_nothing_recorded(tmp_path):
    assert load_history(tmp_path) == []


def test_missing_category_in_current_data(reference, schema, prepared, params):
    current = pd.DataFrame({c: [schema.allowed_values[c][0]] * 60 for c in schema.feature_columns})
    report = detect_drift(reference, current, schema, DriftThresholds.from_params(params))
    assert all(np.isfinite(f["psi"]) for f in report["features"].values())
