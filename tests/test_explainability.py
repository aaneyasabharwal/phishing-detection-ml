"""M3: SHAP explanations match the actual model (additivity) for every model family."""
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV

from networksecurity.components.explainability import (
    ShapExplainer,
    explain_prediction,
    global_explanation,
)
from networksecurity.components.model_trainer import CANDIDATES, build_pipeline
from networksecurity.registry.model_store import ModelStore


def _fit(key, prepared, schema, **params):
    X, y = prepared.xy("train")
    pipe = build_pipeline(CANDIDATES[key], schema, seed=0)
    pipe.set_params(**params)
    return pipe.fit(X, y), X


@pytest.mark.parametrize("key,grid", [
    ("random_forest", {"model__n_estimators": 20}),
    ("decision_tree", {"model__max_depth": 6}),
    ("gradient_boosting", {"model__n_estimators": 30}),
    ("logistic_regression", {}),
])
def test_shap_values_add_up_to_the_model_output(key, grid, prepared, schema):
    pipe, X = _fit(key, prepared, schema, **grid)
    explainer = ShapExplainer.build(pipe, X.sample(100, random_state=0))
    rows = prepared.xy("test")[0].head(25)
    values, base = explainer.explain(rows)
    assert values.shape == (25, 30)
    if explainer.output_units == "probability":
        expected = pipe.predict_proba(rows)[:, 1]
    else:  # log-odds
        expected = pipe.decision_function(rows)
    np.testing.assert_allclose(base + values.sum(axis=1), expected, atol=1e-4)


def test_logistic_regression_one_hot_columns_are_summed_back(prepared, schema):
    pipe, X = _fit("logistic_regression", prepared, schema)
    explainer = ShapExplainer.build(pipe, X.sample(100, random_state=0))
    assert explainer.method == "linear"
    assert len(explainer._column_map) == 8 * 3 + 22
    values, _ = explainer.explain(X.head(3))
    assert values.shape[1] == 30


def test_adaboost_uses_the_model_agnostic_explainer(prepared, schema):
    pipe, X = _fit("adaboost", prepared, schema, model__n_estimators=20)
    explainer = ShapExplainer.build(pipe, X.sample(60, random_state=0))
    assert explainer.method == "permutation"
    rows = X.head(3)
    values, base = explainer.explain(rows)
    np.testing.assert_allclose(base + values.sum(axis=1), pipe.predict_proba(rows)[:, 1], atol=1e-3)


def test_global_explanation_ranks_features(prepared, schema):
    pipe, X = _fit("random_forest", prepared, schema, model__n_estimators=20)
    result = global_explanation(pipe, X.sample(100, random_state=0), X.head(200), schema)
    importance = [r["mean_abs_shap"] for r in result["feature_importance"]]
    assert importance == sorted(importance, reverse=True)
    assert len(result["feature_importance"]) == 30
    assert result["feature_importance"][0]["feature"] in {"SSLfinal_State", "URL_of_Anchor"}


def test_local_explanation_for_the_served_model(trained_env, prepared):
    settings, result = trained_env
    bundle = ModelStore(settings.model_store_dir).load_bundle()
    row = prepared.xy("test")[0].head(1)
    explanation = explain_prediction(bundle, row)
    assert len(explanation["contributions"]) == 30
    assert all(c["shap"] > 0 for c in explanation["top_phishing_factors"])
    assert all(c["shap"] < 0 for c in explanation["top_legitimate_factors"])
    total = explanation["base_value"] + sum(c["shap"] for c in explanation["contributions"])
    assert total == pytest.approx(explanation["model_output"], abs=1e-4)
    # The explanation is of the selected model inside the served (calibrated) bundle.
    assert isinstance(bundle["model"], CalibratedClassifierCV)
    assert explanation["output_units"] in {"probability", "log-odds"}


def test_bundle_stores_global_shap_for_the_selected_model(trained_env):
    settings, result = trained_env
    bundle = ModelStore(settings.model_store_dir).load_bundle(result.version)
    assert bundle["shap_global"]["model"] == type(bundle["base_model"].named_steps["model"]).__name__
