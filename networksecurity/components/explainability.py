"""SHAP explanations for the SELECTED model (global and per prediction).

SHAP (SHapley Additive exPlanations) splits one prediction into a contribution per
feature, such that  base value + sum(contributions) = model output.  A positive
contribution pushes the prediction towards PHISHING, a negative one towards
LEGITIMATE.

Which explainer is used depends on the model that won selection:
* Decision tree / random forest / gradient boosting -> shap.TreeExplainer (exact, fast).
* Logistic regression -> shap.LinearExplainer (exact for linear models).
* AdaBoost (not supported by TreeExplainer) -> model-agnostic permutation explainer.

What is explained: the selected model BEFORE probability calibration. Calibration
(sigmoid) is a monotonic function applied afterwards, so it changes the size of the
probability but never which features pushed the prediction up or down. The output
units (probability or log-odds) are recorded with every explanation.

For logistic regression the three-valued features are one-hot encoded; the SHAP
values of the one-hot columns are summed back to the original feature (SHAP values
are additive, so this is exact).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from networksecurity.components.data_transformation import original_feature_for
from networksecurity.components.data_validation import DataSchema

TREE_MODELS = {"DecisionTreeClassifier", "RandomForestClassifier", "GradientBoostingClassifier"}
LINEAR_MODELS = {"LogisticRegression"}


@dataclass
class ShapExplainer:
    pipeline: Pipeline
    feature_columns: list[str]
    method: str
    output_units: str
    _explainer: Any
    _column_map: np.ndarray  # transformed column index -> original feature index

    @classmethod
    def build(cls, pipeline: Pipeline, background: pd.DataFrame) -> "ShapExplainer":
        preprocess = pipeline.named_steps["preprocess"]
        model = pipeline.named_steps["model"]
        features = list(background.columns)
        transformed_names = list(preprocess.get_feature_names_out())
        schema_like = _SchemaColumns(features)
        column_map = np.array([features.index(original_feature_for(n, schema_like))
                               for n in transformed_names])
        name = type(model).__name__
        bg = preprocess.transform(background)

        if name in TREE_MODELS:
            explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
            units = "log-odds" if name == "GradientBoostingClassifier" else "probability"
            method = "tree"
        elif name in LINEAR_MODELS:
            explainer = shap.LinearExplainer(model, bg)
            units, method = "log-odds", "linear"
        else:
            small_bg = shap.sample(bg, min(50, len(bg)), random_state=0)
            explainer = shap.PermutationExplainer(lambda x: model.predict_proba(x)[:, 1], small_bg)
            units, method = "probability", "permutation"
        return cls(pipeline, features, method, units, explainer, column_map)

    def explain(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        """SHAP values per ORIGINAL feature (n_rows x 30) and the base value."""
        transformed = self.pipeline.named_steps["preprocess"].transform(X[self.feature_columns])
        if self.method == "permutation":
            explanation = self._explainer(transformed, max_evals=2 * transformed.shape[1] + 1)
            values, base = explanation.values, float(np.mean(explanation.base_values))
        else:
            values = self._explainer.shap_values(transformed)
            base = self._explainer.expected_value
            values = np.asarray(values)
            if values.ndim == 3:  # (rows, features, classes): keep the phishing class
                values = values[:, :, 1]
            base = float(np.atleast_1d(base)[-1])
        aggregated = np.zeros((values.shape[0], len(self.feature_columns)))
        np.add.at(aggregated.T, self._column_map, values.T)
        return aggregated, base


class _SchemaColumns:
    """Minimal stand-in so original_feature_for works with a plain column list."""

    def __init__(self, columns: list[str]):
        self.feature_columns = tuple(columns)


def global_explanation(pipeline: Pipeline, background: pd.DataFrame, X: pd.DataFrame,
                       schema: DataSchema) -> dict[str, Any]:
    explainer = ShapExplainer.build(pipeline, background)
    values, base = explainer.explain(X)
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(-importance)
    features = explainer.feature_columns
    return {
        "method": explainer.method,
        "output_units": explainer.output_units,
        "model": type(pipeline.named_steps["model"]).__name__,
        "base_value": round(base, 6),
        "n_rows": int(len(X)),
        "rows_source": "test split sample",
        "feature_importance": [
            {"feature": features[i], "mean_abs_shap": round(float(importance[i]), 6),
             "mean_shap": round(float(values[:, i].mean()), 6)} for i in order
        ],
        # Raw values for the summary (beeswarm) plot: per feature, SHAP value and code.
        "values": {features[i]: {"shap": values[:, i].round(5).tolist(),
                                 "code": X.iloc[:, i].astype(int).tolist()} for i in order},
    }


def explain_prediction(bundle: dict[str, Any], X_row: pd.DataFrame, top_n: int = 8) -> dict[str, Any]:
    """Per-feature contributions for one input row, sorted by absolute impact."""
    explainer = ShapExplainer.build(bundle["base_model"], bundle["background"])
    values, base = explainer.explain(X_row)
    contributions = [
        {"feature": f, "value": int(X_row.iloc[0][f]), "shap": round(float(v), 5),
         "direction": "phishing" if v > 0 else "legitimate"}
        for f, v in zip(explainer.feature_columns, values[0])
    ]
    contributions.sort(key=lambda c: abs(c["shap"]), reverse=True)
    nonzero = [c for c in contributions if c["shap"] != 0]
    return {
        "method": explainer.method,
        "output_units": explainer.output_units,
        "base_value": round(base, 5),
        "model_output": round(base + float(values[0].sum()), 5),
        "top_phishing_factors": [c for c in nonzero if c["shap"] > 0][:top_n],
        "top_legitimate_factors": [c for c in nonzero if c["shap"] < 0][:top_n],
        "contributions": contributions,
        "note": "Contributions explain the selected model before calibration; calibration "
                "is monotonic, so the direction of every contribution is unchanged.",
    }


# ------------------------------------------------------------------ figures

CODE_COLORS = {-1: "#e34948", 0: "#898781", 1: "#2a78d6"}
CODE_LABELS = {-1: "code -1 (phishing sign)", 0: "code 0 (suspicious)", 1: "code 1 (legitimate sign)"}


def plot_importance(shap_global: dict[str, Any], path: Path, top_n: int = 15) -> Path:
    import matplotlib.pyplot as plt

    from networksecurity.visualization import series_color, save_figure

    rows = shap_global["feature_importance"][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(rows) + 1.4))
    ax.barh([r["feature"] for r in rows], [r["mean_abs_shap"] for r in rows],
            color=series_color(0), height=0.6)
    for i, r in enumerate(rows):
        ax.text(r["mean_abs_shap"], i, f" {r['mean_abs_shap']:.3f}", va="center", fontsize=8)
    ax.set_xlabel(f"Mean |SHAP value| ({shap_global['output_units']})")
    ax.set_title(f"Global feature importance: {shap_global['model']} (SHAP, test sample)")
    ax.grid(axis="y", visible=False)
    return save_figure(fig, path)


def plot_summary(shap_global: dict[str, Any], path: Path, top_n: int = 15) -> Path:
    """Beeswarm-style summary: each dot is one website; colour = the feature's code."""
    import matplotlib.pyplot as plt

    from networksecurity.visualization import NEUTRAL, save_figure

    features = [r["feature"] for r in shap_global["feature_importance"][:top_n]][::-1]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(features) + 1.6))
    for y, feature in enumerate(features):
        shap_vals = np.asarray(shap_global["values"][feature]["shap"])
        codes = np.asarray(shap_global["values"][feature]["code"])
        jitter = rng.uniform(-0.28, 0.28, len(shap_vals))
        for code, color in CODE_COLORS.items():
            mask = codes == code
            if mask.any():
                ax.scatter(shap_vals[mask], y + jitter[mask], s=9, color=color, alpha=0.6,
                           linewidths=0, label=CODE_LABELS[code] if y == len(features) - 1 else None)
    ax.axvline(0, color=NEUTRAL, linewidth=1)
    ax.set_yticks(range(len(features)), features)
    ax.set_xlabel(f"SHAP value ({shap_global['output_units']}):  <- legitimate   |   phishing ->")
    ax.set_title("How each indicator pushes predictions (SHAP summary, test sample)")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower right", fontsize=8, markerscale=2)
    return save_figure(fig, path)


def write_global_reports(shap_global: dict[str, Any], reports_dir: Path) -> dict[str, str]:
    from networksecurity.utils.main_utils.utils import write_json

    figures = reports_dir / "figures" / "explainability"
    summary = {k: v for k, v in shap_global.items() if k != "values"}
    write_json(reports_dir / "shap_global.json", summary)
    write_json(reports_dir / "shap_values.json", {
        "output_units": shap_global["output_units"], "values": shap_global["values"]})
    return {
        "shap_importance": str(plot_importance(shap_global, figures / "shap_importance.png")),
        "shap_summary": str(plot_summary(shap_global, figures / "shap_summary.png")),
    }
