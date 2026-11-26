"""Feature drift detection for categorical (-1/0/1) features.

Reference data = the training split (saved as category proportions at training time).
Current data   = any later batch (logged API inputs, a new labelled file, ...).

Two complementary measures per feature:

* PSI (Population Stability Index) = sum((cur - ref) * ln(cur / ref)) over the
  categories. It measures HOW MUCH a distribution moved, independent of sample size.
  Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift (warning), > 0.25 major shift.
* Chi-square goodness-of-fit test of current counts against reference proportions.
  It asks whether the shift is statistically significant. With many features, the
  significance level is Bonferroni-corrected (alpha / number of features).

The Kolmogorov-Smirnov test used by the original code is not used: it assumes a
continuous distribution, and these features take only two or three values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from networksecurity.components.data_validation import DataSchema

EPSILON = 1e-4  # smoothing so an empty category does not give log(0)


@dataclass(frozen=True)
class DriftThresholds:
    psi_warning: float = 0.10
    psi_alert: float = 0.25
    p_value: float = 0.01
    min_samples: int = 50
    dataset_alert_share: float = 0.20

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "DriftThresholds":
        return cls(**{k: params["drift"][k] for k in cls.__dataclass_fields__})


def category_proportions(values: pd.Series, categories: tuple[int, ...]) -> np.ndarray:
    counts = values.value_counts().reindex(list(categories), fill_value=0).to_numpy(float)
    return counts / max(counts.sum(), 1.0)


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    ref = np.clip(np.asarray(reference, float), EPSILON, None)
    cur = np.clip(np.asarray(current, float), EPSILON, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def build_reference_profile(
    reference_df: pd.DataFrame, schema: DataSchema, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Category proportions of each feature in the reference (training) data."""
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": len(reference_df),
        "features": {
            c: {
                "categories": list(schema.allowed_values[c]),
                "proportions": category_proportions(
                    reference_df[c], schema.allowed_values[c]).round(6).tolist(),
            }
            for c in schema.feature_columns
        },
        **(extra or {}),
    }


def detect_drift(
    reference_profile: dict[str, Any],
    current_df: pd.DataFrame,
    schema: DataSchema,
    thresholds: DriftThresholds,
    current_label: str = "current",
) -> dict[str, Any]:
    n_current = len(current_df)
    n_features = len(schema.feature_columns)
    corrected_alpha = thresholds.p_value / n_features
    features: dict[str, Any] = {}

    for column in schema.feature_columns:
        ref_info = reference_profile["features"][column]
        categories = tuple(ref_info["categories"])
        ref_props = np.asarray(ref_info["proportions"], float)
        cur_props = category_proportions(current_df[column], categories)
        psi = population_stability_index(ref_props, cur_props)

        observed = cur_props * n_current
        expected_props = np.clip(ref_props, EPSILON, None)
        expected = expected_props / expected_props.sum() * n_current
        p_value = float(chisquare(observed, expected).pvalue) if n_current else 1.0

        if psi >= thresholds.psi_alert:
            status = "alert"
        elif psi >= thresholds.psi_warning:
            status = "warning"
        else:
            status = "ok"
        features[column] = {
            "psi": round(psi, 5),
            "chi2_p_value": round(p_value, 6),
            "significant": bool(p_value < corrected_alpha),
            "status": status,
            "reference_proportions": dict(zip(map(str, categories), ref_props.round(4).tolist())),
            "current_proportions": dict(zip(map(str, categories), cur_props.round(4).tolist())),
        }

    n_alert = sum(f["status"] == "alert" for f in features.values())
    n_warning = sum(f["status"] == "warning" for f in features.values())
    share_alert = n_alert / n_features
    reliable = n_current >= thresholds.min_samples
    dataset_drift = bool(reliable and share_alert >= thresholds.dataset_alert_share)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "current_label": current_label,
        "reference_rows": reference_profile["n_rows"],
        "current_rows": n_current,
        "reliable": reliable,
        "thresholds": thresholds.__dict__,
        "bonferroni_alpha": corrected_alpha,
        "summary": {
            "features_alert": n_alert,
            "features_warning": n_warning,
            "features_ok": n_features - n_alert - n_warning,
            "share_features_alert": round(share_alert, 4),
            "max_psi": round(max(f["psi"] for f in features.values()), 5),
            "dataset_drift": dataset_drift,
        },
        "alerts": sorted(
            (c for c, f in features.items() if f["status"] != "ok"),
            key=lambda c: -features[c]["psi"],
        ),
        "features": features,
    }


def save_drift_report(report: dict[str, Any], directory: Path) -> Path:
    """Write the report (timestamped + latest) and append a line to the history file."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"drift_report_{stamp}.json"
    text = json.dumps(report, indent=2)
    path.write_text(text, encoding="utf-8")
    (directory / "drift_report_latest.json").write_text(text, encoding="utf-8")
    history_line = {
        "generated_at": report["generated_at"],
        "current_label": report["current_label"],
        "current_rows": report["current_rows"],
        "reliable": report["reliable"],
        **report["summary"],
    }
    with open(directory / "drift_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(history_line) + "\n")
    return path


def load_history(directory: Path) -> list[dict[str, Any]]:
    path = directory / "drift_history.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
