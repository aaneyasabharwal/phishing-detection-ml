"""Evaluation metrics, curves and figures. Phishing (label 1) is the positive class.

Why several metrics: accuracy alone hides the two different mistakes. A false
negative lets a phishing site through (recall); a false positive blocks a real
site (false-positive rate / precision). ROC-AUC and PR-AUC judge the ranking of
probabilities independently of any threshold; the Brier score judges how good the
probabilities are as probabilities (calibration).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from networksecurity.components.data_validation import LABEL_NAMES


def binary_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, float)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "brier_score": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1]),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def rounded(metrics: dict[str, Any], digits: int = 4) -> dict[str, Any]:
    return {k: (round(v, digits) if isinstance(v, float) else v) for k, v in metrics.items()}


def report_text(y_true, proba, threshold: float = 0.5) -> str:
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    return classification_report(
        y_true, y_pred, labels=[1, 0],
        target_names=[LABEL_NAMES[1], LABEL_NAMES[0]], digits=4, zero_division=0,
    )


def _downsample(points: np.ndarray, max_points: int = 200) -> np.ndarray:
    if len(points) <= max_points:
        return points
    idx = np.unique(np.linspace(0, len(points) - 1, max_points).astype(int))
    return points[idx]


def curve_points(y_true, proba) -> dict[str, Any]:
    """ROC, precision-recall and calibration curve points (for the dashboard)."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    precision, recall, _ = precision_recall_curve(y_true, proba)
    prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    roc = _downsample(np.column_stack([fpr, tpr]))
    pr = _downsample(np.column_stack([recall, precision]))
    return {
        "roc": {"fpr": roc[:, 0].round(4).tolist(), "tpr": roc[:, 1].round(4).tolist()},
        "pr": {"recall": pr[:, 0].round(4).tolist(), "precision": pr[:, 1].round(4).tolist()},
        "calibration": {"mean_predicted": prob_pred.round(4).tolist(),
                        "fraction_positive": prob_true.round(4).tolist()},
    }


def threshold_table(y_true, proba, thresholds=None) -> list[dict[str, float]]:
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for t in thresholds:
        m = binary_metrics(y_true, proba, float(t))
        rows.append({k: round(float(m[k]), 4) for k in
                     ("threshold", "precision", "recall", "f1", "false_positive_rate", "accuracy")})
    return rows


# ------------------------------------------------------------------ figures

def plot_cv_comparison(table, path: Path) -> Path:
    import matplotlib.pyplot as plt

    from networksecurity.visualization import INK_SECONDARY, NEUTRAL, save_figure, series_color

    data = table.sort_values("cv_f1_mean")
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(data) + 1.6))
    y = np.arange(len(data))
    for metric, offset, color, label in [("f1", -0.14, series_color(0), "F1 (phishing)"),
                                         ("roc_auc", 0.14, series_color(1), "ROC-AUC")]:
        ax.errorbar(data[f"cv_{metric}_mean"], y + offset, xerr=data[f"cv_{metric}_std"],
                    fmt="o", color=color, ecolor=color, elinewidth=2, capsize=3,
                    markersize=7, label=label)
    for yi, (_, row) in zip(y, data.iterrows()):
        ax.text(row["cv_f1_mean"], yi - 0.36, f"{row['cv_f1_mean']:.3f}", ha="center",
                fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(y, list(data["model"]))
    ax.axvline(1.0, color=NEUTRAL, linewidth=0.8)
    ax.set_xlabel("Mean 5-fold cross-validation score on the training split (error bar = 1 std)")
    ax.set_title("Model comparison (cross-validation, training split only)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return save_figure(fig, path)


def plot_curves(curves: dict[str, dict], kind: str, title: str, path: Path) -> Path:
    """ROC (kind='roc') or precision-recall (kind='pr') curves for several models."""
    import matplotlib.pyplot as plt

    from networksecurity.visualization import NEUTRAL, save_figure, series_color

    fig, ax = plt.subplots(figsize=(6, 5.2))
    for i, (name, info) in enumerate(curves.items()):
        pts, score = info["points"], info["score"]
        if kind == "roc":
            x, y = pts["roc"]["fpr"], pts["roc"]["tpr"]
        else:
            x, y = pts["pr"]["recall"], pts["pr"]["precision"]
        ax.plot(x, y, color=series_color(i), label=f"{name} ({score:.3f})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], linestyle="--", color=NEUTRAL, linewidth=1, label="Chance")
        ax.set_xlabel("False-positive rate (legitimate sites flagged)")
        ax.set_ylabel("True-positive rate (phishing caught = recall)")
        ax.legend(title="Model (ROC-AUC)", loc="lower right", fontsize=8)
    else:
        ax.set_xlabel("Recall (phishing caught)")
        ax.set_ylabel("Precision (flagged sites that are phishing)")
        ax.legend(title="Model (PR-AUC)", loc="lower left", fontsize=8)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_title(title)
    return save_figure(fig, path)


def plot_confusion_matrix(cm: dict[str, int], title: str, path: Path) -> Path:
    import matplotlib.pyplot as plt

    from networksecurity.visualization import SEQUENTIAL_CMAP, save_figure

    matrix = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])
    totals = matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(matrix / totals, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1)
    names = [["True positive", "False negative"], ["False positive", "True negative"]]
    for i in range(2):
        for j in range(2):
            share = matrix[i, j] / totals[i, 0]
            ax.text(j, i, f"{matrix[i, j]:,}\n{share:.1%}\n{names[i][j]}", ha="center",
                    va="center", fontsize=9, color="white" if share > 0.5 else "#0b0b0b")
    ax.set_xticks([0, 1], ["Predicted phishing", "Predicted legitimate"])
    ax.set_yticks([0, 1], ["Actual phishing", "Actual legitimate"])
    ax.grid(False)
    ax.set_title(title)
    return save_figure(fig, path)


def plot_calibration(curves: dict[str, dict], path: Path) -> Path:
    import matplotlib.pyplot as plt

    from networksecurity.visualization import NEUTRAL, save_figure, series_color

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=NEUTRAL, linewidth=1, label="Perfectly calibrated")
    for i, (name, info) in enumerate(curves.items()):
        cal = info["points"]["calibration"]
        ax.plot(cal["mean_predicted"], cal["fraction_positive"], marker="o", markersize=5,
                color=series_color(i), label=f"{name} (Brier {info['brier']:.4f})")
    ax.set_xlabel("Predicted probability of phishing")
    ax.set_ylabel("Observed share that is phishing")
    ax.set_title("Calibration on the test split")
    ax.legend(loc="upper left", fontsize=8)
    return save_figure(fig, path)


def plot_threshold_analysis(rows: list[dict[str, float]], chosen: float, path: Path) -> Path:
    import matplotlib.pyplot as plt

    from networksecurity.visualization import NEUTRAL, save_figure, series_color

    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (key, label) in enumerate([("recall", "Recall (phishing caught)"),
                                      ("precision", "Precision"),
                                      ("false_positive_rate", "False-positive rate")]):
        ax.plot(t, [r[key] for r in rows], color=series_color(i), label=label)
    ax.axvline(chosen, color=NEUTRAL, linestyle="--", linewidth=1)
    ax.text(chosen + 0.01, 0.5, f"threshold {chosen}", fontsize=8, color=NEUTRAL)
    ax.set_xlabel("Decision threshold on calibrated phishing probability")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Threshold trade-off (validation split)")
    ax.legend(loc="center left", fontsize=8)
    return save_figure(fig, path)
