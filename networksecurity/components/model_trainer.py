"""Candidate models, cross-validated hyperparameter search and model selection.

Rules enforced here (and tested):
* Only the TRAINING split is passed to this module. Every candidate is tuned with
  stratified k-fold GridSearchCV; preprocessing is inside the Pipeline, so each fold's
  preprocessor is fitted on that fold's training part only.
* The best model is chosen by mean cross-validated F1 of the phishing class
  (tie-breaker: ROC-AUC). The validation and test splits play no part in the choice.
* A DummyClassifier baseline is trained the same way so every result can be compared
  with "no skill". It is never eligible for selection.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from networksecurity.components.data_transformation import build_preprocessor
from networksecurity.components.data_validation import DataSchema
from networksecurity.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    display_name: str
    encoding: str
    factory: Callable[[int], ClassifierMixin]
    rationale: str
    eligible: bool = True


CANDIDATES: dict[str, CandidateSpec] = {
    spec.key: spec for spec in [
        CandidateSpec(
            "dummy", "Baseline (class prior)", "ordinal",
            lambda seed: DummyClassifier(strategy="prior"),
            "No-skill reference: always predicts the training class balance.",
            eligible=False,
        ),
        CandidateSpec(
            "logistic_regression", "Logistic Regression", "onehot",
            lambda seed: LogisticRegression(max_iter=5000, random_state=seed),
            "Linear, interpretable baseline; coefficients give direction of effect.",
        ),
        CandidateSpec(
            "decision_tree", "Decision Tree", "ordinal",
            lambda seed: DecisionTreeClassifier(random_state=seed),
            "Human-readable rules; captures interactions; prone to overfitting.",
        ),
        CandidateSpec(
            "random_forest", "Random Forest", "ordinal",
            lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
            "Bagged trees: reduces variance of a single tree; robust default.",
        ),
        CandidateSpec(
            "gradient_boosting", "Gradient Boosting", "ordinal",
            lambda seed: GradientBoostingClassifier(random_state=seed),
            "Sequential trees fit residual errors; strong on tabular data.",
        ),
        CandidateSpec(
            "adaboost", "AdaBoost", "ordinal",
            lambda seed: AdaBoostClassifier(algorithm="SAMME", random_state=seed),
            "Reweights hard examples; classic boosting, compared with gradient boosting.",
        ),
    ]
}


def false_positive_rate(y_true, y_pred) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    # make_scorer negates "lower is better" metrics; the sign is flipped back below.
    "fpr": make_scorer(false_positive_rate, greater_is_better=False),
}
NEGATED_METRICS = {"fpr"}


def build_pipeline(spec: CandidateSpec, schema: DataSchema, seed: int) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(spec.encoding, schema)),
        ("model", spec.factory(seed)),
    ])


@dataclass
class CandidateResult:
    key: str
    display_name: str
    encoding: str
    eligible: bool
    best_params: dict[str, Any]
    cv_mean: dict[str, float]
    cv_std: dict[str, float]
    train_mean: dict[str, float]
    n_configurations: int
    search_seconds: float
    refit_seconds: float
    inference_ms_per_1000: float
    best_estimator: Pipeline = field(repr=False)

    @property
    def overfit_gap_f1(self) -> float:
        return self.train_mean["f1"] - self.cv_mean["f1"]

    def as_row(self) -> dict[str, Any]:
        row = {
            "model": self.display_name,
            "key": self.key,
            "eligible": self.eligible,
            "encoding": self.encoding,
            "configurations_tried": self.n_configurations,
        }
        for metric in SCORING:
            row[f"cv_{metric}_mean"] = round(self.cv_mean[metric], 4)
            row[f"cv_{metric}_std"] = round(self.cv_std[metric], 4)
        row["train_f1_mean"] = round(self.train_mean["f1"], 4)
        row["overfit_gap_f1"] = round(self.overfit_gap_f1, 4)
        row["search_seconds"] = round(self.search_seconds, 2)
        row["refit_seconds"] = round(self.refit_seconds, 3)
        row["inference_ms_per_1000_rows"] = round(self.inference_ms_per_1000, 3)
        row["best_params"] = {k.replace("model__", ""): v for k, v in self.best_params.items()}
        return row


def tune_candidate(
    spec: CandidateSpec,
    grid: dict[str, list],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    schema: DataSchema,
    seed: int,
    cv_folds: int,
    n_jobs: int,
) -> CandidateResult:
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = GridSearchCV(
        build_pipeline(spec, schema, seed),
        param_grid=grid or {},
        scoring=SCORING,
        refit="f1",
        cv=cv,
        n_jobs=n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    started = time.perf_counter()
    search.fit(X_train, y_train)
    search_seconds = time.perf_counter() - started

    best = search.best_index_
    results = search.cv_results_

    def pick(prefix: str) -> dict[str, float]:
        values = {}
        for metric in SCORING:
            value = float(results[f"{prefix}_{metric}"][best])
            values[metric] = -value if metric in NEGATED_METRICS and prefix.endswith("test") else value
        return values

    cv_mean = pick("mean_test")
    cv_std = {m: float(results[f"std_test_{m}"][best]) for m in SCORING}
    train_mean = {m: (-float(results[f"mean_train_{m}"][best]) if m in NEGATED_METRICS
                      else float(results[f"mean_train_{m}"][best])) for m in SCORING}

    estimator = search.best_estimator_
    sample = X_train.iloc[: min(1000, len(X_train))]
    started = time.perf_counter()
    for _ in range(5):
        estimator.predict_proba(sample)
    inference = (time.perf_counter() - started) / 5 * (1000 / len(sample)) * 1000

    logger.info("%s: CV F1 %.4f +/- %.4f (%d configs, %.1fs)", spec.display_name,
                cv_mean["f1"], cv_std["f1"], len(results["params"]), search_seconds)
    return CandidateResult(
        key=spec.key,
        display_name=spec.display_name,
        encoding=spec.encoding,
        eligible=spec.eligible,
        best_params=dict(search.best_params_),
        cv_mean=cv_mean,
        cv_std=cv_std,
        train_mean=train_mean,
        n_configurations=len(results["params"]),
        search_seconds=search_seconds,
        refit_seconds=float(search.refit_time_),
        inference_ms_per_1000=inference,
        best_estimator=estimator,
    )


def run_experiments(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    schema: DataSchema,
    params: dict[str, Any],
    profile: str,
    candidates: list[str] | None = None,
) -> list[CandidateResult]:
    grids = params["profiles"][profile]
    keys = candidates or list(CANDIDATES)
    seed, folds = params["seed"], params["training"]["cv_folds"]
    n_jobs = params["training"].get("n_jobs", -1)
    return [
        tune_candidate(CANDIDATES[k], grids.get(k, {}), X_train, y_train, schema, seed, folds, n_jobs)
        for k in keys
    ]


def select_best(results: list[CandidateResult], metric: str, tie_breaker: str) -> CandidateResult:
    """Highest mean CV `metric` (rounded to 4 dp), ties broken by `tie_breaker`."""
    eligible = [r for r in results if r.eligible]
    if not eligible:
        raise ValueError("No eligible candidate models were trained")
    return max(eligible, key=lambda r: (round(r.cv_mean[metric], 4),
                                        round(r.cv_mean[tie_breaker], 4)))


def comparison_table(results: list[CandidateResult]) -> pd.DataFrame:
    table = pd.DataFrame([r.as_row() for r in results])
    return table.sort_values(["eligible", "cv_f1_mean"], ascending=[False, False]).reset_index(drop=True)


def mean_cv_f1(results: list[CandidateResult]) -> np.ndarray:
    return np.array([r.cv_mean["f1"] for r in results])
