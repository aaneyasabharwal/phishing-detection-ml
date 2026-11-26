"""Train the URL model: python -m networksecurity.url_model.train [--profile quick] [--no-promote]

Steps (the same discipline as the indicator model):
1. one row per site, conflicting labels and hosting platforms removed (data.py);
2. stratified 60/20/20 split of unique sites, so no site is in two splits;
3. each candidate tuned with stratified k-fold GridSearchCV on the training split only;
4. the best mean CV F1 (tie-breaker ROC-AUC) is selected, calibrated (sigmoid) on the
   validation split and evaluated once on the test split;
5. acceptance gate, versioned model store (model_store/url), MLflow run, reports/url_model/.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from networksecurity.components.model_evaluation import binary_metrics, rounded
from networksecurity.config import Settings, load_params
from networksecurity.logging.logger import get_logger
from networksecurity.registry.model_store import ModelStore, assess_candidate
from networksecurity.registry.tracking import git_revision
from networksecurity.url_model.allowlist import TopSites
from networksecurity.url_model.data import build_sites, load_urls, resolve
from networksecurity.url_model.model import SiteVectorizer
from networksecurity.url_model.sites import parse_url

logger = get_logger(__name__)
MLFLOW_EXPERIMENT = "phishing-url-model"
SCORING = {"f1": "f1", "precision": "precision", "recall": "recall", "roc_auc": "roc_auc",
           "accuracy": "accuracy"}

CANDIDATES = {
    "baseline": ("Baseline (class prior)", lambda seed: DummyClassifier(strategy="prior")),
    "naive_bayes": ("Multinomial Naive Bayes", lambda seed: MultinomialNB()),
    "logistic_regression": ("Logistic Regression", lambda seed: LogisticRegression(
        max_iter=3000, class_weight="balanced", random_state=seed)),
}


def choose_threshold(y_val: np.ndarray, proba: np.ndarray, setting: str | float) -> float:
    """A fixed number, or "validation_f1": the threshold that maximises F1 on the validation
    split (searched on a 0.05 grid). The test split is never used for this choice."""
    if setting != "validation_f1":
        return float(setting)
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        pred = proba >= t
        tp = float((pred & (y_val == 1)).sum())
        f1 = 2 * tp / (pred.sum() + (y_val == 1).sum()) if pred.sum() else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def url_store(settings: Settings) -> ModelStore:
    return ModelStore(settings.model_store_dir / "url")


def allowlist_stats(urls: pd.DataFrame, top_sites: TopSites) -> dict[str, Any]:
    """How the allowlist rule behaves on every labelled URL (it is not learned from data)."""
    allowed = []
    for url in urls["url"]:
        try:
            allowed.append(top_sites.check(parse_url(url)).allowed)
        except ValueError:
            allowed.append(False)
    allowed = np.array(allowed)
    y = urls["y"].to_numpy()
    return {
        "top_n": top_sites.top_n, "source": top_sites.source,
        "legitimate_urls_allowlisted": int(allowed[y == 0].sum()),
        "legitimate_share_allowlisted": round(float(allowed[y == 0].mean()), 4),
        "phishing_urls_allowlisted": int(allowed[y == 1].sum()),
        "phishing_share_allowlisted": round(float(allowed[y == 1].mean()), 5),
    }


def run_url_training(settings: Settings | None = None, params: dict | None = None,
                     profile: str = "full", promote: bool = True,
                     write_reports: bool = True) -> dict[str, Any]:
    settings = settings or Settings.from_env()
    params = params or load_params(settings.params_path)
    cfg = params["url_model"]
    seed = params["seed"]
    grids = dict(cfg["profiles"][profile])
    sample_sites = grids.pop("sample_sites", None)
    started = time.time()

    urls = load_urls(cfg["dataset"])
    sites, summary = build_sites(urls, cfg["min_platform_urls"])
    if sample_sites and sample_sites < len(sites):
        sites, _ = train_test_split(sites, train_size=sample_sites, stratify=sites["y"],
                                    random_state=seed)
    logger.info("URL data: %s", summary.as_dict())

    rest, test = train_test_split(sites, test_size=cfg["test_size"], stratify=sites["y"],
                                  random_state=seed)
    val_share = cfg["validation_size"] / (1 - cfg["test_size"])
    train, val = train_test_split(rest, test_size=val_share, stratify=rest["y"], random_state=seed)
    assert not (set(train.site) & set(test.site)) and not (set(train.site) & set(val.site))
    split_sizes = {"train": len(train), "validation": len(val), "test": len(test)}
    logger.info("URL split sizes: %s", split_sizes)

    cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
    rows, fitted = [], {}
    for key, (name, make) in CANDIDATES.items():
        grid = grids.get(key, {}) if key != "baseline" else {}
        pipe = Pipeline([("vec", SiteVectorizer()), ("clf", make(seed))])
        t0 = time.time()
        search = GridSearchCV(pipe, grid or {"clf": [pipe.named_steps["clf"]]}, scoring=SCORING,
                              refit="f1", cv=cv, n_jobs=cfg.get("n_jobs", 1))
        search.fit(train["site"], train["y"])
        i = search.best_index_
        res = search.cv_results_
        row = {"model": name, "key": key, "eligible": key != "baseline",
               "configurations_tried": len(res["params"]),
               **{f"cv_{m}_mean": round(float(res[f"mean_test_{m}"][i]), 4) for m in SCORING},
               **{f"cv_{m}_std": round(float(res[f"std_test_{m}"][i]), 4) for m in SCORING},
               "best_params": {k: v for k, v in search.best_params_.items() if k != "clf"},
               "search_seconds": round(time.time() - t0, 1)}
        rows.append(row)
        fitted[key] = search.best_estimator_
        logger.info("%s: CV F1 %.4f +/- %.4f", name, row["cv_f1_mean"], row["cv_f1_std"])

    table = pd.DataFrame(rows)
    eligible = table[table["eligible"]].sort_values(["cv_f1_mean", "cv_roc_auc_mean"], ascending=False)
    best = eligible.iloc[0]
    base = fitted[best["key"]]
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv="prefit").fit(val["site"], val["y"])
    val_proba = calibrated.predict_proba(val["site"])[:, 1]
    threshold = choose_threshold(val["y"].to_numpy(), val_proba, cfg["decision_threshold"])
    test_proba = calibrated.predict_proba(test["site"])[:, 1]
    test_metrics = rounded(binary_metrics(test["y"], test_proba, threshold))
    uncal = rounded(binary_metrics(test["y"], base.predict_proba(test["site"])[:, 1], threshold))
    val_metrics = rounded(binary_metrics(val["y"], val_proba, threshold))
    logger.info("URL model test metrics: %s", {k: test_metrics[k] for k in ("f1", "recall", "roc_auc")})

    top_sites = TopSites(resolve(cfg["top_sites"]), cfg["allowlist_top_n"])
    allow = allowlist_stats(urls, top_sites)

    store = url_store(settings)
    champion = store.champion_version()
    champion_metrics = None
    if champion:
        champion_metrics = store.load_bundle(champion)["metadata"]["test_metrics"]
    decision = assess_candidate(test_metrics, float(best["cv_f1_mean"]), cfg["acceptance"],
                                champion_metrics)

    metadata = {
        "model_type": "url",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "selected_model": {"key": best["key"], "display_name": best["model"],
                           "best_params": best["best_params"]},
        "selection_rule": "highest mean CV F1 on the training split (tie-breaker ROC-AUC)",
        "calibration": "sigmoid (validation split)",
        "decision_threshold": threshold,
        "positive_class": "phishing (1)",
        "unit": "site (registered domain incl. private suffixes); scheme, www, sub-domains "
                "and path are ignored",
        "data": {**summary.as_dict(), "sampled_sites": int(sample_sites or 0),
                 "split_sizes": split_sizes, "dataset": str(cfg["dataset"])},
        "cv_table": table.to_dict("records"),
        "cv_metrics": {k.replace("cv_", "").replace("_mean", ""): best[k]
                       for k in best.index if k.startswith("cv_") and k.endswith("_mean")},
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_metrics_uncalibrated": uncal,
        "allowlist": allow,
        "gate": decision.as_dict(),
        "code_version": git_revision(),
        "training_seconds": round(time.time() - started, 1),
    }
    bundle = {"model": calibrated, "base_model": base, "metadata": metadata}
    version = store.save_candidate(bundle, {"model": best["model"], "test_f1": test_metrics["f1"],
                                            "test_roc_auc": test_metrics["roc_auc"], "profile": profile})
    store.record_decision(version, decision)
    promoted = False
    if decision.approved and promote:
        store.promote(version, "passed the URL acceptance gate")
        promoted = True
    metadata["version"], metadata["promoted"] = version, promoted

    _log_mlflow(settings, metadata)
    if write_reports:
        _write_reports(settings.reports_dir / "url_model", metadata, table)
    logger.info("URL model %s %s", version, "promoted to champion" if promoted else
                ("approved, not promoted" if decision.approved else "rejected by the gate"))
    return metadata


def _log_mlflow(settings: Settings, meta: dict[str, Any]) -> None:
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"url-model {meta['version']}"):
            mlflow.set_tags({"model_type": "url", "version": meta["version"],
                             "selected_model": meta["selected_model"]["display_name"],
                             "profile": meta["profile"], "approved": str(meta["gate"]["approved"])})
            mlflow.log_params({"sites": meta["data"]["clean_sites"],
                               **{k: v for k, v in meta["selected_model"]["best_params"].items()}})
            mlflow.log_metrics({f"test_{k}": v for k, v in meta["test_metrics"].items()
                                if isinstance(v, (int, float))})
            mlflow.log_metrics({f"cv_{k}": v for k, v in meta["cv_metrics"].items()})
    except Exception as exc:  # tracking must never break training
        logger.warning("MLflow logging for the URL model failed: %s", exc)


def _write_reports(directory: Path, meta: dict[str, Any], table: pd.DataFrame) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    table.to_csv(directory / "model_comparison.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the URL (site name) phishing model")
    parser.add_argument("--profile", default="full", choices=["full", "quick"])
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()
    meta = run_url_training(profile=args.profile, promote=not args.no_promote)
    t = meta["test_metrics"]
    print(f"URL model {meta['version']} ({meta['selected_model']['display_name']}): test F1 "
          f"{t['f1']:.4f}, recall {t['recall']:.4f}, ROC-AUC {t['roc_auc']:.4f}, FPR "
          f"{t['false_positive_rate']:.4f} -> {'promoted' if meta['promoted'] else 'not promoted'}")


if __name__ == "__main__":
    main()
