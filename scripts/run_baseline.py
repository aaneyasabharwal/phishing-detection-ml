"""Run the EXISTING training pipeline unchanged and record a reproducible baseline.

The original code passes no random_state anywhere, so scikit-learn falls back to
NumPy's global random generator. Seeding that generator here makes the whole run
repeatable without changing the pipeline's (known-flawed) methodology. The point
is to have honest "before" numbers to compare against after M1-M3.

Usage (from the repository root):
    python scripts/run_baseline.py [--seed 42] [--out reports/baseline_before.json]
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="reports/baseline_before.json")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT))
    os.environ.setdefault("DATA_SOURCE", "csv")
    os.environ.setdefault("MLFLOW_TRACKING_URI", (REPO_ROOT / "mlruns").as_uri())

    random.seed(args.seed)
    np.random.seed(args.seed)

    import pandas as pd
    import sklearn
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    from networksecurity.constant import training_pipeline as constants
    from networksecurity.pipeline.training_pipeline import TrainingPipeline
    from networksecurity.utils.main_utils.utils import load_numpy_array_data, load_object

    data_path = Path(constants.DATA_FILE_PATH)
    data_sha256 = hashlib.sha256(data_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    pipeline = TrainingPipeline()
    started = time.time()
    artifact = pipeline.run_pipeline()
    duration = time.time() - started

    model = load_object("final_model/model.pkl")
    run_dir = Path(pipeline.training_pipeline_config.artifact_dir)
    train_arr = load_numpy_array_data(run_dir / "data_transformation" / "transformed" / "train.npy")
    test_arr = load_numpy_array_data(run_dir / "data_transformation" / "transformed" / "test.npy")
    X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
    X_test, y_test = test_arr[:, :-1], test_arr[:, -1]

    def scores(y_true, y_pred, positive_label):
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, pos_label=positive_label),
            "recall": recall_score(y_true, y_pred, pos_label=positive_label),
            "f1": f1_score(y_true, y_pred, pos_label=positive_label),
        }

    # Leakage analysis: which test rows have an identical feature vector in train?
    train_keys = {row.tobytes() for row in X_train}
    seen = np.array([row.tobytes() in train_keys for row in X_test])
    y_pred_test = model.predict(X_test)

    report = {
        "description": "Baseline of the ORIGINAL pipeline (before M1-M3 fixes). "
        "Known flaws: random split before de-duplication, model chosen by r2 on the "
        "test set, positive class = legitimate. Do not quote these as final results.",
        "seed": args.seed,
        "duration_seconds": round(duration, 1),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "dataset": {
            "path": str(data_path).replace("\\", "/"),
            "sha256_lf_normalised": data_sha256,
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
        },
        "selected_model": {
            "class": type(model).__name__,
            "params": {k: v for k, v in model.get_params().items() if k != "verbose"},
        },
        "pipeline_reported_metrics": {
            "note": "As computed by the existing code: positive class = 1 = LEGITIMATE.",
            "train": vars(artifact.train_metric_artifact),
            "test": vars(artifact.test_metric_artifact),
        },
        "test_metrics_phishing_as_positive": {
            "note": "Same predictions, scored with phishing (label 0 after the pipeline's "
            "-1 -> 0 mapping) as the positive class.",
            **scores(y_test, y_pred_test, positive_label=0),
        },
        "leakage_analysis": {
            "test_rows_with_identical_vector_in_train": int(seen.sum()),
            "share_of_test_rows_seen_in_train": round(float(seen.mean()), 4),
            "metrics_on_seen_test_rows_phishing_positive": scores(
                y_test[seen], y_pred_test[seen], positive_label=0
            ),
            "metrics_on_unseen_test_rows_phishing_positive": scores(
                y_test[~seen], y_pred_test[~seen], positive_label=0
            ),
        },
    }

    def _clean(value):
        if isinstance(value, dict):
            return {k: _clean(v) for k, v in value.items()}
        if isinstance(value, (np.floating, float)):
            return round(float(value), 4)
        if isinstance(value, np.integer):
            return int(value)
        if value is None or isinstance(value, (str, int, bool, list)):
            return value
        return str(value)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_clean(report), indent=2) + "\n")
    print(json.dumps(_clean(report), indent=2))


if __name__ == "__main__":
    main()
