"""Run a drift check from the command line (suitable for a scheduled job).

    python -m networksecurity.monitoring.run_drift                    # logged API predictions
    python -m networksecurity.monitoring.run_drift --csv batch.csv    # a file of new inputs

Exit code 0 = no dataset drift, 2 = drift alert, 1 = error (no model / no data).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from networksecurity.components.data_validation import DataSchema, validate_dataframe
from networksecurity.config import Settings, load_params
from networksecurity.monitoring.drift import DriftThresholds, detect_drift, save_drift_report
from networksecurity.monitoring.prediction_log import PredictionLogger
from networksecurity.registry.model_store import ModelStore


def run(settings: Settings, csv: Path | None = None, limit: int | None = None,
        label: str | None = None) -> dict:
    store = ModelStore(settings.model_store_dir)
    champion = store.champion_version()
    if champion is None:
        raise RuntimeError("No champion model: train one first (python main.py)")
    reference = json.loads((store.version_dir(champion) / "reference_profile.json").read_text())
    schema = DataSchema.load(settings.schema_path)
    if csv is not None:
        current = pd.read_csv(csv)
        validate_dataframe(current, schema, require_target=False).raise_if_invalid()
        label = label or f"file: {csv.name}"
    else:
        current = PredictionLogger(settings.monitoring_dir).features_frame(limit)
        if current.empty:
            raise RuntimeError("No logged predictions yet")
        label = label or "logged predictions"
    thresholds = DriftThresholds.from_params(load_params(settings.params_path))
    report = detect_drift(reference, current, schema, thresholds, current_label=label)
    report["model_version"] = champion
    save_drift_report(report, settings.monitoring_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--limit", type=int, help="only the most recent N logged predictions")
    parser.add_argument("--label")
    args = parser.parse_args()
    try:
        report = run(Settings.from_env(), args.csv, args.limit, args.label)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    s = report["summary"]
    print(f"{report['current_label']}: {report['current_rows']} rows, {s['features_alert']} alert, "
          f"{s['features_warning']} warning, max PSI {s['max_psi']:.3f}, "
          f"dataset drift: {s['dataset_drift']}" + ("" if report["reliable"] else " (too few rows)"))
    sys.exit(2 if s["dataset_drift"] else 0)


if __name__ == "__main__":
    main()
