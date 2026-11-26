"""Controlled retraining.

Retraining is never automatic. It runs only when an administrator starts it (CLI or
the protected API endpoint), and the new model replaces the champion only if it
passes the acceptance gate, which includes not being worse than the current champion
on the SAME held-out test split.

New labelled data (optional) is validated, de-duplicated and added to the TRAINING
split only. Rows whose feature vector already exists in the validation or test split,
or that contradict an existing label, are dropped, so the fixed test split stays an
unbiased referee for comparing the old and new model.

    python -m networksecurity.pipeline.retrain --new-data new_labelled.csv
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from networksecurity.components.data_quality import clean_dataset, find_conflicts
from networksecurity.components.data_split import DataSplit, assert_no_leakage
from networksecurity.components.data_validation import DataSchema, validate_dataframe
from networksecurity.config import Settings, load_params
from networksecurity.logging.logger import get_logger
from networksecurity.pipeline.data_pipeline import PreparedData, prepare_data
from networksecurity.pipeline.training_pipeline import TrainingResult, run_training

logger = get_logger(__name__)


def _keys(df: pd.DataFrame, schema: DataSchema) -> pd.Series:
    return pd.util.hash_pandas_object(df.loc[:, list(schema.feature_columns)], index=False)


def merge_new_data(data: PreparedData, new_df: pd.DataFrame) -> tuple[PreparedData, dict[str, int]]:
    """Add validated new labelled rows to the training split without leakage."""
    schema = data.schema
    validate_dataframe(new_df, schema).raise_if_invalid()
    new_df = new_df.loc[:, list(schema.feature_columns) + [schema.target_column]].astype("int64")
    clean_new, _ = clean_dataset(new_df, schema, "drop")

    held_out = pd.concat([data.split.validation, data.split.test])
    in_held_out = _keys(clean_new, schema).isin(set(_keys(held_out, schema)))
    candidates = clean_new[~in_held_out]

    combined = pd.concat([data.split.train, candidates], ignore_index=True)
    conflicts = find_conflicts(combined.drop_duplicates(), schema)
    conflict_keys = set(_keys(combined.drop_duplicates()[conflicts], schema))
    new_keys = _keys(candidates, schema)
    conflicting = new_keys.isin(conflict_keys)
    already_in_train = new_keys.isin(set(_keys(data.split.train, schema)))
    accepted = candidates[~conflicting & ~already_in_train]

    split = DataSplit(pd.concat([data.split.train, accepted], ignore_index=True),
                      data.split.validation, data.split.test)
    assert_no_leakage(split, schema)
    stats = {
        "new_rows_received": len(new_df),
        "new_rows_after_cleaning": len(clean_new),
        "dropped_overlap_with_validation_or_test": int(in_held_out.sum()),
        "dropped_conflicting_label": int(conflicting.sum()),
        "dropped_already_in_train": int((already_in_train & ~conflicting).sum()),
        "new_rows_added_to_train": len(accepted),
    }
    return replace(data, split=split), stats


def run_retraining(
    settings: Settings | None = None,
    params: dict[str, Any] | None = None,
    new_data: pd.DataFrame | None = None,
    promote: bool = True,
) -> tuple[TrainingResult, dict[str, int]]:
    settings = settings or Settings.from_env()
    params = params or load_params(settings.params_path)
    data = prepare_data(settings, params)
    stats: dict[str, int] = {"new_rows_added_to_train": 0}
    if new_data is not None:
        data, stats = merge_new_data(data, new_data)
        logger.info("New data: %s", stats)
    result = run_training(settings, params, prepared=data, promote=promote, trigger="retrain")
    return result, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain with validation; promote only if better.")
    parser.add_argument("--new-data", type=Path, help="CSV of NEW labelled websites (30 features + Result)")
    parser.add_argument("--profile", choices=["full", "quick"])
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.profile:
        settings = replace(settings, training_profile=args.profile)
    new_df = pd.read_csv(args.new_data) if args.new_data else None
    result, stats = run_retraining(settings, new_data=new_df, promote=not args.no_promote)
    print(f"New data: {stats}")
    print(f"Candidate {result.version} ({result.selected_model}): test F1 {result.test_metrics['f1']}")
    if result.promoted:
        print("PROMOTED: the candidate passed every check and is now the champion.")
    else:
        failed = [c["name"] for c in result.gate["checks"] if not c["passed"]]
        print("NOT PROMOTED: " + ("failed " + ", ".join(failed) if failed else "promotion disabled"))


if __name__ == "__main__":
    main()
