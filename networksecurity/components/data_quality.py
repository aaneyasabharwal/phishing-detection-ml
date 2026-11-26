"""Data-quality profiling and cleaning (duplicates and conflicting labels).

The raw file is never modified. `clean_dataset` returns a new DataFrame plus a
summary of exactly what was removed and why, which is saved with every training run.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from networksecurity.components.data_validation import (
    LABEL_NAMES,
    DataSchema,
    validate_dataframe,
)


@dataclass(frozen=True)
class CleaningSummary:
    raw_rows: int
    exact_duplicate_rows_removed: int
    rows_after_deduplication: int
    conflicting_feature_vectors: int
    conflicting_rows_removed: int
    conflict_strategy: str
    clean_rows: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _feature_key(df: pd.DataFrame, schema: DataSchema) -> pd.Series:
    """One hashable key per row built from the 30 feature values."""
    return pd.util.hash_pandas_object(df.loc[:, list(schema.feature_columns)], index=False)


def find_conflicts(df: pd.DataFrame, schema: DataSchema) -> pd.Series:
    """Boolean mask of rows whose feature vector appears with more than one label."""
    keys = _feature_key(df, schema)
    labels_per_key = df.groupby(keys)[schema.target_column].transform("nunique")
    return labels_per_key > 1


def clean_dataset(
    df: pd.DataFrame, schema: DataSchema, conflict_strategy: str = "drop"
) -> tuple[pd.DataFrame, CleaningSummary]:
    """Remove exact duplicates, then handle feature vectors with conflicting labels.

    conflict_strategy:
        "drop"     remove every row of a conflicting feature vector (default).
        "majority" keep the label seen most often in the RAW data (ties are dropped).
    """
    if conflict_strategy not in {"drop", "majority"}:
        raise ValueError(f"Unknown conflict_strategy '{conflict_strategy}'")

    raw_rows = len(df)
    deduplicated = df.drop_duplicates().reset_index(drop=True)
    conflict_mask = find_conflicts(deduplicated, schema)
    n_conflicting_vectors = int(_feature_key(deduplicated[conflict_mask], schema).nunique())

    if conflict_strategy == "drop":
        clean = deduplicated[~conflict_mask]
    else:
        raw_keys = _feature_key(df, schema)
        counts = df.groupby([raw_keys, df[schema.target_column]]).size().unstack(fill_value=0)
        winners = counts.idxmax(axis=1).where(counts.max(axis=1) * 2 > counts.sum(axis=1))
        dedup_keys = _feature_key(deduplicated, schema)
        keep = ~conflict_mask | (deduplicated[schema.target_column] == dedup_keys.map(winners))
        clean = deduplicated[keep]

    clean = clean.reset_index(drop=True)
    summary = CleaningSummary(
        raw_rows=raw_rows,
        exact_duplicate_rows_removed=raw_rows - len(deduplicated),
        rows_after_deduplication=len(deduplicated),
        conflicting_feature_vectors=n_conflicting_vectors,
        conflicting_rows_removed=len(deduplicated) - len(clean),
        conflict_strategy=conflict_strategy,
        clean_rows=len(clean),
    )
    return clean, summary


def _class_distribution(labels: pd.Series, schema: DataSchema) -> dict[str, Any]:
    encoded = schema.encode_target(labels)
    counts = encoded.value_counts()
    return {
        LABEL_NAMES[k]: {"count": int(counts.get(k, 0)),
                         "share": round(float(counts.get(k, 0) / len(encoded)), 4)}
        for k in (1, 0)
    }


def profile_dataset(df: pd.DataFrame, schema: DataSchema) -> dict[str, Any]:
    """Full data-quality profile of a raw dataset (used for the EDA report)."""
    validation = validate_dataframe(df, schema)
    target = schema.target_column
    features = list(schema.feature_columns)
    encoded = schema.encode_target(df[target]) if validation.is_valid else None

    duplicate_feature_vectors = int(df.duplicated(subset=features).sum())
    conflicts = find_conflicts(df.drop_duplicates(), schema)

    feature_stats: dict[str, Any] = {}
    for column in features:
        counts = df[column].value_counts().sort_index()
        stats: dict[str, Any] = {
            "value_counts": {int(k): int(v) for k, v in counts.items()},
            "mean": round(float(df[column].mean()), 4),
            "std": round(float(df[column].std()), 4),
        }
        if encoded is not None:
            stats["phishing_rate_by_value"] = {
                int(k): round(float(v), 4) for k, v in encoded.groupby(df[column]).mean().items()
            }
            stats["correlation_with_phishing"] = round(float(df[column].corr(encoded)), 4)
        feature_stats[column] = stats

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "feature_count": len(features),
        "validation": validation.as_dict(),
        "missing_values_total": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_rows": int(len(df.drop_duplicates())),
        "duplicate_feature_vectors": duplicate_feature_vectors,
        "conflicting_feature_vectors": int(
            _feature_key(df.drop_duplicates()[conflicts], schema).nunique()
        ),
        "class_distribution_raw": _class_distribution(df[target], schema),
        "class_distribution_unique": _class_distribution(df.drop_duplicates()[target], schema),
        "constant_features": [c for c in features if df[c].nunique() == 1],
        "feature_stats": feature_stats,
    }


def top_correlated_features(profile: dict[str, Any], n: int = 10) -> list[tuple[str, float]]:
    pairs = [(name, s["correlation_with_phishing"]) for name, s in profile["feature_stats"].items()
             if "correlation_with_phishing" in s]
    return sorted(pairs, key=lambda p: abs(p[1]), reverse=True)[:n]


def overlap_between(a: pd.DataFrame, b: pd.DataFrame, schema: DataSchema) -> int:
    """Number of rows in b whose feature vector also occurs in a (leakage check)."""
    keys_a = set(_feature_key(a, schema).tolist())
    return int(np.isin(_feature_key(b, schema).to_numpy(), list(keys_a)).sum())
