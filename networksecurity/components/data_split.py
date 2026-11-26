"""Stratified train / validation / test split of the CLEANED dataset.

Responsibilities of each partition:
    train       hyperparameter tuning and model selection (cross-validation only)
    validation  probability calibration and decision-threshold analysis
    test        touched exactly once, for the final evaluation of the chosen model

Because the data is de-duplicated and conflicting vectors are removed first, every
feature vector is unique, so no input can appear in two partitions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from networksecurity.components.data_quality import overlap_between
from networksecurity.components.data_validation import DataSchema


@dataclass
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "validation": len(self.validation), "test": len(self.test)}

    def save(self, directory: Path) -> dict[str, str]:
        directory.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in ("train", "validation", "test"):
            path = directory / f"{name}.csv"
            getattr(self, name).to_csv(path, index=False)
            paths[name] = str(path)
        return paths

    @classmethod
    def load(cls, directory: Path) -> "DataSplit":
        return cls(*(pd.read_csv(directory / f"{n}.csv") for n in ("train", "validation", "test")))


class DataLeakageError(RuntimeError):
    pass


def split_dataset(
    clean_df: pd.DataFrame,
    schema: DataSchema,
    test_size: float,
    validation_size: float,
    seed: int,
) -> DataSplit:
    """Two-stage stratified split with a fixed seed, followed by a leakage check."""
    if not 0 < test_size < 1 or not 0 < validation_size < 1 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be in (0, 1) and sum to < 1")

    target = clean_df[schema.target_column]
    train_val, test = train_test_split(
        clean_df, test_size=test_size, stratify=target, random_state=seed
    )
    relative_val = validation_size / (1 - test_size)
    train, validation = train_test_split(
        train_val, test_size=relative_val,
        stratify=train_val[schema.target_column], random_state=seed,
    )
    split = DataSplit(*(part.reset_index(drop=True) for part in (train, validation, test)))
    assert_no_leakage(split, schema)
    return split


def assert_no_leakage(split: DataSplit, schema: DataSchema) -> None:
    """Fail loudly if any feature vector appears in more than one partition."""
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for a, b in pairs:
        shared = overlap_between(getattr(split, a), getattr(split, b), schema)
        if shared:
            raise DataLeakageError(f"{shared} feature vector(s) appear in both {a} and {b}")
