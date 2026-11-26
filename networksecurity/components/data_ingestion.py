"""Load the raw dataset from the configured source.

DATA_SOURCE=csv   (default) read the versioned CSV file in Network_Data/.
DATA_SOURCE=mongo read the collection loaded by push_data.py (needs MONGO_DB_URL).

The raw data is returned unchanged; cleaning happens in data_quality.py.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymongo

from networksecurity.config import Settings
from networksecurity.constant.training_pipeline import (
    DATA_INGESTION_COLLECTION_NAME,
    DATA_INGESTION_DATABASE_NAME,
)
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import get_logger

logger = get_logger(__name__)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file with line endings normalised (same on Windows and Linux)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def dataframe_sha256(df: pd.DataFrame) -> str:
    """Content fingerprint of a DataFrame (used to record exactly which data trained a model)."""
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    header = ",".join(map(str, df.columns)).encode()
    return hashlib.sha256(header + hashed.tobytes()).hexdigest()


def _na_strings_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Some exports store missing values as the text 'na'; turn them into NaN."""
    with pd.option_context("future.no_silent_downcasting", True):
        return df.replace({"na": np.nan}).infer_objects()


class DataIngestion:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()

    def export_csv_as_dataframe(self) -> pd.DataFrame:
        try:
            df = pd.read_csv(self.settings.data_file_path)
            return _na_strings_to_nan(df)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def export_collection_as_dataframe(self) -> pd.DataFrame:
        try:
            mongo_db_url = os.getenv("MONGO_DB_URL")
            if not mongo_db_url:
                raise ValueError("DATA_SOURCE is 'mongo' but MONGO_DB_URL is not set")
            client = pymongo.MongoClient(mongo_db_url)
            collection = client[DATA_INGESTION_DATABASE_NAME][DATA_INGESTION_COLLECTION_NAME]
            df = pd.DataFrame(list(collection.find()))
            if "_id" in df.columns:
                df = df.drop(columns=["_id"])
            return _na_strings_to_nan(df)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def load_dataframe(self) -> pd.DataFrame:
        source = self.settings.data_source
        if source == "csv":
            df = self.export_csv_as_dataframe()
        elif source == "mongo":
            df = self.export_collection_as_dataframe()
        else:
            raise NetworkSecurityException(
                ValueError(f"Unknown DATA_SOURCE '{source}'. Use 'csv' or 'mongo'."), sys
            )
        logger.info("Loaded %d rows x %d columns from %s", len(df), len(df.columns), source)
        return df
