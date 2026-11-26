"""Data ingestion: CSV is the default source, MongoDB is optional."""
from dataclasses import replace

import pytest

from networksecurity.components import data_ingestion as ingestion_module
from networksecurity.components.data_ingestion import DataIngestion, dataframe_sha256, file_sha256
from networksecurity.exception.exception import NetworkSecurityException

from conftest import DATA_PATH, TARGET


def test_csv_is_the_default_data_source(settings):
    assert settings.data_source == "csv"


def test_csv_ingestion_returns_raw_data_unchanged(settings, raw_df):
    df = DataIngestion(settings).load_dataframe()
    assert df.shape == raw_df.shape
    assert df.equals(raw_df)


def test_unknown_data_source_is_rejected(settings):
    with pytest.raises(NetworkSecurityException, match="Unknown DATA_SOURCE"):
        DataIngestion(replace(settings, data_source="excel")).load_dataframe()


def test_mongo_source_without_url_gives_clear_error(settings, monkeypatch):
    monkeypatch.delenv("MONGO_DB_URL", raising=False)
    with pytest.raises(NetworkSecurityException, match="MONGO_DB_URL is not set"):
        DataIngestion(replace(settings, data_source="mongo")).load_dataframe()


class _FakeMongoClient:
    docs = []

    def __init__(self, url, *args, **kwargs):
        self.url = url

    def __getitem__(self, _database):
        docs = self.docs

        class _Collection:
            def find(self):
                return iter(docs)

        class _Database:
            def __getitem__(self, _name):
                return _Collection()

        return _Database()


def test_mongo_source_drops_id_and_converts_na(settings, monkeypatch):
    _FakeMongoClient.docs = [
        {"_id": "a1", "URL_Length": 1, TARGET: 1},
        {"_id": "a2", "URL_Length": "na", TARGET: -1},
    ]
    monkeypatch.setenv("MONGO_DB_URL", "mongodb://fake-host-for-tests")
    monkeypatch.setattr(ingestion_module.pymongo, "MongoClient", _FakeMongoClient)
    df = DataIngestion(replace(settings, data_source="mongo")).load_dataframe()
    assert "_id" not in df.columns
    assert df["URL_Length"].isna().sum() == 1


def test_ingestion_errors_keep_the_original_message(settings):
    missing = replace(settings, data_file_path=DATA_PATH.parent / "does_not_exist.csv")
    with pytest.raises(NetworkSecurityException, match="does_not_exist.csv"):
        DataIngestion(missing).load_dataframe()


def test_fingerprints_are_stable(raw_df):
    assert file_sha256(DATA_PATH) == file_sha256(DATA_PATH)
    assert dataframe_sha256(raw_df) == dataframe_sha256(raw_df.copy())
    assert dataframe_sha256(raw_df) != dataframe_sha256(raw_df.head(100))
