"""Data ingestion: CSV is the default source, MongoDB is optional."""
import pandas as pd
import pytest

from networksecurity.components import data_ingestion as ingestion_module
from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.entity.config_entity import DataIngestionConfig
from networksecurity.exception.exception import NetworkSecurityException

from conftest import DATA_PATH, TARGET


@pytest.fixture
def ingestion_config(pipeline_config):
    config = DataIngestionConfig(pipeline_config)
    config.data_file_path = str(DATA_PATH)
    return config


def test_csv_is_the_default_data_source(ingestion_config):
    assert ingestion_config.data_source == "csv"


def test_csv_ingestion_writes_feature_store_and_80_20_split(ingestion_config, raw_df):
    artifact = DataIngestion(ingestion_config).initiate_data_ingestion()

    feature_store = pd.read_csv(ingestion_config.feature_store_file_path)
    train = pd.read_csv(artifact.trained_file_path)
    test = pd.read_csv(artifact.test_file_path)

    assert feature_store.shape == raw_df.shape
    assert len(test) == round(len(raw_df) * 0.2)
    assert len(train) + len(test) == len(raw_df)
    assert list(train.columns) == list(raw_df.columns)
    # Every original row ends up in exactly one of train/test.
    combined = pd.concat([train, test]).sort_values(list(raw_df.columns)).reset_index(drop=True)
    expected = raw_df.sort_values(list(raw_df.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(combined, expected)


@pytest.mark.xfail(strict=True, reason="Audit issue #1: 47% duplicate rows are split randomly, "
                   "so most test rows also appear in train (data leakage). Fix in M1.")
def test_train_and_test_share_no_feature_vectors(ingestion_config):
    artifact = DataIngestion(ingestion_config).initiate_data_ingestion()
    train = pd.read_csv(artifact.trained_file_path).drop(columns=[TARGET])
    test = pd.read_csv(artifact.test_file_path).drop(columns=[TARGET])
    overlap = test.merge(train.drop_duplicates(), how="inner")
    assert len(overlap) == 0


def test_unknown_data_source_is_rejected(ingestion_config):
    ingestion_config.data_source = "excel"
    with pytest.raises(NetworkSecurityException, match="Unknown DATA_SOURCE"):
        DataIngestion(ingestion_config).load_dataframe()


def test_mongo_source_without_url_gives_clear_error(ingestion_config, monkeypatch):
    monkeypatch.delenv("MONGO_DB_URL", raising=False)
    ingestion_config.data_source = "mongo"
    with pytest.raises(NetworkSecurityException, match="MONGO_DB_URL is not set"):
        DataIngestion(ingestion_config).load_dataframe()


class _FakeCollection:
    def __init__(self, docs):
        self._docs = docs

    def find(self):
        return iter(self._docs)


class _FakeMongoClient:
    docs = []

    def __init__(self, url, *args, **kwargs):
        self.url = url

    def __getitem__(self, _database_name):
        docs = self.docs

        class _Database:
            def __getitem__(self, _collection_name):
                return _FakeCollection(docs)

        return _Database()


def test_mongo_source_drops_id_and_converts_na(ingestion_config, monkeypatch):
    _FakeMongoClient.docs = [
        {"_id": "a1", "URL_Length": 1, TARGET: 1},
        {"_id": "a2", "URL_Length": "na", TARGET: -1},
    ]
    monkeypatch.setenv("MONGO_DB_URL", "mongodb://fake-host-for-tests")
    monkeypatch.setattr(ingestion_module.pymongo, "MongoClient", _FakeMongoClient)
    ingestion_config.data_source = "mongo"

    df = DataIngestion(ingestion_config).load_dataframe()

    assert "_id" not in df.columns
    assert df["URL_Length"].isna().sum() == 1
    assert len(df) == 2


def test_ingestion_errors_keep_the_original_message(ingestion_config):
    ingestion_config.data_file_path = "does/not/exist.csv"
    with pytest.raises(NetworkSecurityException, match="does/not/exist.csv"):
        DataIngestion(ingestion_config).initiate_data_ingestion()
