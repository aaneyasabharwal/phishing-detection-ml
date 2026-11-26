"""End-to-end run of the EXISTING training pipeline on a small sample.

This checks that ingestion -> validation -> transformation -> training -> model
saving all connect, from CSV, with no MongoDB and no AWS. It does not judge model
quality (that is M2/M3).
"""
import os
import shutil

import pytest

from networksecurity.constant import training_pipeline as constants
from networksecurity.pipeline import training_pipeline as pipeline_module
from networksecurity.utils.main_utils.utils import load_object

from conftest import SCHEMA_PATH


@pytest.mark.slow
def test_full_pipeline_runs_from_csv_without_mongo_or_aws(sample_df, tmp_path, monkeypatch):
    data_file = tmp_path / "sample.csv"
    sample_df.to_csv(data_file, index=False)
    (tmp_path / "data_schema").mkdir()
    shutil.copy(SCHEMA_PATH, tmp_path / "data_schema" / "schema.yaml")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MONGO_DB_URL", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setattr(constants, "DATA_SOURCE", "csv")
    monkeypatch.setattr(constants, "DATA_FILE_PATH", str(data_file))
    monkeypatch.setattr(pipeline_module, "TRAINING_BUCKET_NAME", None)

    s3_calls = []
    monkeypatch.setattr(os, "system", lambda cmd: s3_calls.append(cmd) or 0)

    artifact = pipeline_module.TrainingPipeline().run_pipeline()

    assert os.path.exists(artifact.trained_model_file_path)
    assert (tmp_path / "final_model" / "model.pkl").exists()
    assert (tmp_path / "final_model" / "preprocessor.pkl").exists()
    assert any((tmp_path / "mlruns").iterdir()), "MLflow logged nothing"
    assert s3_calls == [], "S3 sync must not run unless TRAINING_BUCKET_NAME is set"

    for metrics in (artifact.train_metric_artifact, artifact.test_metric_artifact):
        for value in (metrics.f1_score, metrics.precision_score, metrics.recall_score):
            assert 0.0 <= value <= 1.0

    # The saved model can score new rows through the saved preprocessor.
    preprocessor = load_object("final_model/preprocessor.pkl")
    model = load_object("final_model/model.pkl")
    X = sample_df.drop(columns=["Result"]).head(5)
    assert len(model.predict(preprocessor.transform(X))) == 5
