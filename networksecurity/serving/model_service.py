"""Loads the champion model once and serves predictions and explanations.

Every prediction goes through the same steps as training: schema validation, the
30 features in schema order as integers, then the saved pipeline (preprocessing +
selected model + calibration). Nothing is refitted at inference time.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import pandas as pd

from networksecurity.components.data_validation import (
    LABEL_NAMES,
    PHISHING,
    DataSchema,
    coerce_features,
    validate_dataframe,
)
from networksecurity.components.explainability import explain_prediction
from networksecurity.config import Settings
from networksecurity.logging.logger import get_logger
from networksecurity.registry.model_store import ModelStore

logger = get_logger(__name__)


class ModelNotAvailable(RuntimeError):
    pass


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.schema = DataSchema.load(settings.schema_path)
        self.store = ModelStore(settings.model_store_dir)
        self._bundle: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self.loaded_at: float | None = None

    # ---------------------------------------------------------------- loading
    def load(self) -> bool:
        """(Re)load the current champion. Returns False if no champion exists yet."""
        with self._lock:
            try:
                bundle = self.store.load_bundle()
            except FileNotFoundError:
                logger.warning("No champion model in %s", self.settings.model_store_dir)
                self._bundle = None
                return False
            self._check_compatible(bundle)
            self._bundle = bundle
            self.loaded_at = time.time()
            logger.info("Serving model %s (%s)", bundle["metadata"]["version"],
                        bundle["metadata"]["selected_model"]["display_name"])
            return True

    def _check_compatible(self, bundle: dict[str, Any]) -> None:
        if bundle["metadata"]["feature_columns"] != list(self.schema.feature_columns):
            raise RuntimeError("Model was trained on a different feature schema than the "
                               "current data_schema/schema.yaml; retrain the model.")

    @property
    def bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            raise ModelNotAvailable("No trained model is available. Run `python main.py` first.")
        return self._bundle

    @property
    def is_ready(self) -> bool:
        return self._bundle is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return self.bundle["metadata"]

    @property
    def version(self) -> str | None:
        return self._bundle["metadata"]["version"] if self._bundle else None

    # ---------------------------------------------------------------- prediction
    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        validate_dataframe(df, self.schema, require_target=False).raise_if_invalid()
        return coerce_features(df, self.schema)

    def predict(self, df: pd.DataFrame, explain: bool = False) -> list[dict[str, Any]]:
        bundle = self.bundle
        X = self.validate(df)
        threshold = bundle["metadata"]["decision_threshold"]
        proba = bundle["model"].predict_proba(X)[:, 1]
        results = []
        for i, p in enumerate(proba):
            label = int(p >= threshold)
            item = {
                "prediction": LABEL_NAMES[label],
                "label": label,
                "is_phishing": label == PHISHING,
                "phishing_probability": round(float(p), 4),
                "confidence": round(float(p if label else 1 - p), 4),
                "threshold": threshold,
                "model_version": bundle["metadata"]["version"],
            }
            if explain:
                item["explanation"] = explain_prediction(bundle, X.iloc[[i]])
            results.append(item)
        return results

    def info(self) -> dict[str, Any]:
        meta = self.metadata
        return {
            "model_version": meta["version"],
            "selected_model": meta["selected_model"],
            "trained_at": meta["created_at"],
            "decision_threshold": meta["decision_threshold"],
            "calibration": meta["calibration"],
            "positive_class": meta["positive_class"],
            "cv_metrics": meta["cv_metrics"],
            "validation_metrics": meta["validation_metrics"],
            "test_metrics": meta["test_metrics"],
            "gate": meta["gate"],
            "data": meta["data"],
            "code_version": meta["code_version"],
            "feature_count": len(meta["feature_columns"]),
        }
