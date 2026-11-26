"""Prediction monitoring log (JSON Lines, one record per prediction).

What is stored: timestamp, a random request id, model version, the 30 indicator
codes, the prediction, the calibrated probability and the request channel.
What is NOT stored: IP addresses, user agents, URLs, names or any other personal
data. The indicator codes are coarse -1/0/1 flags about a website, not about a person.

The logged inputs are the "current data" for drift monitoring.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_lock = threading.Lock()


class PredictionLogger:
    def __init__(self, directory: Path):
        self.path = Path(directory) / "predictions.jsonl"

    def log(self, features: pd.DataFrame, results: list[dict[str, Any]], channel: str) -> str:
        request_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        lines = []
        for (_, row), result in zip(features.iterrows(), results):
            lines.append(json.dumps({
                "timestamp": now,
                "request_id": request_id,
                "channel": channel,
                "model_version": result["model_version"],
                "prediction": result["prediction"],
                "phishing_probability": result["phishing_probability"],
                "features": {k: int(v) for k, v in row.items()},
            }))
        with _lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        return request_id

    def read(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        if limit:
            lines = lines[-limit:]
        return [json.loads(line) for line in lines if line.strip()]

    def features_frame(self, limit: int | None = None) -> pd.DataFrame:
        records = self.read(limit)
        return pd.DataFrame([r["features"] for r in records])

    def summary(self) -> dict[str, Any]:
        records = self.read()
        if not records:
            return {"count": 0}
        df = pd.DataFrame([{k: r[k] for k in ("timestamp", "model_version", "prediction",
                                               "phishing_probability", "channel")}
                           for r in records])
        return {
            "count": len(df),
            "first": df["timestamp"].min(),
            "last": df["timestamp"].max(),
            "phishing_share": round(float((df["prediction"] == "phishing").mean()), 4),
            "by_model_version": df["model_version"].value_counts().to_dict(),
            "by_channel": df["channel"].value_counts().to_dict(),
        }
