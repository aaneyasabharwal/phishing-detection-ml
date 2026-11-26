"""Small file helpers used across the project."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

from networksecurity.exception.exception import NetworkSecurityException


def read_yaml_file(file_path: str | Path) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def write_yaml_file(file_path: str | Path, content: object) -> None:
    try:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as file:
            yaml.safe_dump(content, file, sort_keys=False)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(file_path: str | Path, content: Any) -> Path:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return path


def read_json(file_path: str | Path) -> Any:
    return json.loads(Path(file_path).read_text(encoding="utf-8"))


def save_object(file_path: str | Path, obj: object) -> None:
    """Persist a Python object with joblib (efficient for scikit-learn models)."""
    try:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, file_path)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def load_object(file_path: str | Path) -> object:
    """Load an object saved with save_object. Only load files this project created:
    unpickling runs code, so never load model files from untrusted sources."""
    try:
        if not Path(file_path).exists():
            raise FileNotFoundError(f"The file: {file_path} does not exist")
        return joblib.load(file_path)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
