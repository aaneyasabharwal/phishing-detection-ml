"""Project-wide logging: one log file per process under logs/, plus console output.

Usage:
    from networksecurity.logging.logger import get_logger
    logger = get_logger(__name__)

`logging` is still exported for older modules that call `logging.info(...)`.
"""
import logging
import os
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
LOG_FILE_PATH = LOG_DIR / f"{datetime.now():%Y_%m_%d_%H_%M_%S}_{os.getpid()}.log"
LOG_FORMAT = "[ %(asctime)s ] %(levelname)s %(name)s:%(lineno)d - %(message)s"

_root = logging.getLogger()
if not any(getattr(h, "_networksecurity", False) for h in _root.handlers):
    handlers: list[logging.Handler] = []
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(LOG_FILE_PATH, encoding="utf-8"))
    except OSError:  # read-only filesystem (e.g. some containers): console only
        pass
    handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        handler._networksecurity = True  # type: ignore[attr-defined]
        _root.addHandler(handler)
    _root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
