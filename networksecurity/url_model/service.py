"""Serve the URL model: allowlist check, calibrated probability and explanation for one URL."""
from __future__ import annotations

import threading
from typing import Any

from networksecurity.config import Settings, load_params
from networksecurity.logging.logger import get_logger
from networksecurity.registry.model_store import ModelStore
from networksecurity.url_model.allowlist import TopSites
from networksecurity.url_model.data import resolve
from networksecurity.url_model.model import explain_site
from networksecurity.url_model.sites import parse_url

logger = get_logger(__name__)


class UrlModelNotAvailable(RuntimeError):
    pass


class UrlModelService:
    def __init__(self, settings: Settings, params: dict | None = None):
        params = params or load_params(settings.params_path)
        cfg = params["url_model"]
        self.store = ModelStore(settings.model_store_dir / "url")
        self.top_sites = TopSites(resolve(cfg["top_sites"]), cfg["allowlist_top_n"])
        self._bundle: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        with self._lock:
            try:
                self._bundle = self.store.load_bundle()
            except FileNotFoundError:
                logger.warning("No URL model yet; train one with "
                               "`python -m networksecurity.url_model.train`")
                self._bundle = None
                return False
            logger.info("Serving URL model %s", self._bundle["metadata"]["version"])
            return True

    @property
    def is_ready(self) -> bool:
        return self._bundle is not None

    @property
    def version(self) -> str | None:
        return self._bundle["metadata"]["version"] if self._bundle else None

    def info(self) -> dict[str, Any]:
        if not self._bundle:
            raise UrlModelNotAvailable("No URL model is trained yet. Run "
                                       "`python -m networksecurity.url_model.train`.")
        m = self._bundle["metadata"]
        keys = ("version", "created_at", "selected_model", "decision_threshold", "unit",
                "test_metrics", "cv_metrics", "allowlist", "gate", "data", "profile")
        return {k: m.get(k) for k in keys}

    def predict(self, raw_url: str) -> dict[str, Any]:
        """Raises ValueError for URLs that cannot be scored, UrlModelNotAvailable if untrained."""
        parts = parse_url(raw_url)
        allow = self.top_sites.check(parts)
        if not self._bundle:
            raise UrlModelNotAvailable("No URL model is trained yet. Run "
                                       "`python -m networksecurity.url_model.train`.")
        meta = self._bundle["metadata"]
        threshold = float(meta["decision_threshold"])
        proba = float(self._bundle["model"].predict_proba([parts.site])[:, 1][0])
        if allow.allowed:
            verdict, basis = "legitimate", "allowlist"
        else:
            verdict = "phishing" if proba >= threshold else "legitimate"
            basis = "model"
        return {
            "url": parts.url, "host": parts.host, "site": parts.site, "site_name": parts.name,
            "suffix": parts.suffix, "hosting_platform": parts.is_private_suffix, "is_ip": parts.is_ip,
            "allowlisted": allow.allowed, "tranco_rank": allow.rank, "allowlist_reason": allow.reason,
            "phishing_probability": round(proba, 4), "threshold": threshold,
            "verdict": verdict, "basis": basis,
            "explanation": explain_site(self._bundle["base_model"], parts.site),
            "model_version": meta["version"],
            "model": meta["selected_model"]["display_name"],
            "test_metrics": {k: meta["test_metrics"][k] for k in
                             ("f1", "precision", "recall", "roc_auc", "false_positive_rate")},
        }
