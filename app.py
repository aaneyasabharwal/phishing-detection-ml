"""FastAPI prediction service for phishing website detection.

Start:  uvicorn app:app --host 0.0.0.0 --port 8000      (or: python app.py)
Docs:   http://localhost:8000/docs

The model takes the 30 phishing indicators of the UCI dataset (codes -1/0/1).
POST /predict/url (experimental) computes them from a live URL first: it fetches the
page, DNS and registration data, and reports which indicators could not be measured.
"""
from __future__ import annotations

import io
import json
import os
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import RedirectResponse

from networksecurity.components.data_validation import DataValidationError
from networksecurity.config import REPO_ROOT, Settings
from networksecurity.logging.logger import get_logger
from networksecurity.monitoring.prediction_log import PredictionLogger
from networksecurity.registry.model_store import PromotionError
from networksecurity.serving.model_service import ModelNotAvailable, ModelService
from networksecurity.serving.schemas import (
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    BatchRequest,
    BatchResponse,
    PredictionResponse,
    UrlRequest,
    WebsiteFeatures,
)
from networksecurity.url_analysis import (
    HostNotFoundError,
    LiveNetwork,
    UnsafeURLError,
    UrlFeatureExtractor,
)
from networksecurity.url_model.service import UrlModelNotAvailable, UrlModelService

logger = get_logger("api")
URL_NOTICE = ("The verdict comes from the URL model, trained on 196,377 recent sites (PhiUSIIL, "
              "2024) and tested on sites it never saw; it judges the site name only. Well-known "
              "sites are recognised from the Tranco top-sites list. The page indicators and the "
              "2012 indicator model are shown for comparison: that model was trained on 2012 "
              "data and does not recognise modern phishing.")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_ROWS = 5000


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service.load()
        app.state.url_service.load()
        yield

    app = FastAPI(
        title="Phishing Website Detection API",
        description="Calibrated phishing predictions with SHAP explanations, from the 30 "
                    "indicators of the UCI Phishing Websites dataset.",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = ModelService(settings)
    app.state.prediction_log = PredictionLogger(settings.monitoring_dir)
    app.state.url_extractor = UrlFeatureExtractor(LiveNetwork())
    app.state.url_service = UrlModelService(settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
    templates = Jinja2Templates(directory=str(REPO_ROOT / "templates"))

    # ------------------------------------------------------------ error handling
    @app.exception_handler(DataValidationError)
    async def _validation_error(_: Request, exc: DataValidationError):
        return JSONResponse(status_code=422, content={
            "detail": "Input does not match the expected schema.",
            "issues": [i.as_dict() for i in exc.report.issues],
        })

    @app.exception_handler(ModelNotAvailable)
    async def _no_model(_: Request, exc: ModelNotAvailable):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(UrlModelNotAvailable)
    async def _no_url_model(_: Request, exc: UrlModelNotAvailable):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    def service() -> ModelService:
        return app.state.service

    def _predict(df: pd.DataFrame, explain: bool, channel: str) -> list[dict[str, Any]]:
        svc = service()
        results = svc.predict(df, explain=explain)
        app.state.prediction_log.log(svc.validate(df), results, channel)
        return results

    # ------------------------------------------------------------ public endpoints
    @app.get("/", include_in_schema=False)
    async def index():
        return RedirectResponse(url="/docs")

    @app.get("/health", tags=["status"])
    async def health():
        """Liveness: the process is up. `model_loaded` says whether predictions work."""
        svc = service()
        return {"status": "ok", "model_loaded": svc.is_ready, "model_version": svc.version}

    @app.get("/ready", tags=["status"])
    async def ready():
        """Readiness: 200 only when a model is loaded (used by the Docker health check)."""
        svc = service()
        if not svc.is_ready:
            raise HTTPException(503, "No model loaded")
        return {"status": "ready", "model_version": svc.version}

    @app.get("/model/info", tags=["model"])
    async def model_info():
        return service().info()

    @app.get("/model/schema", tags=["model"])
    async def model_schema():
        """The 30 indicators, their allowed codes, groups and descriptions."""
        schema = service().schema
        return {
            "features": [{"name": f, "allowed_values": list(schema.allowed_values[f]),
                          "description": FEATURE_DESCRIPTIONS[f]} for f in schema.feature_columns],
            "groups": FEATURE_GROUPS,
            "codes": {"-1": "phishing indicator", "0": "suspicious", "1": "legitimate indicator"},
            "labels": {"1": "phishing", "0": "legitimate"},
        }

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
    async def predict(features: WebsiteFeatures,  # type: ignore[valid-type]
                      explain: bool = Query(True, description="Include SHAP explanation")):
        df = pd.DataFrame([features.model_dump()])
        return _predict(df, explain, "api_single")[0]

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
    async def predict_batch(request: BatchRequest,
                            explain: bool = Query(False, description="Include SHAP explanations")):
        df = pd.DataFrame([r.model_dump() for r in request.records])
        results = _predict(df, explain, "api_batch")
        return {"model_version": results[0]["model_version"], "count": len(results),
                "phishing_count": sum(r["is_phishing"] for r in results),
                "predictions": results}

    @app.post("/predict/file", tags=["prediction"])
    async def predict_file(request: Request, file: UploadFile = File(...),
                           format: str = Query("html", pattern="^(html|json)$")):
        """Upload a CSV with the 30 indicator columns (a `Result` column is ignored).
        Returns an HTML table (as in the original app) or JSON."""
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File larger than {MAX_UPLOAD_BYTES // 1024} KB")
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(400, f"Could not read CSV: {exc}") from exc
        if len(df) > MAX_UPLOAD_ROWS:
            raise HTTPException(413, f"At most {MAX_UPLOAD_ROWS} rows per file")
        results = _predict(df, explain=False, channel="api_file")
        if format == "json":
            return {"model_version": results[0]["model_version"], "count": len(results),
                    "predictions": results}
        table = df.copy()
        table["prediction"] = [r["prediction"] for r in results]
        table["phishing_probability"] = [r["phishing_probability"] for r in results]
        return templates.TemplateResponse(request, "table.html", {
            "table": table.to_html(classes="table", index=False),
            "model_version": results[0]["model_version"],
        })

    @app.get("/model/url/info", tags=["model"])
    async def url_model_info():
        return app.state.url_service.info()

    @app.post("/predict/url", tags=["prediction"])
    def predict_url(request: UrlRequest):
        """Judge a URL.

        `verdict` comes from the URL model (`url_model`): the site is trusted if it is a
        well-known site on the Tranco allowlist, otherwise the model scores the site name.
        The model was trained on recent labelled URLs and tested on sites it never saw.

        For comparison, the page is also fetched (public http/https addresses only) and the
        30 indicators of the 2012 dataset are measured (`page_analysis`) and scored by the
        indicator model (`indicator_model`). That model does not recognise modern phishing,
        so it never decides the verdict. If the host does not resolve (the site may be
        offline), only the URL model result is returned.

        Results are not written to the prediction log.
        """
        try:
            url_result = app.state.url_service.predict(request.url)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        page, page_error, indicator = None, None, None
        try:
            analysis = app.state.url_extractor.analyse(request.url)
            page = analysis.as_dict()
            if service().is_ready:
                indicator = service().predict_partial(analysis.features)
        except HostNotFoundError as exc:
            page_error = str(exc)
        except UnsafeURLError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"url": url_result["url"], "verdict": url_result["verdict"], "url_model": url_result,
                "page_analysis": page, "page_analysis_error": page_error,
                "indicator_model": indicator, "notice": URL_NOTICE}

    # ------------------------------------------------------------ monitoring (read-only)
    @app.get("/monitoring/predictions/summary", tags=["monitoring"])
    async def predictions_summary():
        return app.state.prediction_log.summary()

    @app.get("/monitoring/drift/latest", tags=["monitoring"])
    async def latest_drift():
        path = settings.monitoring_dir / "drift_report_latest.json"
        if not path.exists():
            raise HTTPException(404, "No drift report yet")
        report = json.loads(path.read_text(encoding="utf-8"))
        return {k: report[k] for k in ("generated_at", "current_label", "current_rows", "reliable",
                                       "summary", "alerts")}

    # ------------------------------------------------------------ administration (protected)
    def require_admin(x_api_key: str | None = Header(default=None)) -> None:
        expected = settings.admin_api_key
        if not expected:
            raise HTTPException(503, "Administration is disabled: set the ADMIN_API_KEY "
                                     "environment variable on the API server.")
        if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
            raise HTTPException(401, "Missing or invalid X-API-Key header",
                                headers={"WWW-Authenticate": "API-Key"})

    admin = [Depends(require_admin)]
    app.state.retrain_job = {"state": "idle"}
    retrain_lock = threading.Lock()

    def _retrain_worker(new_df: pd.DataFrame | None) -> None:
        from networksecurity.pipeline.retrain import run_retraining

        job = app.state.retrain_job
        try:
            result, stats = run_retraining(settings, new_data=new_df)
            if result.promoted:
                service().load()
            job.update(state="succeeded", finished_at=_now(), new_data=stats,
                       candidate_version=result.version, model=result.selected_model,
                       promoted=result.promoted, gate=result.gate,
                       test_metrics={k: result.test_metrics[k] for k in
                                     ("f1", "recall", "precision", "roc_auc", "false_positive_rate")})
        except Exception as exc:  # reported through the status endpoint
            logger.exception("Retraining failed")
            job.update(state="failed", finished_at=_now(), error=str(exc))
        finally:
            retrain_lock.release()

    @app.post("/admin/retrain", tags=["administration"], status_code=202, dependencies=admin)
    async def retrain(file: UploadFile | None = File(default=None,
                                                     description="Optional CSV of NEW labelled "
                                                                 "websites (30 features + Result)")):
        """Start a controlled retraining run in the background. The new model is promoted
        only if it passes the acceptance gate (including the comparison with the champion)."""
        new_df = None
        if file is not None:
            content = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "File too large")
            new_df = pd.read_csv(io.BytesIO(content))
            from networksecurity.components.data_validation import validate_dataframe

            validate_dataframe(new_df, service().schema).raise_if_invalid()
        if not retrain_lock.acquire(blocking=False):
            raise HTTPException(409, "A retraining run is already in progress")
        app.state.retrain_job = {"state": "running", "started_at": _now(),
                                 "with_new_data": new_df is not None}
        threading.Thread(target=_retrain_worker, args=(new_df,), daemon=True).start()
        return {"detail": "Retraining started", "status_url": "/admin/retrain/status"}

    @app.get("/admin/retrain/status", tags=["administration"], dependencies=admin)
    async def retrain_status():
        return app.state.retrain_job

    @app.post("/admin/promote/{version}", tags=["administration"], dependencies=admin)
    async def promote(version: str):
        """Promote an APPROVED version (or roll back to a retired former champion)."""
        try:
            service().store.promote(version, reason="manual promotion via API")
        except PromotionError as exc:
            raise HTTPException(409, str(exc)) from exc
        service().load()
        return {"detail": f"{version} is now the champion", "model_version": service().version}

    @app.post("/admin/reload", tags=["administration"], dependencies=admin)
    async def reload_model():
        loaded = service().load()
        return {"model_loaded": loaded, "model_version": service().version}

    @app.post("/admin/drift-check", tags=["administration"], dependencies=admin)
    async def drift_check(limit: int | None = Query(None, ge=1)):
        """Compare logged prediction inputs with the champion's training data."""
        from networksecurity.monitoring.run_drift import run as run_drift

        try:
            report = run_drift(settings, limit=limit)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {k: report[k] for k in ("generated_at", "current_label", "current_rows", "reliable",
                                       "summary", "alerts")}

    return app


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"), port=int(os.getenv("API_PORT", "8000")))
