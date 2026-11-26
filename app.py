"""FastAPI prediction service for phishing website detection.

Start:  uvicorn app:app --host 0.0.0.0 --port 8000      (or: python app.py)
Docs:   http://localhost:8000/docs

The model takes the 30 phishing indicators of the UCI dataset (codes -1/0/1), not a
raw URL: several indicators need WHOIS, traffic-rank or HTML analysis that a URL
string alone does not provide.
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import RedirectResponse

from networksecurity.components.data_validation import DataValidationError
from networksecurity.config import REPO_ROOT, Settings
from networksecurity.logging.logger import get_logger
from networksecurity.monitoring.prediction_log import PredictionLogger
from networksecurity.serving.model_service import ModelNotAvailable, ModelService
from networksecurity.serving.schemas import (
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    BatchRequest,
    BatchResponse,
    PredictionResponse,
    WebsiteFeatures,
)

logger = get_logger("api")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_ROWS = 5000


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service.load()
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

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"), port=int(os.getenv("API_PORT", "8000")))
