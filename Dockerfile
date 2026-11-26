# One image for the API, the dashboard and the training/monitoring jobs.
# Models, MLflow data, reports and logs live in a mounted volume (/app/data), never in the image.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_STORE_DIR=/app/data/model_store \
    REPORTS_DIR=/app/data/reports \
    MONITORING_DIR=/app/data/monitoring \
    ARTIFACTS_DIR=/app/data/Artifacts \
    LOG_DIR=/app/data/logs \
    MLFLOW_TRACKING_URI=sqlite:////app/data/mlflow.db \
    API_PORT=8000

WORKDIR /app

# Dependencies first, so code changes do not invalidate this layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY networksecurity ./networksecurity
COPY dashboard ./dashboard
COPY templates ./templates
COPY config ./config
COPY data_schema ./data_schema
COPY Network_Data ./Network_Data
COPY valid_data ./valid_data
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY app.py main.py setup.py ./

# Run as an unprivileged user. MLflow's SQLite store creates ./mlruns (the default
# experiment's artifact root) on start-up, so that folder must be writable too.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data /app/mlruns \
    && chown -R appuser:appuser /app/data /app/mlruns
USER appuser

EXPOSE 8000 8501

# Liveness check of the API (the dashboard service overrides this in docker-compose.yml).
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"API_PORT\",\"8000\")}/health', timeout=4)" || exit 1

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${API_PORT}"]
