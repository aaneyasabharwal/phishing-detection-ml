# Intelligent Phishing Website Detection Using Machine Learning and MLOps

Classifies a website as **phishing** or **legitimate** from 30 security indicators, explains
every decision with SHAP, and runs on an MLOps pipeline: versioned models behind an
acceptance gate, MLflow tracking, drift monitoring and controlled retraining, served by a
FastAPI service and a Streamlit dashboard, packaged with Docker and tested in CI.

![Dashboard home](docs/screenshots/01_home.jpg)

## Results (untouched test split, 1,145 unique websites)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | False-positive rate |
|---|---|---|---|---|---|---|---|
| Random Forest, calibrated | 0.9624 | 0.9692 | 0.9577 | **0.9634** | 0.9947 | 0.9951 | 3.25% |

Phishing is the positive class. The model was **selected by 5-fold cross-validation on the
training split only** (Random Forest CV F1 0.9629 ± 0.0028, Gradient Boosting 0.9616 ± 0.0037,
Logistic Regression 0.9481, AdaBoost 0.9460, Decision Tree 0.9451, no-skill baseline 0.6813),
calibrated on the validation split, and evaluated once on the test split. Full results:
[project report](docs/project_report.md), `reports/`.

## Features

- **Data integrity:** schema validation with actionable errors; removal of 5,206 duplicate rows
  and 64 label-conflicting feature vectors before splitting; stratified 60/20/20 split with a
  hard leakage check.
- **Machine learning:** five algorithms plus a baseline, `GridSearchCV` with stratified 5-fold
  CV, selection on CV F1, sigmoid probability calibration, threshold analysis.
- **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, Brier
  score, confusion matrix, ROC/PR/calibration curves, classification report.
- **Explainable AI:** SHAP global importance, summary plot and per-prediction explanations
  for the selected model.
- **Serving:** FastAPI with typed validation of all 30 indicators; single, batch and CSV
  prediction; Streamlit dashboard with six pages.
- **MLOps:** MLflow runs and model registry, versioned model store with an acceptance gate and
  audit trail, prediction log, PSI/chi-square drift monitoring, administrator-controlled
  retraining, protected admin endpoints.
- **Delivery:** Docker image, docker compose, GitHub Actions CI with a container smoke test,
  optional manual AWS deployment.

> **Two models.** The indicator model above was trained on the 30 indicators of the 2012 UCI
> dataset and does not recognise modern phishing (most phishing sites now have valid HTTPS).
> URLs are therefore judged by a second **URL model** trained on the PhiUSIIL dataset (2024),
> described below.

## URL model (checking a link)

Paste a URL in the dashboard ("Check a URL") or call `POST /predict/url`.

| URL model (logistic regression on the site name), 39,276 unseen sites | Accuracy | Precision | Recall | F1 | ROC-AUC | False-positive rate |
|---|---|---|---|---|---|---|
| Calibrated, threshold 0.40 (chosen on the validation split) | 0.8565 | 0.8463 | 0.6862 | **0.7579** | 0.8918 | 6.07% |

* **Data:** PhiUSIIL Phishing URL dataset (UCI, 2024, CC BY 4.0), 235,795 URLs reduced to
  196,377 unique sites; sites with conflicting labels and hosting platforms removed; each site
  is in exactly one split (`Network_Data/url_dataset/README.md`).
* **Shortcut removed:** every legitimate URL in PhiUSIIL is a bare `https://www.` homepage, so
  the model scores only the site name (registered domain), never the scheme, `www`,
  sub-domains or path. Much higher accuracies reported for this dataset rely on that shortcut.
* **Well-known sites:** the top 10,000 domains of the Tranco ranking (list 947P2) are trusted
  when the link is the bare site, not a shortener and not a redirect; this trusts 0.063% of the
  dataset's phishing URLs.
* **Explanation:** the parts of the name that pushed the score (e.g. `tld=xyz`, `-`, `update`).
* **Comparison:** the page is also fetched (public http/https only, no scripts run) and the 30
  indicators of the 2012 dataset are measured and scored by the indicator model, which does
  not decide the verdict.
* **Limits:** only the site name is judged, so phishing on a compromised or shared-platform
  domain (e.g. a Google Sites page) cannot be separated from real pages there; about 31% of
  phishing sites in the test set were missed.

```powershell
python -m networksecurity.url_model.train          # about 4 minutes; --profile quick for a smoke run
```

## Architecture

```mermaid
flowchart LR
    DATA[("CSV / MongoDB")] --> TRAIN["Training pipeline<br/>validate · clean · split · CV · calibrate · test · SHAP"]
    TRAIN --> STORE[("Model store<br/>+ acceptance gate")] & MLF[("MLflow")] & REP[("reports/")]
    STORE -->|champion| API["FastAPI :8000"]
    DASH["Streamlit :8501"] --> API
    DASH --> REP & MLF
    API --> LOG[("prediction log")] --> DRIFT["drift monitor"]
    ADMIN(("admin + API key")) -->|retrain · promote| API
```

More diagrams (data pipeline, training, deployment, MLOps life cycle):
[docs/architecture.md](docs/architecture.md).

## Technologies

Python 3.11 · pandas · NumPy · scikit-learn · SHAP · MLflow · FastAPI · Pydantic · Streamlit ·
Altair · Matplotlib · pytest · ruff · Docker · GitHub Actions. MongoDB and AWS are optional.

## Repository structure

```
app.py                      FastAPI application
main.py                     training entry point
config/params.yaml          seed, split sizes, grids, thresholds
data_schema/schema.yaml     30 indicators, allowed codes, label mapping
Network_Data/               raw dataset (never modified)
networksecurity/
  config.py                 paths and settings from environment variables
  components/               ingestion, validation, data quality, split, preprocessing,
                            model trainer, evaluation, explainability
  pipeline/                 data_pipeline, training_pipeline, retrain
  registry/                 model_store (versions, gate, promotion), tracking (MLflow)
  monitoring/               drift (PSI, chi-square), prediction_log, run_drift
  serving/                  model_service, request/response schemas
dashboard/                  Streamlit app (Home + 5 pages)
reports/                    metrics, figures, SHAP and data-quality reports
scripts/simulate_drift.py   SIMULATED drift batches for demonstrations
tests/                      unit, integration, API and dashboard tests
docs/                       report, architecture, viva guide, screenshots
Dockerfile, docker-compose.yml, .github/workflows/
```

## Setup (Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

macOS/Linux: `python3.11 -m venv .venv && source .venv/bin/activate`.
`requirements.txt` pins runtime dependencies, `requirements-dev.txt` adds test tools, and
`requirements-lock.txt` records the exact environment used to produce the results.

Configuration is optional: copy `.env.example` to `.env` to change it. Training reads the
local CSV by default; to use MongoDB set `DATA_SOURCE=mongo` and `MONGO_DB_URL`.

## Dataset

UCI Machine Learning Repository, *Phishing Websites*, R. Mohammad and L. McCluskey (2012),
https://doi.org/10.24432/C51W2X, licensed CC BY 4.0. 11,055 websites, 30 indicators coded
−1 (phishing sign), 0 (suspicious), 1 (legitimate sign); label `Result` (−1 phishing,
1 legitimate; encoded here as phishing = 1). Data-quality report: `reports/data_quality.md`.

## Training and evaluation

```powershell
python main.py                                       # full grids, about 2 minutes
python main.py --profile quick                       # tiny grids, for a smoke run
python -m networksecurity.pipeline.data_pipeline     # data-quality report + EDA figures
```

Training writes a new version to `model_store/`, logs to MLflow (`mlflow.db`), refreshes
`reports/`, and promotes the version to champion only if it passes the acceptance gate.

## API

```powershell
uvicorn app:app --port 8000
```

Interactive docs: http://localhost:8000/docs

| Endpoint | Purpose |
|---|---|
| `POST /predict` | One website (30 fields) → label, calibrated probability, SHAP explanation |
| `POST /predict/batch` | Up to 1,000 websites |
| `POST /predict/file` | CSV upload → HTML table or JSON |
| `POST /predict/url` | Check a URL: URL model verdict (allowlist, then site-name model), plus the 2012 page indicators for comparison |
| `GET /model/url/info` | URL model version, metrics and allowlist statistics |
| `GET /model/info`, `GET /model/schema` | Served model and its metrics; indicator definitions |
| `GET /health`, `GET /ready` | Liveness; readiness (503 until a model is loaded) |
| `GET /monitoring/drift/latest`, `GET /monitoring/predictions/summary` | Monitoring |
| `POST /admin/retrain`, `GET /admin/retrain/status`, `POST /admin/promote/{version}`, `POST /admin/reload`, `POST /admin/drift-check` | Admin; need header `X-API-Key` = `ADMIN_API_KEY` |

Example: score the CSV of sample websites:

```powershell
curl.exe -F "file=@valid_data/test.csv" "http://localhost:8000/predict/file?format=json"
```

## Dashboard

```powershell
streamlit run dashboard/Home.py
```

Open http://localhost:8501. Set `API_URL` if the API is not at `http://localhost:8000`.

| Detect | Explainability |
|---|---|
| ![Detect](docs/screenshots/02_detect.jpg) | ![Explainability](docs/screenshots/05_explainability.jpg) |
| **Performance** | **Monitoring (simulated drift demo)** |
| ![Performance](docs/screenshots/04_performance_curves.jpg) | ![Monitoring](docs/screenshots/07_monitoring_simulated.jpg) |

## MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://localhost:5000: experiment `phishing-detection`, registered model
`phishing-detector` (alias `champion` = served version).

## Monitoring and retraining

```powershell
python -m networksecurity.monitoring.run_drift                          # logged API inputs
python scripts/simulate_drift.py                                        # SIMULATED demo batch
python -m networksecurity.monitoring.run_drift --csv monitoring/SIMULATED_drift_batch.csv
python -m networksecurity.pipeline.retrain --new-data new_labelled.csv  # controlled retraining
```

The drift job exits with code 2 when it raises a dataset alert. Retraining never runs
automatically, and a new model replaces the champion only if it passes the acceptance gate.

## Docker

```powershell
docker compose build
docker compose run --rm trainer          # train into ./docker-data
docker compose up -d api dashboard       # API :8000, dashboard :8501
```

Put `ADMIN_API_KEY=...` in a `.env` file next to `docker-compose.yml` to enable admin
endpoints. The image contains no models or secrets; data lives in `./docker-data`.

## Testing

```powershell
pytest                       # whole suite
pytest -m unit               # fast component tests
pytest -m integration        # training, MLflow, SHAP, retraining
pytest -m "api or dashboard"
ruff check .
```

CI (`.github/workflows/ci.yml`) runs the same stages on every push, builds the wheel, and
builds and smoke-tests the Docker image. AWS deployment (`deploy-aws.yml`) is manual only.

## Documentation

- [Project report](docs/project_report.md): methodology, results, limitations, references
- [Architecture](docs/architecture.md): diagrams and module map
- [Viva guide](docs/viva_guide.md): explanations and 48 questions with answers
- [Changelog](CHANGELOG.md)
