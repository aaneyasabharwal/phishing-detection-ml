# Network Security: Phishing Website Detection

A machine learning project that classifies websites as **phishing** or **legitimate** from 30 URL and page features (for example `having_IP_Address`, `SSLfinal_State`, `URL_Length`, `HTTPS_token`).

## What it does

The project is a full ML pipeline, from data ingestion to a deployed prediction API:

1. **Data ingestion**: reads the phishing dataset from the local CSV (or optionally MongoDB) and splits it into train and test sets.
2. **Data validation**: checks the columns against `data_schema/schema.yaml` and writes a data drift report.
3. **Data transformation**: fills missing values with a KNN imputer and saves the preprocessor.
4. **Model training**: compares Random Forest, Decision Tree, Gradient Boosting, Logistic Regression and AdaBoost with hyperparameter search, then keeps the best model.
5. **Evaluation and tracking**: logs F1, precision and recall to MLflow.
6. **Serving**: a FastAPI app with `/train` and `/predict` (CSV upload) endpoints.

## Project structure

```
networksecurity/
  components/   ingestion, validation, transformation, model trainer
  pipeline/     training pipeline that runs every step
  entity/       config and artifact classes
  utils/        helpers for saving/loading objects and metrics
  cloud/        optional S3 sync
data_schema/    expected columns of the dataset
Network_Data/   raw phishing dataset (CSV)
tests/          automated tests (pytest)
scripts/        baseline and utility scripts
reports/        recorded results (baseline_before.json)
final_model/    model + preprocessor used by the API (created by training, not committed)
app.py          FastAPI app
main.py         runs the training pipeline from the command line
push_data.py    loads the CSV into MongoDB
```

## Setup

Requires **Python 3.11**.

```bash
py -3.11 -m venv .venv          # Windows   (macOS/Linux: python3.11 -m venv .venv)
.venv\Scriptsctivate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

`requirements.txt` pins the runtime dependencies and `requirements-dev.txt` adds the test tools. `requirements-lock.txt` records the exact environment used for the baseline.

Configuration is optional. Copy `.env.example` to `.env` to change it. By default training reads the local CSV (`DATA_SOURCE=csv`). To train from MongoDB instead, set `DATA_SOURCE=mongo` and `MONGO_DB_URL`.

## Usage

```bash
python main.py        # run the training pipeline (reads Network_Data/phisingData.csv)
python app.py         # start the API at http://localhost:8000/docs (train first: it serves final_model/)
```

Upload `valid_data/test.csv` to `/predict` to see predictions as a table.

Experiment runs are stored in `./mlruns`. View them with `mlflow ui`.

Optional MongoDB mode: `python push_data.py` loads the CSV into your MongoDB collection once; then train with `DATA_SOURCE=mongo`.

## Tests

```bash
pytest                  # full suite (about 1 minute)
pytest -m "not slow"    # skip the end-to-end training test
ruff check .
```

Tests marked `xfail` document known issues from the project audit. They are expected to fail until the milestone that fixes them, and turn into ordinary passing tests afterwards.

## Baseline

`python scripts/run_baseline.py` runs the original pipeline with a fixed seed and writes `reports/baseline_before.json`. These "before" numbers come from the original methodology (random split before de-duplication, model chosen on the test set) and are kept only for comparison with the improved pipeline.

## Deployment (optional, manual)

The CI workflow (`.github/workflows/ci.yml`) lints and tests every push and needs no secrets.

AWS deployment (`.github/workflows/deploy-aws.yml`) only runs when started by hand from the GitHub Actions tab. It needs these repository secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_LOGIN_URI`, `ECR_REPOSITORY_NAME`, and a self-hosted runner. After training, artifacts are synced to S3 only if `TRAINING_BUCKET_NAME` is set.

## Dataset

UCI Machine Learning Repository, *Phishing Websites* (R. Mohammad, F. Thabtah, L. McCluskey), licensed CC BY 4.0. 11,055 websites, 30 features coded -1 / 0 / 1, label `Result` (1 = legitimate, -1 = phishing).
