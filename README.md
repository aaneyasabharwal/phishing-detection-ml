# Network Security: Phishing Website Detection

A machine learning project that classifies websites as **phishing** or **legitimate** from 30 URL and page features (for example `having_IP_Address`, `SSLfinal_State`, `URL_Length`, `HTTPS_token`).

## What it does

The project is a full ML pipeline, from data ingestion to a deployed prediction API:

1. **Data ingestion**: reads the phishing dataset from MongoDB and splits it into train and test sets.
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
final_model/    trained model and preprocessor used by the API
app.py          FastAPI app
main.py         runs the training pipeline from the command line
push_data.py    loads the CSV into MongoDB
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `MONGO_DB_URL` to your own MongoDB connection string.

## Usage

```bash
python push_data.py   # load Network_Data/phisingData.csv into MongoDB (first time only)
python main.py        # run the training pipeline
python app.py         # start the API at http://localhost:8000/docs
```

Upload `valid_data/test.csv` to `/predict` to see predictions as a table.

Experiment runs are stored in `./mlruns`. View them with `mlflow ui`.

## Deployment (optional)

The `Dockerfile` and `.github/workflows/main.yml` build a Docker image and deploy it to AWS (ECR + EC2). To use them, add these GitHub repository secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_LOGIN_URI`, `ECR_REPOSITORY_NAME`.
