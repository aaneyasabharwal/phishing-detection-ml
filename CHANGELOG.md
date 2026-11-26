# Changelog

All work happens on the `feature/mlops-upgrade` branch. Each milestone is one local commit.

## M4: Prediction API and interactive dashboard

- `app.py` (FastAPI, kept and rebuilt around an app factory):
  `GET /health`, `GET /ready` (503 until a model is loaded), `GET /model/info`,
  `GET /model/schema`, `POST /predict` (one website, with SHAP explanation),
  `POST /predict/batch` (up to 1,000), `POST /predict/file` (CSV upload; HTML table as in
  the original app, or JSON). The original `GET /` redirect to `/docs` is kept.
- `serving/schemas.py`: request models generated from the schema; every indicator is a
  `Literal` of its allowed codes and extra fields are forbidden, so invalid input gets a
  422 with the exact field. CSV uploads get every problem listed (missing, unexpected
  and invalid columns).
- `serving/model_service.py`: loads the champion once; checks the model's feature list
  against the schema; the same validated, ordered features as in training.
- `monitoring/prediction_log.py`: JSON Lines log of each prediction (time, random request
  id, model version, the 30 codes, prediction, probability). No IPs, URLs or personal data.
- CORS restricted to the dashboard origins (configurable with `CORS_ORIGINS`).
- MongoDB no longer touched by the API (it was connected at import but never used).
- `dashboard/` (Streamlit, dark navy theme): Home, Detect (30-indicator form with dataset
  examples, calibrated probability, SHAP reasons, batch CSV), Performance, Explainability,
  Monitoring (drift checks on logged predictions, uploads or clearly labelled simulated
  data) and Experiments (model versions, gate results, audit trail, MLflow runs and
  registry). Chart colours use a palette validated for colour-vision deficiency.
- Training now also writes the data-quality report, the per-version drift reference
  profile and per-row SHAP values for the interactive summary chart.
- Tests: 18 API tests (validation, exact agreement with the saved model, logging, CORS)
  and 6 headless dashboard tests (Streamlit AppTest, including an end-to-end prediction).

## M2 + M3: Model experimentation, evaluation and explainable AI

Committed together because global SHAP explanations are produced inside the training
pipeline, so the two were built and tested as one unit.

**M2: machine learning**
- `components/model_trainer.py`: Logistic Regression, Decision Tree, Random Forest,
  Gradient Boosting and AdaBoost, plus a `DummyClassifier` no-skill baseline. Each is
  tuned with stratified 5-fold `GridSearchCV` on the **training split only**, scored
  on accuracy, precision, recall, F1, ROC-AUC, PR-AUC and false-positive rate, with
  train scores recorded (overfitting gap), search time and inference time.
- Selection: highest mean CV F1 for phishing (tie-breaker ROC-AUC). The validation and
  test splits are never used for selection (enforced by a test that spies on every fit).
- XGBoost not added: scikit-learn's Gradient Boosting already represents boosted trees,
  and on 3,432 training rows of -1/0/1 codes another boosting library would add a
  dependency without a distinct idea to compare.
- Probability calibration: sigmoid (Platt) scaling fitted on the validation split, so the
  probability shown to users is calibrated (Brier score reported before/after).
- `components/model_evaluation.py`: metrics, confusion matrix, classification report,
  ROC/PR/calibration curves, threshold analysis and figures.
- `registry/model_store.py`: versioned model bundles (calibrated model + selected
  pipeline + SHAP background + metadata: data hashes, git commit, library versions,
  metrics), an acceptance gate (absolute thresholds, CV-vs-test gap, comparison with the
  current champion on the same test split) and controlled promotion with an audit log.
- `registry/tracking.py`: MLflow (SQLite backend): parent run + nested run per candidate,
  model logged with signature, registered as `phishing-detector`, version tags for
  approval status, `champion` alias.
- `pipeline/training_pipeline.py` + `main.py`: the end-to-end training command.
- `sqlalchemy==2.0.36` pinned (MLflow 2.17 is incompatible with SQLAlchemy 2.1).
- `r2_score`-based selection on the test set (original code) removed.

**M3: explainable AI**
- `components/explainability.py`: SHAP for the selected model (TreeExplainer for
  tree models, LinearExplainer for logistic regression with one-hot columns summed back
  to the original feature, permutation explainer for AdaBoost). Global importance,
  summary (beeswarm) plot, per-prediction explanations with top phishing and legitimate
  factors. Tests check SHAP additivity (base value + contributions = model output) for
  every model family.

## M1: Data engineering, data integrity and leakage prevention

**Why:** the original pipeline split 11,055 rows of which 5,206 were exact duplicates, so
about 65% of test rows also appeared in training. Labels were encoded so that
"legitimate" was the positive class, and validation never actually ran.

- `data_schema/schema.yaml`: target mapping (raw -1 phishing / 1 legitimate) and the
  allowed codes for each of the 30 features.
- `config/params.yaml`: single place for seed, split sizes, grids, thresholds.
- `networksecurity/config.py`: paths and settings from environment variables.
- `components/data_validation.py`: `DataSchema`, label encoding (**phishing = 1,
  legitimate = 0** everywhere) and `validate_dataframe`, which reports missing and
  unexpected columns, missing, non-numeric and non-integer values, invalid codes and
  invalid labels, with example row numbers.
- `components/data_quality.py`: dataset profile; removes exact duplicates, then removes
  the 64 feature vectors that carry both labels (128 rows), giving 5,721 unique rows.
- `components/data_split.py`: stratified 60/20/20 train/validation/test split with a
  fixed seed, plus a check that fails if any feature vector is in two partitions.
- `components/data_transformation.py`: `ColumnTransformer` preprocessors ("ordinal"
  for trees, "onehot" for logistic regression). The KNN imputer is removed (the
  dataset has no missing values, and validation rejects them).
- `monitoring/drift.py`: PSI + chi-square drift detection with configurable thresholds,
  replacing the KS test on train vs test.
- `pipeline/data_pipeline.py`: writes `reports/data_quality.{json,md}` and EDA figures.
- Removed obsolete modules: `entity/`, `utils/ml_utils/`, the empty `batch_prediction.py`,
  and `scripts/run_baseline.py`. The baseline numbers it produced are kept in
  `reports/baseline_before.json` (the script is in the M0 commit `1a6b6b8`).
- Intermediate state: the training entry point (`main.py`, `/train`) is rebuilt in M2.

## M0: Foundation and reproducibility (`1a6b6b8`)

Python 3.11 environment, pinned dependencies, CSV default with optional MongoDB,
CI without AWS, manual-only AWS deployment, 49 tests, seeded baseline.
