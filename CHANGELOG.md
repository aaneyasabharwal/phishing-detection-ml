# Changelog

All work happens on feature branches. Each milestone is one local commit.

## URL model trained on modern data

- The first URL mode fed live-measured indicators to the 2012 model, which rated modern
  phishing sites legitimate (valid HTTPS and no '-' are strong "legitimate" signals in 2012).
- `networksecurity/url_model/`: a second model trained on the PhiUSIIL dataset (2024). It scores
  the site name only, because every legitimate PhiUSIIL URL is a bare `https://www.` homepage.
  196,377 unique sites; conflicting sites and hosting platforms removed; 60/20/20 split of
  unique sites; Naive Bayes and logistic regression tuned with 5-fold CV; Platt calibration and
  threshold (0.40) chosen on the validation split. Test: F1 0.7579, precision 0.8463, recall
  0.6862, ROC-AUC 0.8918, FPR 6.07%. Versioned in `model_store/url` behind its own gate; MLflow
  experiment `phishing-url-model`; reports in `reports/url_model/`.
- Tranco top-10,000 allowlist (list 947P2) for bare well-known domains, excluding shorteners
  and redirect links (trusts 0.063% of phishing URLs).
- `POST /predict/url` now takes its verdict from the URL model and still works for offline
  sites; the 2012 indicators are kept for comparison. New `GET /model/url/info`.
- Fixed: `javascript:` and other non-web schemes are rejected instead of being read as hosts.
- 195 tests in total.

## URL analysis (experimental)

- `networksecurity/url_analysis/`: computes the 30 indicators from a live URL (page HTML,
  DNS, TLS certificate, RDAP registration data) with the published rules; each indicator is
  reported as measured, adapted (with the reason) or unavailable.
- `ModelService.predict_partial`: fills unavailable indicators with their most common
  training value and scores every combination of their possible values; the verdict is
  "uncertain" when the probability range crosses the threshold.
- `POST /predict/url` and a "Check a URL (experimental)" tab on the Detect page.
- Safety: only http/https on public addresses (checked again after every redirect),
  2 MB / 10 s limits, no script execution; URL results are not written to the prediction log.
- New dependency `tldextract` (offline Public Suffix List). 37 new tests (no network access).

## M7: Documentation, verification and final fixes

- `docs/project_report.md`: academic report (21 sections) using only results produced by
  this code; `docs/architecture.md`: five Mermaid diagrams and a module map;
  `docs/viva_guide.md`: explanations and 48 questions with answers; `docs/screenshots/`:
  nine screenshots of the running dashboard and API; README rewritten.
- Fixed during final verification:
  - MLflow runs were logged to the "Default" experiment because the configured
    experiment was created but never selected (`tracking.setup_mlflow` now calls
    `mlflow.set_experiment`); a test now checks the experiment name.
  - The Experiments page did not show the `champion` alias (`search_model_versions`
    does not return aliases in MLflow 2.x).
  - A feature description containing HTML tags rendered incorrectly; chart ordering, axis
    padding and label clipping on the Performance and Monitoring pages.
- Final full training run from a clean state (identical metrics to the earlier runs).
- `requirements-lock.txt` regenerated for the final environment; `docker-data/` ignored.

## M5 + M6: Deployment, CI/CD and MLOps operations

Committed together because the Docker smoke test in CI exercises the M6 admin and
monitoring endpoints.

**M5: deployment and CI/CD**
- `Dockerfile`: `python:3.11-slim-bookworm`, pinned requirements, non-root user, API on
  port 8000 (the original image ran port 8000 but was published as 8080), health check,
  data (models, MLflow DB, reports, logs) in a mounted `/app/data` volume, not in the
  image. No AWS CLI and no secrets in the image.
- `.dockerignore`: keeps `.env`, `.venv`, `.git`, models and runtime data out.
- `docker-compose.yml`: `api` and `dashboard` services sharing `./docker-data`; `trainer`
  and `drift-check` one-off jobs.
- `.github/workflows/ci.yml`: ruff, unit, integration, and API/dashboard tests as
  separate steps, package (wheel) build, then a Docker job that builds the image, trains a
  quick model inside it, starts the API container, sends a real prediction, checks that
  admin endpoints reject requests without a key, and waits for the container to report
  healthy. GitHub-hosted runners only; no secrets.
- `.github/workflows/deploy-aws.yml`: still manual-only; current action versions,
  `$GITHUB_OUTPUT` instead of the removed `set-output`, correct port mapping (8080 to 8000),
  image tagged by commit, AWS keys no longer passed into the running container.
- Tests are grouped by stage (`unit`, `integration`, `api`, `dashboard` markers); a test
  fails if a new test file is not assigned to a stage.

**M6: MLOps operations**
- `pipeline/retrain.py`: controlled retraining, started only by an administrator (CLI or
  API). Optional new labelled data is validated and added to the training split only;
  rows that overlap the validation/test splits or contradict existing labels are dropped.
  The candidate is compared with the champion on the same fixed test split; it is
  promoted only if it passes every acceptance check.
- `app.py` admin endpoints (header `X-API-Key`, compared in constant time; disabled with
  503 unless `ADMIN_API_KEY` is set): `POST /admin/retrain` (background job, optional CSV
  of new labelled data), `GET /admin/retrain/status`, `POST /admin/promote/{version}`
  (approved or retired versions only), `POST /admin/reload`, `POST /admin/drift-check`.
  Read-only monitoring: `GET /monitoring/drift/latest`, `GET /monitoring/predictions/summary`.
  The old unauthenticated `GET /train` that overwrote the model is removed.
- `monitoring/run_drift.py`: drift job for logged predictions or a CSV (exit code 2 on drift),
  for cron or `docker compose run drift-check`.
- `scripts/simulate_drift.py`: creates a batch named `SIMULATED_...` for demonstrations.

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
