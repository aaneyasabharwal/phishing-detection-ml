# System architecture

Diagrams are written in Mermaid and render on GitHub.

## 1. Overall system

```mermaid
flowchart LR
    subgraph Offline["Offline: training"]
        CSV[("Network_Data/<br/>phisingData.csv")]
        MONGO[("MongoDB<br/>(optional)")]
        TP["Training pipeline<br/>python main.py"]
        CSV --> TP
        MONGO -. DATA_SOURCE=mongo .-> TP
    end

    subgraph Store["Model management"]
        MS[("Model store<br/>versions + registry.json")]
        ML[("MLflow<br/>runs + model registry")]
        REP[("reports/<br/>metrics, figures, SHAP")]
    end

    subgraph Online["Online: serving"]
        API["FastAPI<br/>app.py :8000"]
        DASH["Streamlit dashboard<br/>:8501"]
        LOG[("Prediction log<br/>monitoring/predictions.jsonl")]
        DRIFT["Drift monitor<br/>PSI + chi-square"]
    end

    USER(("Analyst")) --> DASH
    CLIENT(("API client")) --> API
    TP --> MS & ML & REP
    MS -->|champion| API
    DASH -->|HTTP| API
    DASH --> REP & ML & MS
    API --> LOG --> DRIFT
    MS -->|reference profile| DRIFT
    ADMIN(("Administrator<br/>X-API-Key")) -->|retrain / promote| API
    API -->|controlled retraining| TP
```

## 2. Data processing pipeline (M1)

```mermaid
flowchart TD
    A["Load raw data<br/>11,055 rows x 31"] --> B{"Schema validation<br/>columns, codes, labels"}
    B -- invalid --> X["Stop: DataValidationError<br/>lists every issue"]
    B -- valid --> C["Profile<br/>duplicates, conflicts, balance"]
    C --> D["Remove exact duplicates<br/>-5,206 rows -> 5,849"]
    D --> E["Remove conflicting vectors<br/>64 vectors / 128 rows -> 5,721"]
    E --> F["Encode label<br/>phishing = 1, legitimate = 0"]
    F --> G["Stratified split, seed 42"]
    G --> TR["Train 3,432 (60%)<br/>tuning + selection"]
    G --> VA["Validation 1,144 (20%)<br/>calibration + threshold"]
    G --> TE["Test 1,145 (20%)<br/>final evaluation only"]
    TR & VA & TE --> L{"Leakage check<br/>no shared feature vector"}
    TR --> REF["Reference profile<br/>for drift monitoring"]
```

## 3. Model training pipeline (M2, M3)

```mermaid
flowchart TD
    TR["Training split"] --> CV["Stratified 5-fold GridSearchCV<br/>per candidate"]
    subgraph Candidates
        LR["Logistic Regression<br/>one-hot ternary features"]
        DT["Decision Tree"]
        RF["Random Forest"]
        GB["Gradient Boosting"]
        AB["AdaBoost"]
        DU["Dummy baseline"]
    end
    CV --- Candidates
    CV --> SEL["Select highest mean CV F1<br/>(tie-breaker ROC-AUC)"]
    SEL --> CAL["Sigmoid calibration<br/>fitted on validation split"]
    CAL --> EVAL["Single evaluation on test split<br/>acc, P, R, F1, ROC-AUC, PR-AUC,<br/>FPR, Brier, confusion matrix"]
    SEL --> SHAP["SHAP explainer<br/>for the selected model"]
    EVAL --> GATE{"Acceptance gate"}
    GATE -- pass --> PROMOTE["Promote to champion"]
    GATE -- fail --> REJECT["Keep as rejected<br/>(audit only)"]
    EVAL & SHAP --> BUNDLE["Versioned bundle<br/>model + metadata + SHAP background"]
    BUNDLE --> GATE
```

## 4. Deployment

```mermaid
flowchart LR
    subgraph GitHub
        PUSH["git push"] --> CI["CI workflow<br/>ruff, unit, integration,<br/>API + dashboard tests,<br/>wheel build"]
        CI --> DOCKERJOB["Docker job<br/>build, train quick model,<br/>run API, smoke test, health"]
        MANUAL["Run workflow (manual)"] --> AWS["deploy-aws.yml<br/>ECR push + EC2 run"]
    end
    subgraph Host["Docker host (docker compose)"]
        IMG["phishing-detection-ml image<br/>python:3.11-slim, non-root"]
        IMG --> APIC["api :8000"]
        IMG --> DASHC["dashboard :8501"]
        IMG -. jobs profile .-> TRAINER["trainer / drift-check"]
        VOL[("./docker-data volume<br/>models, MLflow DB, reports, logs")]
        APIC & DASHC & TRAINER --- VOL
    end
```

## 5. MLOps life cycle (M6)

```mermaid
stateDiagram-v2
    [*] --> candidate: training run registers a version
    candidate --> approved: passes acceptance gate
    candidate --> rejected: fails any check
    approved --> champion: promote (automatic after training, or admin)
    champion --> retired: a newer approved version is promoted
    retired --> champion: rollback by administrator
    rejected --> [*]: kept for audit, never served

    note right of champion
        Served by the API.
        Inputs logged -> drift monitoring.
        Drift alert -> administrator decides
        whether to retrain (never automatic).
    end note
```

Acceptance gate checks (from `config/params.yaml`): test F1 >= 0.90, recall >= 0.90,
ROC-AUC >= 0.95, false-positive rate <= 0.10, |CV F1 - test F1| <= 0.05 and, when a
champion exists, candidate F1 >= champion F1 - 0.005 on the same test split.

## Module map

| Layer | Module | Responsibility |
|---|---|---|
| Config | `networksecurity/config.py`, `config/params.yaml`, `data_schema/schema.yaml` | Paths, settings, hyperparameters, thresholds, schema |
| Data | `components/data_ingestion.py` | CSV (default) or MongoDB |
| | `components/data_validation.py` | Schema, label encoding, validation report |
| | `components/data_quality.py` | Profile, duplicates, conflicting labels |
| | `components/data_split.py` | Stratified split, leakage check |
| | `components/data_transformation.py` | ColumnTransformer preprocessors |
| ML | `components/model_trainer.py` | Candidates, GridSearchCV, selection |
| | `components/model_evaluation.py` | Metrics, curves, figures |
| | `components/explainability.py` | SHAP global and local explanations |
| Pipelines | `pipeline/data_pipeline.py`, `training_pipeline.py`, `retrain.py` | Orchestration |
| MLOps | `registry/model_store.py`, `registry/tracking.py` | Versions, gate, promotion, MLflow |
| | `monitoring/drift.py`, `prediction_log.py`, `run_drift.py` | Drift, prediction log, drift job |
| Serving | `serving/model_service.py`, `serving/schemas.py`, `app.py` | API |
| UI | `dashboard/` | Streamlit dashboard |
