# Intelligent Phishing Website Detection Using Machine Learning and MLOps

*Project report. All figures and numbers in this report were produced by the code in this
repository (`python main.py`, seed 42, model version v0001) and can be regenerated.*

---

## 1. Abstract

Phishing websites imitate trusted sites to steal credentials and payment data. This project
builds an end-to-end system that classifies a website as phishing or legitimate from 30
security indicators of the UCI *Phishing Websites* dataset, explains each decision, and
operates the model with MLOps practices. An audit of the starting code found that 47% of the
dataset rows were exact duplicates, that model selection used a regression metric (R²) on the
test set, and that the metrics were computed for the wrong class. After de-duplication,
removal of 64 label-conflicting feature vectors and a leakage-checked 60/20/20 stratified
split, five algorithms were tuned with 5-fold cross-validation on the training split only.
Random Forest was selected (mean CV F1 0.9629 ± 0.0028), calibrated with Platt scaling on the
validation split, and evaluated once on the untouched test split: **accuracy 0.9624,
precision 0.9692, recall 0.9577, F1 0.9634, ROC-AUC 0.9947, PR-AUC 0.9951, false-positive
rate 3.25%**. SHAP explanations identify `SSLfinal_State` and `URL_of_Anchor` as the dominant
indicators. The model is served by a validated FastAPI service and a Streamlit dashboard,
tracked in MLflow, versioned behind an acceptance gate, monitored for data drift with the
Population Stability Index, and retrained only under administrator control.

## 2. Introduction

Phishing remains one of the most common entry points for cyber-attacks. Blocklists react only
after a site has been reported, so classifiers that recognise the *characteristics* of
phishing pages complement them. Machine learning suits this task because no single rule is
decisive: a missing HTTPS certificate, a young domain or links pointing to other domains are
each weak signals that become strong in combination.

A model alone is not a usable system, though. It must be trained without leakage,
evaluated honestly, explained to the people who act on it, deployed reproducibly, and
watched for changes in the data it receives. This project treats all of these as part of
the work.

## 3. Problem statement

Given the 30 indicator values of a website, predict whether it is phishing (positive class)
or legitimate, with:

* a calibrated probability, so that the score can be read as a likelihood;
* an explanation of which indicators drove the decision;
* evaluation that reflects performance on websites the model has never seen;
* a deployment that can be reproduced, monitored and safely updated.

## 4. Objectives

1. Audit the existing code and dataset and fix data-integrity and evaluation flaws.
2. Build a leakage-free data pipeline with schema validation.
3. Compare several algorithms with cross-validated hyperparameter search.
4. Select a model without using the test set; evaluate it once on untouched data.
5. Calibrate probabilities and analyse the decision threshold.
6. Explain global and individual predictions with SHAP.
7. Serve predictions through a validated API and an interactive dashboard.
8. Track experiments, version models and gate promotions.
9. Monitor data drift and support controlled retraining.
10. Package the system with Docker and verify it with CI.

## 5. Literature review / related work

**Dataset and feature engineering.** Mohammad, Thabtah and McCluskey proposed the 30
indicators used here, grouped into address-bar, abnormal-content, HTML/JavaScript and
domain-reputation features, each mapped by a rule to −1 (phishing), 0 (suspicious) or 1
(legitimate) [1–3]. The dataset is published in the UCI Machine Learning Repository [4] and
has become a common benchmark.

**Classification approaches.** The authors of the dataset used rule-based classification and
self-structuring neural networks [2, 3]. Later studies applied tree ensembles and other
learners to engineered website features [5] and URL-based features [6]. Tree ensembles are a
natural fit for categorical rule outputs: Random Forest [7] reduces the variance of
individual trees through bagging and random feature selection, and gradient boosting [8] and
AdaBoost [9] build additive models that correct earlier errors.

**Evaluation pitfalls.** Kaufman et al. describe *leakage* as information in the training
process that would not be available in deployment and that inflates results [10]. Published
results on this dataset typically split all 11,055 rows at random; Section 7 shows that about
half of those rows are exact duplicates, so such figures are not directly comparable with an
evaluation on unique, unseen websites.

**Probability calibration.** Ensemble scores are often poorly calibrated; Platt scaling [11]
and the study by Niculescu-Mizil and Caruana [12] show how to map scores to probabilities.

**Explainability.** SHAP attributes a prediction to features using Shapley values from
cooperative game theory [13]; TreeExplainer computes them exactly and efficiently for tree
ensembles [14].

**MLOps.** Sculley et al. describe the "hidden technical debt" of ML systems, where data
dependencies, configuration and monitoring dominate maintenance cost [15]. MLflow provides
experiment tracking and a model registry [16]. The Population Stability Index, from credit
scoring [17], is a standard measure of distribution shift.

## 6. Dataset description

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, *Phishing Websites* [4], CC BY 4.0 |
| Rows x columns | 11,055 x 31 (30 indicators + `Result`) |
| Feature coding | −1 phishing sign, 0 suspicious, 1 legitimate sign (`Redirect`: 0/1) |
| Three-valued features | 8 (e.g. `SSLfinal_State`, `URL_of_Anchor`, `web_traffic`) |
| Two-valued features | 22 |
| Label coding (raw) | −1 phishing, 1 legitimate. **Encoded in this project as phishing = 1, legitimate = 0.** |
| Missing values | 0 |

The raw label coding was verified from the data: `SSLfinal_State = 1` (trusted certificate)
correlates +0.715 with `Result`, which is only consistent with `Result = 1` meaning legitimate.

**Input scope.** Several indicators require WHOIS records, traffic rankings (Alexa),
Google PageRank or the page's HTML, and the dataset contains only the indicator codes, never
the URLs. The model therefore classifies a website *from its 30 indicators*. An experimental
URL mode (Section 15) computes the indicators from a live URL; because there are no URLs in
the data, that extractor cannot be validated against the training set.

The value frequencies also show that the published rules were not always applied the way
their descriptions suggest: 88% of unique rows have `Prefix_Suffix = −1` ('-' in the domain)
and 43% have `having_IP_Address = −1`, far more than real websites. Indicators computed today
from the written rules may therefore not mean exactly what the model learned.

## 7. Exploratory data analysis

![Class balance before and after cleaning](../reports/figures/eda/class_balance.png)

| Check | Result |
|---|---|
| Exact duplicate rows | **5,206 (47.1%)** |
| Unique rows | 5,849 |
| Feature vectors appearing with both labels | 64 (128 rows) |
| Class balance, raw | phishing 4,898 (44.3%), legitimate 6,157 (55.7%) |
| Class balance, unique rows | phishing 51.6%, legitimate 48.4% |
| Constant features | none |

**Duplicates.** Almost half of the rows are copies. With a random split, the original code
placed about 65% of test rows' exact feature vectors in the training set as well (measured
over 20 random 80/20 splits: 63.5–67.1%).

**Most informative indicators** (Pearson correlation with the phishing label, training split):
`SSLfinal_State` −0.715, `URL_of_Anchor` −0.693, `Prefix_Suffix` −0.349, `web_traffic` −0.346,
`having_Sub_Domain` −0.298. Negative values mean that the "legitimate" code (1) goes with fewer
phishing sites, as expected.

![Phishing rate by code](../reports/figures/eda/phishing_rate_by_code.png)

**Non-linear codes.** For `SSLfinal_State`, the "suspicious" code 0 has a *higher* phishing
rate (99%) than the "phishing" code −1 (89%). The codes are therefore not linearly related to
the label, which motivates one-hot encoding for the linear model (Section 11).

![Indicator correlations](../reports/figures/eda/feature_heatmap.png)

## 8. Proposed methodology

1. **Validate** the raw data against the schema; stop with a full list of problems otherwise.
2. **Clean**: remove exact duplicates, then remove all rows of feature vectors that carry
   both labels (genuinely ambiguous, and a source of contradictory train/test pairs).
3. **Split** the 5,721 clean rows (stratified, seed 42) into train 3,432 / validation 1,144 /
   test 1,145, and verify that no feature vector appears in two partitions.
4. **Tune** each candidate with stratified 5-fold `GridSearchCV` on the training split.
5. **Select** the candidate with the highest mean CV F1 for phishing (tie-breaker ROC-AUC).
6. **Calibrate** the selected model with sigmoid (Platt) scaling on the validation split.
7. **Evaluate once** on the test split.
8. **Explain** with SHAP; **gate**, **version** and **promote**; **serve** and **monitor**.

The original pipeline's results are kept in `reports/baseline_before.json` only as a
"before" reference; they come from the flawed methodology.

## 9. System architecture

See [architecture.md](architecture.md) for the diagrams of the overall system, the data and
training pipelines, deployment and the MLOps life cycle. In short: an offline training
pipeline writes a versioned model bundle, MLflow records and reports; the FastAPI service
loads the approved champion; the dashboard calls the API and reads the reports; prediction
inputs are logged and compared with the training distribution for drift.

## 10. Algorithms used

| Algorithm | Why it was included |
|---|---|
| Logistic Regression | Linear, interpretable reference; tests whether a weighted sum of indicators is enough. |
| Decision Tree | Human-readable rules that mirror the rule-based features; shows the variance of a single tree. |
| Random Forest [7] | Bagging plus feature sub-sampling reduces the variance of trees; robust default for tabular data. |
| Gradient Boosting [8] | Sequential trees that fit the residual errors; often the strongest tabular learner. |
| AdaBoost [9] | Classic boosting by re-weighting misclassified sites; contrasts with gradient boosting. |
| Dummy (class prior) | No-skill baseline, so every score has a reference point; never eligible. |

**Not added.** *XGBoost*: scikit-learn's gradient boosting already represents boosted trees, and
on 3,432 training rows of −1/0/1 codes another library would add a dependency without a new
idea to compare. *SMOTE*: the cleaned classes are 51.6% / 48.4%, so there is no imbalance to
correct, and synthetic interpolation between −1/0/1 codes would create non-existent values.

## 11. Preprocessing

All preprocessing lives inside a scikit-learn `Pipeline`, so in cross-validation each fold's
preprocessor is fitted only on that fold's training part, and the exact fitted pipeline is
reused at inference.

* **Tree models** ("ordinal"): the codes are passed through unchanged. They are ordered
  (phishing < suspicious < legitimate) and trees split on thresholds.
* **Logistic regression** ("onehot"): a `ColumnTransformer` one-hot encodes the 8
  three-valued features and passes the 22 binary features through, so the effect of the
  "suspicious" level is learned freely (see the non-linearity in Section 7).
* **No imputation**: there are no missing values, and validation rejects them at the API.
  The original KNN imputer never changed a value.
* **No scaling**: every column is already in [−1, 1].
* **Validation at inference**: the API's request model lists every indicator with its
  allowed codes; any other value, missing field or extra field returns HTTP 422.

## 12. Model experimentation

Grids (`config/params.yaml`, profile `full`): Logistic Regression 10 configurations (C,
class weight), Decision Tree 80 (depth, min leaf, criterion, class weight), Random Forest 72
(trees, depth, min leaf, max features, class weight), Gradient Boosting 54 (trees, learning
rate, depth, subsample), AdaBoost 12 (estimators, learning rate). Each configuration was
scored on accuracy, precision, recall, F1, ROC-AUC, PR-AUC and false-positive rate; train
scores were kept to measure overfitting. Run time for the whole search: about two minutes on
a 14-core laptop.

**Cross-validation results (training split, 5 folds, mean ± std):**

| Model | F1 | Recall | Precision | FPR | ROC-AUC | PR-AUC | Train F1 | Train−CV gap |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | **0.9629 ± 0.0028** | 0.9583 | 0.9677 | 0.0344 | 0.9929 | 0.9937 | 1.0000 | 0.0371 |
| Gradient Boosting | 0.9616 ± 0.0037 | 0.9594 | 0.9638 | 0.0386 | 0.9941 | 0.9948 | 0.9920 | 0.0305 |
| Logistic Regression | 0.9481 ± 0.0046 | 0.9385 | 0.9581 | 0.0440 | 0.9890 | 0.9905 | 0.9510 | 0.0028 |
| AdaBoost | 0.9460 ± 0.0039 | 0.9346 | 0.9579 | 0.0440 | 0.9889 | 0.9904 | 0.9480 | 0.0020 |
| Decision Tree | 0.9451 ± 0.0076 | 0.9459 | 0.9445 | 0.0597 | 0.9557 | 0.9379 | 0.9871 | 0.0420 |
| Dummy (baseline) | 0.6813 ± 0.0005 | 1.0000 | 0.5166 | 1.0000 | 0.5000 | 0.5166 | 0.6813 | 0.0000 |

Best hyperparameters: Random Forest 200 trees, `max_depth=20`, `max_features=log2`,
`min_samples_leaf=1`; Gradient Boosting 200 trees, learning rate 0.1, depth 4, subsample 0.8;
Logistic Regression C = 1, balanced class weights; AdaBoost 400 stumps, learning rate 1.0;
Decision Tree depth 12, balanced class weights.

![CV comparison](../reports/figures/models/cv_comparison.png)

**Selection.** Random Forest has the highest mean CV F1. Gradient Boosting is within one
standard deviation (0.9616 ± 0.0037) and has a slightly higher CV ROC-AUC, so the two are
practically tied; the pre-registered rule (highest mean CV F1) chose Random Forest. On the
validation split (not used for selection) Gradient Boosting also ranked slightly higher by
ROC-AUC (0.9956 vs 0.9933). This is reported for transparency; changing the choice after
seeing validation results would itself be a form of selection bias.

**Overfitting.** Random Forest fits the training folds perfectly (train F1 1.000) because its
trees are grown deep, but its CV F1 (0.9629) and test F1 (0.9634) agree within 0.001, so it
generalises; the gate's CV-vs-test gap check (≤ 0.05) passed with 0.0005.

## 13. Results and comparison

**Final model: Random Forest, calibrated (sigmoid), threshold 0.5, test split (1,145 websites):**

| Metric | Value |
|---|---|
| Accuracy | 0.9624 |
| Precision (phishing) | 0.9692 |
| Recall (phishing) | 0.9577 |
| F1 (phishing) | 0.9634 |
| ROC-AUC | 0.9947 |
| PR-AUC | 0.9951 |
| False-positive rate | 0.0325 |
| False-negative rate | 0.0423 |
| Specificity | 0.9675 |
| Brier score | 0.0284 |
| Log loss | 0.0999 |

Confusion matrix: 566 true positives, 25 false negatives (phishing missed), 18 false
positives (legitimate flagged), 536 true negatives.

```
              precision    recall  f1-score   support
    phishing     0.9692    0.9577    0.9634       591
  legitimate     0.9554    0.9675    0.9614       554
    accuracy                         0.9624      1145
```

![Confusion matrix](../reports/figures/models/confusion_matrix_test.png)
![ROC curve](../reports/figures/models/roc_test.png)
![Precision-recall curve](../reports/figures/models/pr_test.png)

**Calibration.** Sigmoid scaling lowered the test Brier score from 0.0328 to 0.0284 and the
log loss from 0.1253 to 0.0999, while leaving ranking (ROC-AUC 0.9947) unchanged.

![Calibration](../reports/figures/models/calibration_test.png)

**Threshold.** On the validation split, raising the threshold from 0.5 to 0.6 lowers the
false-positive rate from 3.98% to 2.35% but also recall from 95.4% to 94.4%; lowering it to
0.3 raises recall to 96.6% at an FPR of 6.7%. The threshold is kept at 0.5; the dashboard
shows the trade-off for operators who prefer a different balance.

![Threshold trade-off](../reports/figures/models/threshold_validation.png)

**Comparison with the original pipeline.** The original code reported test F1 0.9696 for the
*legitimate* class on a random split of all 11,055 rows (recomputed for phishing: F1 0.9592,
`reports/baseline_before.json`). Those numbers are not directly comparable: about 65% of
that test set's rows had an identical feature vector in its training set, and its model was
chosen on the test set. The new results are measured on 1,145 unique websites the model has
never seen, with selection done by cross-validation only.

**Reproducibility.** Three independent full training runs gave identical metrics. The live
API, scoring the same 1,145 test websites, reproduced accuracy 0.9624 exactly.

## 14. Explainable AI

The selected Random Forest is explained with SHAP TreeExplainer (exact for trees), in
probability units, on a 500-website sample of the test split.

| Rank | Indicator | Mean \|SHAP\| |
|---|---|---|
| 1 | `SSLfinal_State` | 0.190 |
| 2 | `URL_of_Anchor` | 0.145 |
| 3 | `having_Sub_Domain` | 0.055 |
| 4 | `web_traffic` | 0.050 |
| 5 | `Prefix_Suffix` | 0.047 |
| 6 | `Links_in_tags` | 0.037 |
| 7 | `SFH` | 0.032 |
| 8 | `having_IP_Address` | 0.022 |
| 9 | `Domain_registeration_length` | 0.020 |
| 10 | `Request_URL` | 0.019 |

![SHAP summary](../reports/figures/explainability/shap_summary.png)

The summary plot confirms the expected directions (code −1 pushes towards phishing, code 1
towards legitimate) and the non-linearity found in the EDA: the "suspicious" code of
`SSLfinal_State` pushes as strongly towards phishing as the phishing code. Every API
prediction includes its own SHAP explanation (top phishing and legitimate factors). Tests
check SHAP additivity (base value + contributions = model output) for every model family.
Calibration is applied after the explained model; because it is monotonic, it never changes
the direction of a contribution. SHAP describes what the model learned, not causation.

## 15. Application architecture

* **FastAPI** (`app.py`): `/predict` (one website with calibrated probability and SHAP
  explanation), `/predict/batch` (≤ 1,000), `/predict/file` (CSV upload, HTML or JSON),
  `/model/info`, `/model/schema`, `/health`, `/ready`, monitoring endpoints, and protected
  admin endpoints. Requests are validated by Pydantic models generated from the schema.
* **Streamlit dashboard** (`dashboard/`): Home, Detect, Performance, Explainability,
  Monitoring and Experiments pages in a dark theme; chart colours use a palette validated for
  colour-vision deficiency. Screenshots: `docs/screenshots/`.
* **Prediction log**: time, random request id, model version, the 30 codes, prediction and
  probability. No IP addresses, URLs or other personal data.
* **Experimental URL mode** (`networksecurity/url_analysis/`, `POST /predict/url`, dashboard
  "Check a URL"): fetches the page (text only, at most 2 MB, no scripts run), resolves DNS,
  checks the TLS certificate and reads the domain's RDAP registration record, then applies
  the published rule for each indicator. Every indicator is reported as *measured*,
  *adapted* (the original rule needs something that no longer holds, e.g. certificates older
  than one year or a port scan; the evidence text explains the change) or *unavailable*.
  Five indicators cannot be measured any more (Alexa rank, PageRank, Google index, inbound
  links, PhishTank reports), and page indicators are unavailable if the page cannot be
  fetched. Unavailable indicators are filled with their most common training value for the
  headline probability, and the model is also scored on every combination of their possible
  values; the verdict is *uncertain* when that range crosses the threshold. Only http/https
  URLs on public addresses are fetched (private, loopback and link-local addresses are
  refused, including after redirects), and URL results are not written to the prediction
  log because filled-in values would distort drift monitoring. On live legitimate sites
  (wikipedia.org, github.com, thapar.edu) 23-25 indicators were measured and all three were
  rated legitimate (probability ≤ 2.4% across the range); this is a sanity check, not an
  accuracy estimate.

## 16. MLOps implementation

* **Experiment tracking (MLflow, SQLite backend):** one parent run per training with a nested
  run per candidate (hyperparameters, CV metrics, timings), test/validation metrics, figures,
  the gate decision and the data summary as artifacts; the calibrated model logged with a
  signature and registered as `phishing-detector`; the served version carries the alias
  `champion`.
* **Model versioning:** each training writes `model_store/versions/vNNNN/` with the model
  bundle and metadata (raw and clean data SHA-256, git commit, library versions, grids,
  metrics, gate result) and the drift reference profile.
* **Acceptance gate and promotion:** see [architecture.md](architecture.md#5-mlops-life-cycle-m6).
  Rejected versions can never be promoted; former champions can be restored (rollback).
* **Drift monitoring:** PSI per indicator (warning ≥ 0.10, alert ≥ 0.25) plus a chi-square
  goodness-of-fit test with Bonferroni correction; dataset alert when ≥ 20% of indicators
  are in alert and the batch has ≥ 50 rows. Results on real data: the logged API predictions
  for the 1,145 held-out test websites showed no drift (max PSI 0.0045). A **simulated**
  batch (file named `SIMULATED_...`, 7 indicators forced to −1 for 60% of rows) raised a
  dataset alert (7 indicators in alert, max PSI 1.18).
* **Controlled retraining:** only by an administrator (CLI or `POST /admin/retrain` with
  `X-API-Key`). New labelled data is validated and added to the training split only; the
  candidate is compared with the champion on the same fixed test split. Tests confirm that a
  candidate failing an absolute threshold, or worse than the champion, is rejected and the
  champion is kept.

## 17. Deployment

* **Docker:** `python:3.11-slim-bookworm`, pinned dependencies, non-root user, health check,
  API on port 8000; models and data in a mounted volume, never in the image.
* **docker compose:** `api` and `dashboard` services, plus `trainer` and `drift-check` jobs.
* **CI (GitHub Actions):** ruff; unit, integration, and API/dashboard tests as separate steps;
  wheel build; a Docker job that builds the image, trains a quick model in it, runs the API,
  sends a real prediction, checks that admin endpoints reject requests without a key, and waits
  for the container to report healthy. No secrets needed.
* **AWS:** an optional manual workflow pushes the image to ECR and runs it on an EC2 host.

## 18. Limitations

1. **Input scope:** the model was trained on the 30 engineered indicators. The experimental
   URL mode measures most of them from a live URL, but it cannot be validated against the
   training data (which has no URLs), five indicators can no longer be measured (Alexa
   traffic rank was retired in 2022; Google PageRank is no longer public), and the dataset's
   value frequencies suggest its rules were not always applied as described.
2. **Dataset age and size:** the data dates from the early 2010s, and only 5,721 unique
   websites remain after cleaning. Phishing techniques have changed since (for example, most
   phishing sites now use HTTPS), so performance on today's web is unknown.
3. **Label noise:** 64 identical feature vectors carried both labels and were removed; similar
   noise may remain undetected.
4. **Selection margin:** Random Forest and Gradient Boosting are statistically tied in CV.
5. **Drift detection is unsupervised:** it detects changes in inputs, not a drop in accuracy;
   measuring accuracy in production needs new labelled data.
6. **Retraining comparison** reuses the fixed test split; over many retraining rounds this
   gradually turns it into a selection set. A fresh labelled holdout would be needed in
   long-term use.
7. **Docker was not executed on the development machine** (Docker is not installed there);
   the image build and container smoke test are verified by the CI workflow.

## 19. Future scope

* A validated URL/HTML feature extractor to compute the indicators automatically, with its
  own accuracy evaluation.
* Retraining on recent phishing feeds (e.g. labelled data from current reports) and
  re-validation of feature relevance.
* Statistical comparison of the top two models (e.g. repeated CV with a corrected paired t-test).
* Cost-sensitive threshold selection with explicit costs for missed phishing and false alarms.
* Label-based performance monitoring with delayed feedback.

## 20. Conclusion

The project turned a tutorial pipeline with hidden flaws into a reproducible, tested and
explainable system. The most important improvements were methodological: removing
duplicated and contradictory data before splitting, selecting models by cross-validation
only, evaluating once on unseen data, treating phishing as the positive class and calibrating
probabilities. On 1,145 unique unseen websites the calibrated Random Forest catches 95.8% of
phishing sites while flagging 3.2% of legitimate ones (F1 0.963, ROC-AUC 0.995), explains each
decision with SHAP, and runs behind a validated API, a dashboard, an acceptance gate, drift
monitoring and controlled retraining.

## 21. References

1. R. M. Mohammad, F. Thabtah and L. McCluskey, "An assessment of features related to phishing
   websites using an automated technique," *Proc. Int. Conf. Internet Technology and Secured
   Transactions (ICITST)*, 2012.
2. R. M. Mohammad, F. Thabtah and L. McCluskey, "Intelligent rule-based phishing websites
   classification," *IET Information Security*, 8(3), 153–160, 2014.
3. R. M. Mohammad, F. Thabtah and L. McCluskey, "Predicting phishing websites based on
   self-structuring neural network," *Neural Computing and Applications*, 25, 443–458, 2014.
4. R. Mohammad and L. McCluskey, *Phishing Websites* [Dataset], UCI Machine Learning
   Repository, 2012. https://doi.org/10.24432/C51W2X
5. R. S. Rao and A. R. Pais, "Detection of phishing websites using an efficient feature-based
   machine learning framework," *Neural Computing and Applications*, 31, 3851–3873, 2019.
6. O. K. Sahingoz, E. Buber, O. Demir and B. Diri, "Machine learning based phishing detection
   from URLs," *Expert Systems with Applications*, 117, 345–357, 2019.
7. L. Breiman, "Random forests," *Machine Learning*, 45, 5–32, 2001.
8. J. H. Friedman, "Greedy function approximation: a gradient boosting machine," *Annals of
   Statistics*, 29(5), 1189–1232, 2001.
9. Y. Freund and R. E. Schapire, "A decision-theoretic generalization of on-line learning and
   an application to boosting," *Journal of Computer and System Sciences*, 55(1), 119–139, 1997.
10. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, "Leakage in data mining: formulation,
    detection, and avoidance," *ACM Trans. Knowledge Discovery from Data*, 6(4), 2012.
11. J. Platt, "Probabilistic outputs for support vector machines and comparisons to
    regularized likelihood methods," *Advances in Large Margin Classifiers*, MIT Press, 1999.
12. A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised
    learning," *Proc. ICML*, 2005.
13. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions,"
    *Advances in Neural Information Processing Systems 30*, 2017.
14. S. M. Lundberg et al., "From local explanations to global understanding with explainable
    AI for trees," *Nature Machine Intelligence*, 2, 56–67, 2020.
15. D. Sculley et al., "Hidden technical debt in machine learning systems," *Advances in
    Neural Information Processing Systems 28*, 2015.
16. M. Zaharia et al., "Accelerating the machine learning lifecycle with MLflow," *IEEE Data
    Engineering Bulletin*, 41(4), 39–45, 2018.
17. N. Siddiqi, *Credit Risk Scorecards: Developing and Implementing Intelligent Credit
    Scoring*, Wiley, 2006.
18. F. Pedregosa et al., "Scikit-learn: machine learning in Python," *Journal of Machine
    Learning Research*, 12, 2825–2830, 2011.
