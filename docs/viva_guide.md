# Viva preparation guide

All numbers come from this repository's reports (model version v0001, seed 42).

---

## Part A: Explaining the project

### A1. The project in one minute
"I built a system that decides whether a website is phishing from 30 security indicators,
such as whether its HTTPS certificate is trusted, where its links point and how old its
domain is. When I audited the starting code I found that almost half the dataset was
duplicated, so test results were measured partly on websites the model had already seen; the
model was also chosen using the test set and a regression metric. I rebuilt the pipeline so
that duplicates and contradictory rows are removed before splitting, models are compared only
by cross-validation on training data, and the chosen model is tested once on unseen websites.
The final Random Forest catches 95.8% of phishing sites and wrongly flags 3.2% of legitimate
ones. Each prediction comes with a calibrated probability and a SHAP explanation. Around the
model there is an API, a dashboard, MLflow tracking, versioning with an approval gate, drift
monitoring and controlled retraining, all packaged with Docker and tested in CI."

### A2. Dataset
* UCI *Phishing Websites* (Mohammad, Thabtah & McCluskey), 11,055 websites, 30 indicators.
* Each indicator is a rule output: −1 phishing sign, 0 suspicious, 1 legitimate sign.
* Four groups: address bar (IP address, URL length, '@', '-', sub-domains, HTTPS),
  abnormal content (where requests, anchors, forms point), HTML/JavaScript (redirects,
  pop-ups, iframes, disabled right-click) and domain reputation (age, DNS, traffic, PageRank,
  Google index).
* Raw label: −1 phishing, 1 legitimate. I encode **phishing = 1** because it is the class we
  want to detect; precision and recall are then about phishing.
* I verified the label meaning from data: `SSLfinal_State = 1` (trusted certificate)
  correlates +0.715 with label 1, so label 1 must be legitimate.

### A3. Data leakage and how it was fixed
* 5,206 of 11,055 rows (47%) are exact duplicates; only 5,849 are unique.
* With a random 80/20 split, about 65% of test rows had an identical copy in training. The
  model can then score well by remembering instead of generalising.
* 64 feature vectors appear with both labels (128 rows). Identical inputs with opposite answers
  cannot both be right; if split across train and test they make evaluation contradictory.
* Fix: remove exact duplicates, then remove every row of a conflicting vector, then split.
  Result: 5,721 unique rows. A check fails the pipeline if any feature vector is in two
  partitions.
* Other leakage avoided: preprocessing is fitted inside the Pipeline (per CV fold); the test
  set is not used for selection, calibration or threshold choice.

### A4. Train / validation / test
* Stratified 60/20/20 with seed 42: 3,432 / 1,144 / 1,145 rows, each 51.6–51.7% phishing.
* Train: 5-fold cross-validated hyperparameter search and model selection.
* Validation: probability calibration and threshold analysis.
* Test: used exactly once for the final numbers.

### A5. Preprocessing
* Trees get the raw codes (ordered, trees use thresholds).
* Logistic regression gets one-hot encoding of the 8 three-valued features, because the
  "suspicious" level is not halfway between phishing and legitimate. Example: for
  `SSLfinal_State`, code 0 is 99% phishing, code −1 only 89%.
* No imputation (no missing values; API rejects them), no scaling (values already −1..1),
  no SMOTE (classes are 52/48 after cleaning).

### A6. Algorithms and why
| Model | One-line reason |
|---|---|
| Logistic Regression | Linear, interpretable baseline. |
| Decision Tree | Readable rules; shows a single tree's variance. |
| Random Forest | Averages many de-correlated trees: lower variance. |
| Gradient Boosting | Adds trees that fix previous errors: low bias. |
| AdaBoost | Classic boosting by re-weighting hard examples. |
| Dummy | No-skill reference: F1 0.681, ROC-AUC 0.5. |

### A7. Results to remember
* CV F1: RF 0.9629 ± 0.0028, GB 0.9616 ± 0.0037, LR 0.9481, AdaBoost 0.9460, DT 0.9451.
* Test (calibrated RF): accuracy 0.9624, precision 0.9692, recall 0.9577, F1 0.9634,
  ROC-AUC 0.9947, PR-AUC 0.9951, FPR 3.25%, FNR 4.23%.
* Confusion matrix: TP 566, FN 25, FP 18, TN 536.
* Calibration: Brier 0.0328 → 0.0284.
* Top SHAP features: SSLfinal_State, URL_of_Anchor, having_Sub_Domain, web_traffic, Prefix_Suffix.

---

## Part B: Likely questions and answers

### Data and methodology

**1. Why did you remove duplicate rows? Isn't more data better?**
Duplicates add no new information; they only add weight to some websites. Worse, with a
random split, copies of the same website land in both training and test, so the test score
partly measures memorisation. After removing them, every test website is genuinely unseen.

**2. Why not keep one copy of each conflicting vector (majority vote)?**
For these 64 vectors the same 30 inputs were labelled both phishing and legitimate, so the
label is ambiguous. Majority vote is implemented as an option (`conflict_strategy: majority`),
but I chose to drop them: they are only 128 of 5,849 rows, and keeping a guessed label would add
noise. The choice is configurable and documented.

**3. How did the duplicates affect the original results?**
About 65% of the original test rows had an exact copy in training. Measured on the original
model, accuracy was 0.970 on those "seen" rows versus 0.957 on unseen rows. The effect on that
model was modest, but the evaluation was still invalid; and the original model was also chosen
on the test set.

**4. Why a separate validation set in addition to cross-validation?**
Cross-validation (on train) chooses the model and hyperparameters. Calibration needs data
that the model was not fitted on, and it must not be the test set; the validation split
provides it and is also used for the threshold analysis. The test split stays untouched until
the end.

**5. What does stratified splitting do?**
It keeps the phishing/legitimate ratio the same in every split and every CV fold (about 51.7%
phishing), so no fold is accidentally easier or harder because of class balance.

**6. Why seed 42? Does the seed matter?**
Any fixed seed makes the run reproducible; 42 is a convention. Three full runs produced
identical metrics. Results with other seeds would differ slightly; the CV standard deviation
(±0.003 for RF) indicates how much.

**7. Why not use SMOTE?**
SMOTE is for imbalanced data. After cleaning, the classes are 51.6% vs 48.4%, effectively
balanced. SMOTE would also interpolate between −1/0/1 codes and create values like 0.37 that no
real website can have.

**8. Why no feature scaling?**
All features are already in [−1, 1]. Tree models are unaffected by scaling anyway, and
logistic regression uses one-hot and binary inputs on the same scale.

**9. Why one-hot encode only for logistic regression?**
Trees can split anywhere between codes, so the ordering is enough. A linear model gives each
feature one weight, which forces "suspicious" to sit exactly between the other two codes. The
EDA shows that is false (for SSLfinal_State, suspicious is the most phishing-like code), so
one-hot lets the model learn each level separately.

**10. How do you make sure preprocessing does not leak?**
The preprocessor is a step in the scikit-learn Pipeline, so GridSearchCV fits it on each
fold's training part only. The final fitted pipeline is saved and reused unchanged at inference.

### Models and evaluation

**11. Why is F1 the selection metric, not accuracy?**
F1 combines precision and recall for the phishing class, so it reflects both kinds of error:
missed phishing (recall) and false alarms (precision). Accuracy can look good while one class
is handled badly. ROC-AUC is the tie-breaker.

**12. How does GridSearchCV work here?**
For each hyperparameter combination it trains on 4 folds and scores on the 5th, five times,
and averages. The combination with the best mean F1 is refitted on the whole training split.
Then the best candidates of the five algorithms are compared by their mean CV F1.

**13. Why Random Forest when Gradient Boosting had higher ROC-AUC?**
The rule fixed beforehand was "highest mean CV F1"; RF won (0.9629 vs 0.9616). The difference
is within one standard deviation, so they are practically tied, and I say so in the report.
Switching to GB after looking at validation or test results would be choosing based on data
that should be independent.

**14. Your Random Forest has train F1 = 1.0. Is it overfitting?**
It fits the training folds perfectly because its trees are deep, which is normal for random
forests. What matters is generalisation: CV F1 0.9629 and test F1 0.9634 agree within 0.001.
The acceptance gate checks this gap (limit 0.05).

**15. Explain precision and recall in this context.**
Recall = share of phishing sites caught (566 of 591 = 95.8%). Precision = share of flagged
sites that really are phishing (566 of 584 = 96.9%).

**16. Which error is worse, a false negative or a false positive?**
Usually a false negative (a phishing site let through) because it can lead to stolen
credentials. False positives cost user trust and productivity. The dashboard's threshold
chart shows the trade-off: lowering the threshold to 0.3 raises recall to 96.6% but the
false-positive rate to 6.7%.

**17. What is ROC-AUC? What is PR-AUC?**
ROC-AUC is the probability that a random phishing site gets a higher score than a random
legitimate one (0.9947). It ignores the threshold. PR-AUC (average precision) summarises
precision across all recall levels and is more sensitive to performance on the positive class
(0.9951).

**18. What is calibration, and why did you do it?**
A model is calibrated if, among sites given probability 0.8, about 80% are phishing. Random
forest scores are not naturally calibrated. Platt (sigmoid) scaling on the validation split
reduced the Brier score from 0.0328 to 0.0284. Since the dashboard shows a probability, it
should mean what it says.

**19. Why sigmoid and not isotonic calibration?**
Isotonic regression is more flexible but needs more data and can overfit; with 1,144
validation rows, sigmoid (two parameters) is safer.

**20. What is the Brier score?**
The mean squared difference between predicted probability and the actual outcome (0/1).
Lower is better; it rewards both correct ranking and honest probabilities.

**21. What does the dummy baseline show?**
Always predicting the class prior gives F1 0.681 (it labels everything phishing) and ROC-AUC
0.5. Every real model is far above it, so the models are learning real signal.

**22. Why XGBoost was not used?**
Gradient boosting from scikit-learn already covers boosted trees. On 3,432 rows of −1/0/1
codes another boosting library would mainly add a dependency, not a different idea.

**23. How do you know the results are reproducible?**
Fixed seed everywhere, pinned library versions, data fingerprints (SHA-256) stored with each
model, git commit recorded in MLflow. Three full runs gave identical metrics, and the API
reproduced the test accuracy (0.9624) exactly on the same rows.

### Explainability

**24. What is SHAP?**
A method based on Shapley values from game theory: it divides a prediction among the features
so that the base value (average prediction) plus all contributions equals the model output.
Positive contributions push towards phishing.

**25. Which SHAP explainer do you use and why?**
TreeExplainer for the Random Forest: it is exact and fast for trees. The code also supports
LinearExplainer for logistic regression and a permutation explainer for AdaBoost, chosen
automatically for whichever model wins.

**26. You explain the model before calibration. Is that a problem?**
No. Sigmoid calibration is a monotonic function applied after the model, so it changes how
large the probability is but not which features pushed it up or down. The UI states this.

**27. What does the SHAP summary show?**
SSLfinal_State and URL_of_Anchor dominate (mean |SHAP| 0.190 and 0.145). Code −1 pushes
towards phishing, code 1 towards legitimate, and for SSLfinal_State the "suspicious" code
pushes as strongly towards phishing as code −1.

**28. Does SHAP prove that a feature causes phishing?**
No. SHAP shows what the model relies on (association in the data), not causation.

**29. How did you verify SHAP values are correct?**
Tests check additivity for every model family: base value + sum of contributions equals the
model output to within 1e-4 (1e-3 for the permutation explainer).

### Application and MLOps

**30. Why FastAPI and Streamlit?**
FastAPI gives typed request validation (Pydantic) and automatic documentation. Streamlit lets
a Python project have an interactive dashboard without a separate front-end stack. The
dashboard calls the API, so both use the same model.

**31. How is input validated?**
The request model is generated from the schema: each of the 30 fields is a Literal of its
allowed codes, missing or extra fields are rejected, and invalid requests get HTTP 422 naming
the field. CSV uploads get every problem listed (missing, unexpected, invalid columns).

**32. Can the system take a URL as input?**
Yes. URLs are judged by a separate URL model trained on the PhiUSIIL dataset (2024). It scores
the site name and reaches F1 0.758, precision 0.846, recall 0.686 and ROC-AUC 0.892 on 39,276
sites it never saw. Well-known sites (Tranco top 10,000, bare domain only) are trusted. I first
tried measuring the 30 indicators from the live page and using the 2012 model, but it called
modern phishing sites legitimate, so that is now shown only for comparison.

**33. What does MLflow store?**
One parent run per training with a nested run per algorithm (best hyperparameters, CV
metrics, timings), the final metrics, figures, the gate decision, the data summary, and the
calibrated model with an input signature. It is registered as `phishing-detector`; the served
version has the alias `champion`.

**34. How are models versioned and promoted?**
Every training saves `model_store/versions/vNNNN/` with the model and metadata (data hashes,
git commit, library versions, metrics). An acceptance gate checks F1 ≥ 0.90, recall ≥ 0.90,
ROC-AUC ≥ 0.95, FPR ≤ 0.10, CV-test gap ≤ 0.05 and, if a champion exists, no more than 0.005
F1 below it on the same test split. Only approved versions can be promoted; every action is
logged in an audit trail.

**35. What is data drift and how do you detect it?**
Drift is a change in the distribution of incoming data compared with training data. For each
indicator I compare category proportions with the training split using the Population
Stability Index (warning ≥ 0.10, alert ≥ 0.25) and a chi-square test with Bonferroni
correction. A dataset alert needs ≥ 20% of indicators in alert and at least 50 rows.

**36. Why PSI and chi-square instead of the KS test used originally?**
KS assumes a continuous variable; these indicators take only 2–3 values. PSI measures the size
of the shift and chi-square tests significance, both appropriate for categories. The original
code also compared train with test from the same random split, which cannot detect drift.

**37. Show that drift detection works.**
Real held-out test websites sent through the API: no drift (max PSI 0.0045). A clearly
labelled simulated batch with 7 indicators shifted: dataset alert, 7 indicators in alert,
max PSI 1.18. Tests cover both cases.

**38. Does detecting drift mean the model is wrong?**
Not necessarily. Drift detection is unsupervised: it shows that inputs changed. Whether
accuracy dropped can only be measured with new labels. A drift alert is a signal for an
administrator to investigate and possibly retrain.

**39. How does retraining work, and why is it not automatic?**
An administrator starts it (CLI or `POST /admin/retrain` with the API key), optionally with
new labelled data, which is validated and added to the training split only. The candidate
goes through the same gate and is compared with the champion on the same test split. It
replaces the champion only if it passes. Automatic retraining could silently replace a good
model with a worse one or learn from poisoned data.

**40. How are admin endpoints protected?**
They require an `X-API-Key` header matching `ADMIN_API_KEY` (compared in constant time). If
no key is configured, they are disabled (503). The original public `GET /train`, which let
anyone overwrite the model, was removed.

**41. What does the prediction log store, and is that a privacy risk?**
Timestamp, random request id, model version, the 30 indicator codes, prediction and
probability. No IP addresses, URLs or user data. The codes describe a website, not a person.

**42. What does Docker give you?**
The same environment everywhere: Python 3.11 slim image, pinned dependencies, non-root user,
health check. Models and data live in a mounted volume, so the image contains no secrets or
models.

**43. What does CI check?**
On every push: ruff, unit tests, integration tests (training, MLflow, SHAP, retraining), API
and dashboard tests, a wheel build, and a Docker job that builds the image, trains a quick
model inside it, starts the API, sends a real prediction, checks that admin endpoints refuse
requests without a key, and waits for the container to be healthy. No secrets needed.

**44. How many tests are there and what do they cover?**
195 tests (141 for the indicator system, 54 for URL analysis and the URL model): dataset facts, schema validation, cleaning, splitting and leakage, preprocessing,
drift statistics, model store and gate, training and MLflow, SHAP additivity, retraining and
admin security, API validation and consistency with the saved model, and headless dashboard
pages.

### Critical thinking

**45. What are the main limitations?**
The model was trained on engineered indicators; URL mode is unvalidated; the dataset is from the early 2010s and some
indicator sources no longer exist (Alexa rank, public PageRank); only 5,721 unique rows;
drift monitoring cannot see accuracy without labels; RF and GB are statistically tied.

**46. Would this model work on today's phishing sites?**
Unknown and probably worse: for example, most phishing sites now use HTTPS, which weakens the
most important feature. It would need recent labelled data and re-validation. The pipeline
supports that through controlled retraining.

**47. If you had more time, what would you add?**
Page-content features for the URL model measured identically at training and prediction time, a statistical test
between RF and GB (repeated CV with a corrected t-test), cost-sensitive threshold selection,
and accuracy monitoring with delayed labels.

**48. What was the most important thing you learned?**
That evaluation design matters more than the choice of algorithm: the difference between the
top models is 0.001 F1, while duplicates, test-set selection and the wrong positive class
would each have made the reported results misleading.

### URL model

**49. Why did the 2012 model call real phishing sites legitimate?**
Its strongest signal is the SSL certificate: in 2012 only 15% of HTTPS sites were phishing,
so HTTPS meant "legitimate". Today most phishing sites have free valid certificates. In
the dataset every site coded as having no '-' in its domain was legitimate. Typical modern
phishing profiles scored 1-4%.

**50. Why does the URL model ignore the path and `www`?**
In PhiUSIIL every legitimate URL is exactly `https://www.<domain>` with no path, while 28% of
phishing URLs have a path. A model on the whole URL would learn how the data was collected,
not what phishing looks like. So it scores only the site name, and each site is used once,
so no site is in both training and test.

**51. Why is its F1 (0.758) lower than the indicator model's (0.963)?**
It sees much less: only the domain name, not 30 measured properties of the page. The number
is honest; higher figures reported for this dataset come largely from the shortcut above.

**52. Why the Tranco allowlist, and why only bare domains?**
Brand names such as "google" appear mostly inside phishing names, so a name model flags the
real brand. Popular platforms also host phishing (Google Sites, Weebly, shorteners), so only
the bare popular domain is trusted: 0.063% of the dataset's phishing URLs pass the rule.

**53. How was the decision threshold chosen?**
After calibration on the validation split, the threshold with the best validation F1 (0.40)
was chosen. The test split was used once, after every choice was made.
