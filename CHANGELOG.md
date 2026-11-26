# Changelog

All work happens on the `feature/mlops-upgrade` branch. Each milestone is one local commit.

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
