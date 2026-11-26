"""Preprocessing pipelines (scikit-learn ColumnTransformer).

The features are rule outputs coded -1 / 0 / 1. Two encodings are used, chosen per
model family for a concrete reason:

* "ordinal"  (tree models): the codes are ordered (phishing < suspicious < legitimate),
  and trees split on thresholds, so the raw codes are passed through unchanged.
* "onehot"   (logistic regression): a linear model would force the 'suspicious' (0)
  level to sit exactly halfway between -1 and 1 in its effect. One-hot encoding the
  three-valued features lets the model learn each level's effect freely. Binary
  features are passed through.

No imputation step is needed: validation rejects missing values before data reaches
the model (the original KNN imputer never changed anything because the dataset has
no missing values). No scaling is needed: every column is already in [-1, 1].
No SMOTE: the cleaned classes are close to balanced (see the data-quality report).
The preprocessor is fitted inside the model Pipeline, so it only ever sees the
training rows of each cross-validation fold.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from networksecurity.components.data_validation import DataSchema

ENCODINGS = ("ordinal", "onehot")


def build_preprocessor(encoding: str, schema: DataSchema) -> ColumnTransformer:
    if encoding == "ordinal":
        transformers = [("codes", "passthrough", list(schema.feature_columns))]
    elif encoding == "onehot":
        ternary = schema.ternary_features
        transformers = [
            ("ternary", OneHotEncoder(
                categories=[list(schema.allowed_values[c]) for c in ternary],
                handle_unknown="error", sparse_output=False,
            ), ternary),
            ("binary", "passthrough", schema.binary_features),
        ]
    else:
        raise ValueError(f"Unknown encoding '{encoding}'. Use one of {ENCODINGS}.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def original_feature_for(transformed_name: str, schema: DataSchema) -> str:
    """Map a transformed column name (e.g. 'SFH_-1') back to its original feature."""
    if transformed_name in schema.feature_columns:
        return transformed_name
    for feature in schema.feature_columns:
        if transformed_name.startswith(feature + "_"):
            return feature
    raise KeyError(transformed_name)
