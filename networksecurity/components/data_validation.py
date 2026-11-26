"""Schema definition, target encoding and data validation.

One schema object is shared by training, the API and drift monitoring, so all three
agree on the 30 feature names, their order, the allowed codes and the label mapping.

Label convention used EVERYWHERE in this project:
    phishing   = 1  (positive class)
    legitimate = 0
The raw dataset uses -1 for phishing and 1 for legitimate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from networksecurity.config import load_schema

PHISHING = 1
LEGITIMATE = 0
LABEL_NAMES = {PHISHING: "phishing", LEGITIMATE: "legitimate"}


@dataclass(frozen=True)
class DataSchema:
    feature_columns: tuple[str, ...]
    target_column: str
    allowed_values: dict[str, tuple[int, ...]]
    raw_phishing_value: int
    raw_legitimate_value: int

    @classmethod
    def load(cls, path: Path | None = None) -> "DataSchema":
        raw = load_schema(path)
        target = raw["target"]
        columns = [next(iter(item)) for item in raw["columns"]]
        features = tuple(c for c in columns if c != target["name"])
        allowed = {c: tuple(int(v) for v in raw["allowed_values"][c]) for c in features}
        return cls(
            feature_columns=features,
            target_column=target["name"],
            allowed_values=allowed,
            raw_phishing_value=int(target["raw_values"]["phishing"]),
            raw_legitimate_value=int(target["raw_values"]["legitimate"]),
        )

    @property
    def ternary_features(self) -> list[str]:
        """Features with three codes (-1, 0, 1): 'suspicious' is a middle level."""
        return [c for c in self.feature_columns if len(self.allowed_values[c]) == 3]

    @property
    def binary_features(self) -> list[str]:
        return [c for c in self.feature_columns if len(self.allowed_values[c]) == 2]

    def encode_target(self, raw: pd.Series) -> pd.Series:
        """Map raw labels (-1 phishing / 1 legitimate) to 1 phishing / 0 legitimate."""
        mapping = {self.raw_phishing_value: PHISHING, self.raw_legitimate_value: LEGITIMATE}
        unknown = set(pd.unique(raw)) - set(mapping)
        if unknown:
            raise DataValidationError(
                ValidationReport([ValidationIssue(
                    "invalid_target", self.target_column,
                    f"Unknown label value(s) {sorted(unknown)}; expected "
                    f"{self.raw_phishing_value} (phishing) or {self.raw_legitimate_value} (legitimate).",
                )])
            )
        return raw.map(mapping).astype(int)

    def decode_target(self, encoded: pd.Series | np.ndarray) -> np.ndarray:
        """Inverse of encode_target (1 -> -1, 0 -> 1), for exporting in the raw coding."""
        encoded = np.asarray(encoded)
        return np.where(encoded == PHISHING, self.raw_phishing_value, self.raw_legitimate_value)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    column: str | None
    message: str
    example_rows: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "column": self.column, "message": self.message,
                "example_rows": list(self.example_rows)}


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    n_rows: int = 0

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def as_dict(self) -> dict[str, Any]:
        return {"is_valid": self.is_valid, "n_rows": self.n_rows,
                "issues": [i.as_dict() for i in self.issues]}

    def summary(self) -> str:
        if self.is_valid:
            return f"Validation passed ({self.n_rows} rows)."
        lines = [f"Validation failed with {len(self.issues)} issue(s):"]
        lines += [f"  - [{i.code}] {i.message}" for i in self.issues]
        return "\n".join(lines)

    def raise_if_invalid(self) -> None:
        if not self.is_valid:
            raise DataValidationError(self)


class DataValidationError(ValueError):
    """Raised when data does not match the schema. `report` lists every problem found."""

    def __init__(self, report: ValidationReport):
        self.report = report
        super().__init__(report.summary())


def _example_rows(mask: pd.Series, limit: int = 5) -> tuple[int, ...]:
    return tuple(int(i) for i in mask[mask].index[:limit])


def validate_dataframe(
    df: pd.DataFrame,
    schema: DataSchema,
    require_target: bool = True,
    allow_extra_columns: bool = False,
) -> ValidationReport:
    """Check columns, types, allowed codes and (optionally) the target.

    Every problem is collected (not just the first one) and each message says what
    is wrong and what was expected, so the caller can fix the input in one go.
    """
    report = ValidationReport(n_rows=len(df))
    issues = report.issues
    expected = list(schema.feature_columns) + ([schema.target_column] if require_target else [])

    if df.empty:
        issues.append(ValidationIssue("empty", None, "The data has no rows."))
        return report

    missing = [c for c in expected if c not in df.columns]
    if missing:
        issues.append(ValidationIssue(
            "missing_columns", None,
            f"Missing required column(s): {', '.join(missing)}.",
        ))
    allowed_extra = set() if require_target else {schema.target_column}
    unexpected = [c for c in df.columns if c not in expected and c not in allowed_extra]
    if unexpected and not allow_extra_columns:
        issues.append(ValidationIssue(
            "unexpected_columns", None,
            f"Unexpected column(s): {', '.join(map(str, unexpected))}. "
            "Remove them or check the column names for typos.",
        ))

    for column in [c for c in expected if c in df.columns]:
        values = pd.to_numeric(df[column], errors="coerce")
        missing_mask = df[column].isna()
        if missing_mask.any():
            issues.append(ValidationIssue(
                "missing_values", column,
                f"Column '{column}' has {int(missing_mask.sum())} missing value(s).",
                _example_rows(missing_mask),
            ))
        non_numeric = values.isna() & ~missing_mask
        if non_numeric.any():
            issues.append(ValidationIssue(
                "non_numeric", column,
                f"Column '{column}' has {int(non_numeric.sum())} non-numeric value(s); "
                "values must be integers.",
                _example_rows(non_numeric),
            ))
        numeric = values.dropna()
        non_integer = (numeric % 1 != 0)
        if non_integer.any():
            issues.append(ValidationIssue(
                "non_integer", column,
                f"Column '{column}' has {int(non_integer.sum())} non-integer value(s).",
                _example_rows(non_integer.reindex(df.index, fill_value=False)),
            ))
        if column == schema.target_column:
            allowed = (schema.raw_phishing_value, schema.raw_legitimate_value)
        else:
            allowed = schema.allowed_values[column]
        out_of_domain = values.notna() & ~values.isin(allowed)
        if out_of_domain.any():
            bad = sorted(set(values[out_of_domain].tolist()))[:5]
            issues.append(ValidationIssue(
                "invalid_target" if column == schema.target_column else "invalid_value",
                column,
                f"Column '{column}' has {int(out_of_domain.sum())} value(s) outside "
                f"{list(allowed)} (e.g. {bad}).",
                _example_rows(out_of_domain),
            ))
    return report


def coerce_features(df: pd.DataFrame, schema: DataSchema) -> pd.DataFrame:
    """Return the feature columns in schema order as int64 (call after validation)."""
    return df.loc[:, list(schema.feature_columns)].astype("int64")
