"""M1 data pipeline: load -> validate -> profile -> clean -> split -> reference profile.

Run on its own to produce the data-quality report and EDA figures:
    python -m networksecurity.pipeline.data_pipeline
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from networksecurity.components.data_ingestion import DataIngestion, dataframe_sha256, file_sha256
from networksecurity.components.data_quality import (
    CleaningSummary,
    clean_dataset,
    profile_dataset,
    top_correlated_features,
)
from networksecurity.components.data_split import DataSplit, split_dataset
from networksecurity.components.data_validation import (
    LABEL_NAMES,
    DataSchema,
    validate_dataframe,
)
from networksecurity.config import Settings, load_params
from networksecurity.logging.logger import get_logger
from networksecurity.monitoring.drift import build_reference_profile
from networksecurity.utils.main_utils.utils import write_json

logger = get_logger(__name__)


@dataclass
class PreparedData:
    split: DataSplit
    schema: DataSchema
    cleaning: CleaningSummary
    profile: dict[str, Any]
    reference_profile: dict[str, Any]
    raw_sha256: str
    clean_sha256: str

    def xy(self, part: str) -> tuple[pd.DataFrame, pd.Series]:
        """Features in schema order and encoded labels (phishing = 1) for one partition."""
        df = getattr(self.split, part)
        X = df.loc[:, list(self.schema.feature_columns)].astype("int64")
        y = self.schema.encode_target(df[self.schema.target_column])
        return X, y

    def summary(self) -> dict[str, Any]:
        sizes = self.split.sizes()
        shares = {}
        for part in sizes:
            _, y = self.xy(part)
            shares[part] = round(float(y.mean()), 4)
        return {
            "raw_sha256": self.raw_sha256,
            "clean_sha256": self.clean_sha256,
            "cleaning": self.cleaning.as_dict(),
            "split_sizes": sizes,
            "phishing_share_by_split": shares,
        }


def prepare_data(settings: Settings | None = None, params: dict | None = None,
                 raw_df: pd.DataFrame | None = None) -> PreparedData:
    settings = settings or Settings.from_env()
    params = params or load_params(settings.params_path)
    schema = DataSchema.load(settings.schema_path)

    df = raw_df if raw_df is not None else DataIngestion(settings).load_dataframe()
    validate_dataframe(df, schema).raise_if_invalid()
    profile = profile_dataset(df, schema)

    clean, cleaning = clean_dataset(df, schema, params["data"]["conflict_strategy"])
    logger.info("Cleaning: %s", cleaning.as_dict())

    split = split_dataset(
        clean, schema,
        test_size=params["split"]["test_size"],
        validation_size=params["split"]["validation_size"],
        seed=params["seed"],
    )
    logger.info("Split sizes: %s", split.sizes())

    raw_sha = (file_sha256(settings.data_file_path)
               if raw_df is None and settings.data_source == "csv" else dataframe_sha256(df))
    reference = build_reference_profile(
        split.train, schema,
        extra={"phishing_share": float(schema.encode_target(split.train[schema.target_column]).mean())},
    )
    return PreparedData(split, schema, cleaning, profile, reference, raw_sha,
                        dataframe_sha256(clean))


def write_eda_figures(raw_df: pd.DataFrame, data: PreparedData, out_dir: Path) -> list[Path]:
    """EDA figures for the report and dashboard (written to reports/figures/eda)."""
    import matplotlib.pyplot as plt

    from networksecurity.visualization import (
        DIVERGING_CMAP,
        INK_SECONDARY,
        LEGITIMATE_COLOR,
        NEUTRAL,
        PHISHING_COLOR,
        save_figure,
    )

    schema = data.schema
    paths = []

    # 1. Class balance: raw vs unique vs cleaned (shows the effect of de-duplication).
    stages = {
        "Raw data": raw_df,
        "After removing duplicates": raw_df.drop_duplicates(),
        "Cleaned (conflicts removed)": pd.concat([data.split.train, data.split.validation,
                                                  data.split.test]),
    }
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    labels = list(stages)
    phishing = [int((schema.encode_target(d[schema.target_column]) == 1).sum()) for d in stages.values()]
    legit = [len(d) - p for d, p in zip(stages.values(), phishing)]
    y = np.arange(len(labels))
    ax.barh(y, phishing, color=PHISHING_COLOR, height=0.55, label="Phishing")
    ax.barh(y, legit, left=np.array(phishing) + 25, color=LEGITIMATE_COLOR, height=0.55,
            label="Legitimate")
    for yi, p, lg in zip(y, phishing, legit):
        total = p + lg
        ax.text(p / 2, yi, f"{p:,} ({p / total:.0%})", ha="center", va="center", color="white",
                fontsize=9)
        ax.text(p + 25 + lg / 2, yi, f"{lg:,} ({lg / total:.0%})", ha="center", va="center",
                color="white", fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Rows")
    ax.grid(axis="y", visible=False)
    ax.set_title("Class balance before and after cleaning")
    ax.legend(loc="lower right", ncols=2, bbox_to_anchor=(1, 1.02))
    paths.append(save_figure(fig, out_dir / "class_balance.png"))

    # 2. Correlation of each feature with the phishing label (cleaned training data).
    X, y_enc = data.xy("train")
    corr = X.apply(lambda col: col.corr(y_enc)).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 8))
    colors = [PHISHING_COLOR if v > 0 else LEGITIMATE_COLOR for v in corr]
    ax.barh(corr.index, corr.values, color=colors, height=0.65)
    ax.axvline(0, color=NEUTRAL, linewidth=1)
    ax.set_xlabel("Pearson correlation with phishing label (training split)")
    ax.set_title("Which indicators move with phishing?")
    ax.grid(axis="y", visible=False)
    ax.text(0.99, 0.01, "Negative: code 1 ('legitimate' signal) means less phishing",
            transform=ax.transAxes, ha="right", fontsize=8, color=INK_SECONDARY)
    paths.append(save_figure(fig, out_dir / "feature_correlation.png"))

    # 3. Feature-feature correlation heatmap (redundancy check).
    fig, ax = plt.subplots(figsize=(9, 8))
    matrix = X.corr()
    im = ax.imshow(matrix, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(matrix)), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(matrix)), matrix.columns, fontsize=7)
    ax.grid(False)
    ax.set_title("Correlation between indicators (training split)")
    fig.colorbar(im, ax=ax, shrink=0.75, label="Pearson r")
    paths.append(save_figure(fig, out_dir / "feature_heatmap.png"))

    # 4. Phishing rate for each code of the six most correlated features.
    top = [name for name, _ in top_correlated_features(data.profile, n=6)]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharey=True)
    for ax, feature in zip(axes.ravel(), top):
        rates = y_enc.groupby(X[feature]).mean()
        counts = X[feature].value_counts()
        ax.bar([str(v) for v in rates.index], rates.values, color=PHISHING_COLOR, width=0.55)
        for i, (code, rate) in enumerate(rates.items()):
            ax.text(i, rate + 0.02, f"{rate:.0%}\nn={counts[code]}", ha="center", fontsize=8,
                    color=INK_SECONDARY)
        ax.set_title(feature, fontsize=10)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Phishing rate")
    axes[1, 0].set_ylabel("Phishing rate")
    fig.suptitle("Phishing rate by indicator code (-1 phishing, 0 suspicious, 1 legitimate)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    paths.append(save_figure(fig, out_dir / "phishing_rate_by_code.png"))
    return paths


def write_data_quality_markdown(report: dict[str, Any], path: Path) -> Path:
    p = report["profile"]
    c = report["cleaning"]
    dist = p["class_distribution_raw"]
    uniq = p["class_distribution_unique"]
    lines = [
        "# Data-quality report",
        "",
        "Generated by `python -m networksecurity.pipeline.data_pipeline`.",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Rows x columns | {p['rows']:,} x {p['columns']} ({p['feature_count']} features + label) |",
        f"| Schema validation | {'passed' if p['validation']['is_valid'] else 'FAILED'} |",
        f"| Missing values | {p['missing_values_total']} |",
        f"| Exact duplicate rows | {p['exact_duplicate_rows']:,} |",
        f"| Unique rows | {p['unique_rows']:,} |",
        f"| Feature vectors with conflicting labels | {p['conflicting_feature_vectors']} |",
        f"| Constant features | {len(p['constant_features'])} |",
        f"| Class balance (raw) | phishing {dist['phishing']['count']:,} ({dist['phishing']['share']:.1%}), "
        f"legitimate {dist['legitimate']['count']:,} ({dist['legitimate']['share']:.1%}) |",
        f"| Class balance (unique rows) | phishing {uniq['phishing']['share']:.1%}, "
        f"legitimate {uniq['legitimate']['share']:.1%} |",
        "",
        "## Cleaning applied",
        "",
        f"1. Removed {c['exact_duplicate_rows_removed']:,} exact duplicate rows "
        f"-> {c['rows_after_deduplication']:,} rows.",
        f"2. Found {c['conflicting_feature_vectors']} feature vectors that appear with both labels; "
        f"strategy `{c['conflict_strategy']}` removed {c['conflicting_rows_removed']} rows "
        f"-> **{c['clean_rows']:,} clean rows**, every feature vector unique.",
        "",
        "## Split (stratified, seed {seed})".format(seed=report["seed"]),
        "",
        "| Partition | Rows | Phishing share | Used for |",
        "|---|---|---|---|",
    ]
    purposes = {"train": "cross-validated tuning and model selection",
                "validation": "probability calibration, threshold analysis",
                "test": "single final evaluation"}
    for part, size in report["split_sizes"].items():
        lines.append(f"| {part} | {size:,} | {report['phishing_share_by_split'][part]:.1%} | "
                     f"{purposes[part]} |")
    lines += ["", "Leakage check: no feature vector appears in more than one partition.", "",
              "## Most label-correlated indicators", "", "| Feature | r with phishing |", "|---|---|"]
    lines += [f"| {name} | {r:+.3f} |" for name, r in report["top_correlated"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def data_quality_report(data: PreparedData, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": "UCI Phishing Websites (Mohammad, Thabtah & McCluskey), CC BY 4.0",
        "seed": params["seed"],
        **data.summary(),
        "label_names": LABEL_NAMES,
        "top_correlated": top_correlated_features(data.profile, n=10),
        "profile": data.profile,
    }


def write_data_quality(report: dict[str, Any], reports_dir: Path) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    return [write_json(reports_dir / "data_quality.json", report),
            write_data_quality_markdown(report, reports_dir / "data_quality.md")]


def main() -> None:
    settings = Settings.from_env()
    params = load_params(settings.params_path)
    raw_df = DataIngestion(settings).load_dataframe()
    data = prepare_data(settings, params, raw_df=raw_df)
    write_data_quality(data_quality_report(data, params), settings.reports_dir)
    figures = write_eda_figures(raw_df, data, settings.reports_dir / "figures" / "eda")
    logger.info("Wrote data-quality report and %d EDA figures to %s", len(figures),
                settings.reports_dir)
    print(f"Clean rows: {data.cleaning.clean_rows}  split: {data.split.sizes()}")


if __name__ == "__main__":
    main()
