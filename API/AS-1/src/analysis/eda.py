"""Exploratory data analysis (EDA) module.

Analyzes the ingested AI4I 2020 Predictive Maintenance Dataset: summary
statistics, missing values, numeric/categorical feature analysis,
correlations, binning, encoding, feature importance, and univariate /
bivariate analysis. Saves all charts to ``artifacts/charts`` and a JSON
summary report to ``artifacts/reports``.

Designed to be imported and reused by the DataOps pipeline
(``src/pipeline/maintenance_pipeline.py``) as well as executed standalone.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend: charts are saved, never shown

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Make the project root (AS-1) importable so `config` resolves regardless
# of whether this module is run as a script or imported as part of `src`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402 (import must follow sys.path setup above)
from src.preprocessing.preprocess import (  # noqa: E402
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    identify_column_types,
)

logger = logging.getLogger(__name__)


class EDAError(Exception):
    """Raised when exploratory data analysis cannot be completed."""


def _sanitize_for_json(value: Any) -> Any:
    """Recursively replace NaN/Infinity with None so the report is valid JSON."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {key: _sanitize_for_json(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(item) for item in value]
    return value


def _configure_logging() -> None:
    """Attach console + file handlers to the module logger, once."""
    if logger.handlers:
        return

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(config.PIPELINE_LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# ---------------------------------------------------------------------------
# Analysis functions (requirements 1-6, 9-11)
# ---------------------------------------------------------------------------
def calculate_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Requirement 1: compute summary statistics for all columns."""
    stats = df.describe(include="all")
    logger.info("Summary statistics computed for %d columns", stats.shape[1])
    return stats


def analyze_missing_values(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Requirement 2: analyze missing values (count + percentage) per column."""
    missing_counts = df.isna().sum()
    missing_percent = (df.isna().mean() * 100).round(2)
    missing_info = {
        col: {
            "missing_count": int(missing_counts[col]),
            "missing_percentage": float(missing_percent[col]),
        }
        for col in df.columns
    }
    logger.info("Missing value analysis: %s", missing_info)
    return missing_info


def analyze_numeric_features(df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Dict[str, float]]:
    """Requirement 3: analyze central tendency and spread of numeric features."""
    analysis: Dict[str, Dict[str, float]] = {}
    for col in numeric_cols:
        series = df[col]
        analysis[col] = {
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
        }
    logger.info("Numeric feature analysis completed for: %s", numeric_cols)
    return analysis


def analyze_categorical_features(df: pd.DataFrame, categorical_cols: List[str]) -> Dict[str, Dict[str, Any]]:
    """Requirement 4: analyze cardinality and frequency of categorical features."""
    analysis: Dict[str, Dict[str, Any]] = {}
    for col in categorical_cols:
        mode_series = df[col].mode()
        analysis[col] = {
            "unique_values": int(df[col].nunique()),
            "most_frequent": mode_series.iloc[0] if not mode_series.empty else None,
            "value_counts": df[col].value_counts().to_dict(),
        }
    logger.info("Categorical feature analysis completed for: %s", categorical_cols)
    return analysis


def calculate_correlations(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """Requirement 5: compute the Pearson correlation matrix for numeric features."""
    analysis_cols = [c for c in numeric_cols if c not in ID_COLUMNS]
    correlation_matrix = df[analysis_cols].corr()
    logger.info("Correlation matrix computed for: %s", analysis_cols)
    return correlation_matrix


def analyze_categorical_numeric_relationships(
    df: pd.DataFrame, categorical_cols: List[str], numeric_cols: List[str]
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Requirement 6: mean of each numeric feature grouped by each categorical feature."""
    relationships: Dict[str, Dict[str, Dict[str, float]]] = {}
    analysis_cat_cols = [c for c in categorical_cols if c not in ID_COLUMNS]
    analysis_num_cols = [c for c in numeric_cols if c not in ID_COLUMNS]
    for cat_col in analysis_cat_cols:
        relationships[cat_col] = {
            num_col: df.groupby(cat_col, observed=True)[num_col].mean().round(4).to_dict()
            for num_col in analysis_num_cols
        }
    logger.info("Categorical-numeric relationships computed for: %s", analysis_cat_cols)
    return relationships


def perform_binning(
    df: pd.DataFrame,
    columns_to_bin: List[str] | None = None,
    bins: int = 3,
    labels: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Requirement 7: bin selected numeric features into Low/Medium/High levels."""
    columns_to_bin = columns_to_bin or ["Tool wear [min]", "Torque [Nm]"]
    labels = labels or ["Low", "Medium", "High"]
    df = df.copy()
    binning_info: Dict[str, Any] = {}

    for col in columns_to_bin:
        if col not in df.columns:
            continue
        binned_col = f"{col}_bin"
        df[binned_col], bin_edges = pd.cut(df[col], bins=bins, labels=labels, retbins=True)
        binning_info[col] = {
            "bin_column": binned_col,
            "bin_edges": [round(float(edge), 4) for edge in bin_edges],
        }

    logger.info("Binning applied to: %s", list(binning_info.keys()))
    return df, binning_info


def perform_encoding(
    df: pd.DataFrame, categorical_cols: List[str]
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """Requirement 8: label-encode categorical variables for correlation/importance analysis."""
    df = df.copy()
    encoding_info: Dict[str, Dict[str, int]] = {}
    analysis_cols = [c for c in categorical_cols if c not in ID_COLUMNS]

    for col in analysis_cols:
        encoder = LabelEncoder()
        df[f"{col}_encoded"] = encoder.fit_transform(df[col].astype(str))
        encoding_info[col] = {
            category: int(code)
            for category, code in zip(encoder.classes_, encoder.transform(encoder.classes_))
        }

    logger.info("Encoding applied to: %s", list(encoding_info.keys()))
    return df, encoding_info


def calculate_feature_importance(
    df: pd.DataFrame, feature_cols: List[str], target_col: str
) -> Dict[str, float]:
    """Requirement 9: rank feature importance using a Random Forest classifier.

    ID, target, and failure-mode leakage columns must already be excluded
    from ``feature_cols`` by the caller so the ranking reflects genuine
    predictive sensor features.
    """
    if not feature_cols or target_col not in df.columns:
        logger.warning("Skipping feature importance: target or features unavailable.")
        return {}

    features = df[feature_cols].fillna(0)
    target = df[target_col]

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(features, target)

    scores = {col: float(score) for col, score in zip(feature_cols, model.feature_importances_)}
    scores = dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))
    logger.info("Feature importance scores: %s", scores)
    return scores


def perform_univariate_analysis(
    df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]
) -> Dict[str, Any]:
    """Requirement 10: single-variable distribution shape analysis."""
    summary: Dict[str, Any] = {}
    for col in [c for c in numeric_cols if c not in ID_COLUMNS]:
        series = df[col]
        summary[col] = {
            "skewness": round(float(series.skew()), 4),
            "kurtosis": round(float(series.kurt()), 4),
        }
    for col in categorical_cols:
        summary[col] = {"unique_values": int(df[col].nunique())}
    logger.info("Univariate analysis completed for %d columns", len(summary))
    return summary


def perform_bivariate_analysis(
    df: pd.DataFrame, target_col: str | None, numeric_cols: List[str]
) -> Dict[str, Any]:
    """Requirement 11: pairwise relationships between key operational variables."""
    summary: Dict[str, Any] = {}
    analysis_cols = [c for c in numeric_cols if c not in ID_COLUMNS]

    if target_col and target_col in df.columns:
        summary["correlation_with_target"] = (
            df[analysis_cols].corrwith(df[target_col]).round(4).dropna().to_dict()
        )

    if {"Torque [Nm]", "Rotational speed [rpm]"}.issubset(df.columns):
        summary["torque_vs_rotational_speed_corr"] = round(
            float(df["Torque [Nm]"].corr(df["Rotational speed [rpm]"])), 4
        )

    if {"Air temperature [K]", "Process temperature [K]"}.issubset(df.columns):
        summary["air_vs_process_temperature_corr"] = round(
            float(df["Air temperature [K]"].corr(df["Process temperature [K]"])), 4
        )

    if target_col and "Tool wear [min]" in df.columns and target_col in df.columns:
        summary["tool_wear_mean_by_failure"] = (
            df.groupby(target_col, observed=True)["Tool wear [min]"].mean().round(4).to_dict()
        )

    logger.info("Bivariate analysis summary: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# Visualization functions (one per required chart)
# ---------------------------------------------------------------------------
def plot_numeric_histograms(df: pd.DataFrame, numeric_cols: List[str], charts_dir: Path) -> str:
    """Grid of histograms for every numeric feature."""
    cols = [c for c in numeric_cols if c not in ID_COLUMNS]
    n_cols = 3
    n_rows = math.ceil(len(cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    for ax, col in zip(axes, cols):
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
    for ax in axes[len(cols):]:
        ax.axis("off")

    fig.suptitle("Numeric Feature Histograms", fontsize=16)
    fig.tight_layout()
    path = charts_dir / "numeric_feature_histograms.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved numeric feature histograms to: %s", path)
    return str(path)


def plot_boxplots(df: pd.DataFrame, numeric_cols: List[str], charts_dir: Path) -> str:
    """Grid of box plots for every numeric feature (visual outlier check)."""
    cols = [c for c in numeric_cols if c not in ID_COLUMNS]
    n_cols = 3
    n_rows = math.ceil(len(cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    for ax, col in zip(axes, cols):
        sns.boxplot(y=df[col], ax=ax, color="lightsalmon")
        ax.set_title(f"Boxplot of {col}")
        ax.set_ylabel(col)
    for ax in axes[len(cols):]:
        ax.axis("off")

    fig.suptitle("Boxplots of Numeric Features (Outlier Detection)", fontsize=16)
    fig.tight_layout()
    path = charts_dir / "boxplots_numeric_features.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved numeric feature boxplots to: %s", path)
    return str(path)


def plot_correlation_heatmap(correlation_matrix: pd.DataFrame, charts_dir: Path) -> str:
    """Heatmap of the numeric feature correlation matrix."""
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features")
    path = charts_dir / "correlation_heatmap.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved correlation heatmap to: %s", path)
    return str(path)


def plot_failure_distribution(df: pd.DataFrame, target_col: str, charts_dir: Path) -> str:
    """Bar chart of overall machine failure counts."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.countplot(x=df[target_col], hue=df[target_col], palette="Set2", legend=False, ax=ax)
    ax.set_title("Machine Failure Distribution")
    ax.set_xlabel("Machine Failure (0 = No Failure, 1 = Failure)")
    ax.set_ylabel("Count")
    path = charts_dir / "failure_distribution.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved failure distribution chart to: %s", path)
    return str(path)


def plot_failure_by_type(df: pd.DataFrame, type_col: str, target_col: str, charts_dir: Path) -> str:
    """Grouped bar chart of failures broken down by machine type."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(x=df[type_col], hue=df[target_col], palette="Set1", ax=ax)
    ax.set_title("Failure Distribution by Machine Type")
    ax.set_xlabel("Machine Type")
    ax.set_ylabel("Count")
    ax.legend(title="Machine Failure", labels=["No Failure", "Failure"])
    path = charts_dir / "failure_distribution_by_type.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved failure distribution by type chart to: %s", path)
    return str(path)


def plot_failure_by_operational_parameter(
    df: pd.DataFrame, binned_col: str, target_col: str, charts_dir: Path
) -> str:
    """Bar chart of failure rate across bins of an operational parameter."""
    failure_rate = df.groupby(binned_col, observed=True)[target_col].mean().sort_index()
    parameter_name = binned_col.replace("_bin", "")

    fig, ax = plt.subplots(figsize=(7, 5))
    failure_rate.plot(kind="bar", color="indianred", ax=ax)
    ax.set_title(f"Failure Rate by {parameter_name} Level")
    ax.set_xlabel(parameter_name)
    ax.set_ylabel("Failure Rate")
    path = charts_dir / "failure_by_operational_parameter.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved failure-by-operational-parameter chart to: %s", path)
    return str(path)


def plot_torque_vs_rotational_speed(df: pd.DataFrame, target_col: str | None, charts_dir: Path) -> str:
    """Interactive Plotly scatter of torque vs rotational speed, colored by failure status."""
    fig = px.scatter(
        df,
        x="Rotational speed [rpm]",
        y="Torque [Nm]",
        color=df[target_col].astype(str) if target_col and target_col in df.columns else None,
        title="Torque vs Rotational Speed by Failure Status",
        labels={
            "Rotational speed [rpm]": "Rotational Speed (rpm)",
            "Torque [Nm]": "Torque (Nm)",
            "color": "Machine Failure",
        },
    )
    path = charts_dir / "torque_vs_rotational_speed.html"
    fig.write_html(str(path))
    logger.info("Saved torque vs rotational speed chart to: %s", path)
    return str(path)


def plot_temperature_analysis(df: pd.DataFrame, target_col: str | None, charts_dir: Path) -> str:
    """Scatter plot of air vs process temperature, colored by failure status."""
    fig, ax = plt.subplots(figsize=(7, 5))
    color_values = df[target_col] if target_col and target_col in df.columns else "steelblue"
    scatter = ax.scatter(
        df["Air temperature [K]"], df["Process temperature [K]"],
        c=color_values, cmap="coolwarm", alpha=0.6,
    )
    ax.set_title("Air Temperature vs Process Temperature")
    ax.set_xlabel("Air Temperature (K)")
    ax.set_ylabel("Process Temperature (K)")
    if target_col and target_col in df.columns:
        legend = ax.legend(*scatter.legend_elements(), title="Machine Failure")
        ax.add_artist(legend)
    path = charts_dir / "temperature_analysis.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved temperature analysis chart to: %s", path)
    return str(path)


def plot_tool_wear_vs_failure(df: pd.DataFrame, target_col: str, charts_dir: Path) -> str:
    """Box plot of tool wear grouped by machine failure status."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(
        x=df[target_col], y=df["Tool wear [min]"], hue=df[target_col],
        palette="Set3", legend=False, ax=ax,
    )
    ax.set_title("Tool Wear Distribution by Machine Failure")
    ax.set_xlabel("Machine Failure (0 = No Failure, 1 = Failure)")
    ax.set_ylabel("Tool Wear (min)")
    path = charts_dir / "tool_wear_vs_failure.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved tool wear vs failure chart to: %s", path)
    return str(path)


def plot_feature_importance(importance_scores: Dict[str, float], charts_dir: Path) -> str:
    """Horizontal bar chart ranking feature importance."""
    sorted_items = sorted(importance_scores.items(), key=lambda kv: kv[1], reverse=True)
    features = [k for k, _ in sorted_items]
    scores = [v for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(8, max(4, len(features) * 0.4)))
    ax.barh(features, scores, color="seagreen")
    ax.invert_yaxis()
    ax.set_title("Feature Importance (Random Forest)")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    path = charts_dir / "feature_importance.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved feature importance chart to: %s", path)
    return str(path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, str]]:
    """Run the full exploratory data analysis workflow.

    Parameters
    ----------
    df:
        The dataset to analyze (typically the ingested AI4I 2020 dataset).

    Returns
    -------
    tuple
        ``(analyzed_df, report, chart_paths)`` where ``analyzed_df`` includes
        the binning/encoding columns added during analysis, ``report`` is a
        JSON-serializable summary of every EDA activity, and ``chart_paths``
        maps chart names to their saved file paths.

    Raises
    ------
    EDAError
        If EDA fails for any reason.
    """
    _configure_logging()

    run_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat(timespec="seconds")
    logger.info("Starting exploratory data analysis | run_id=%s | timestamp=%s", run_id, timestamp)

    try:
        if df is None or df.empty:
            raise EDAError("Input DataFrame is missing or empty.")

        working_df = df.copy(deep=True)

        # Requirements 1-2
        summary_stats = calculate_summary_statistics(working_df)
        missing_info = analyze_missing_values(working_df)

        # Requirements 3-4
        numeric_cols, categorical_cols = identify_column_types(working_df)
        numeric_analysis = analyze_numeric_features(working_df, numeric_cols)
        categorical_analysis = analyze_categorical_features(working_df, categorical_cols)

        # Requirements 5-6
        correlation_matrix = calculate_correlations(working_df, numeric_cols)
        cat_numeric_relationships = analyze_categorical_numeric_relationships(
            working_df, categorical_cols, numeric_cols
        )

        # Requirement 7
        working_df, binning_info = perform_binning(working_df)

        # Requirement 8
        working_df, encoding_info = perform_encoding(working_df, categorical_cols)

        # Requirement 9: exclude IDs/target/leakage columns for a meaningful ranking
        target_present = TARGET_COLUMN if TARGET_COLUMN in working_df.columns else None
        leakage_cols_present = [c for c in LEAKAGE_COLUMNS if c in working_df.columns]
        id_cols_present = [c for c in ID_COLUMNS if c in working_df.columns]
        excluded = set(id_cols_present + leakage_cols_present + ([target_present] if target_present else []))
        encoded_feature_cols = [f"{c}_encoded" for c in encoding_info]
        importance_feature_cols = [c for c in numeric_cols if c not in excluded] + encoded_feature_cols

        feature_importance: Dict[str, float] = {}
        if target_present:
            feature_importance = calculate_feature_importance(
                working_df, importance_feature_cols, target_present
            )

        # Requirements 10-11
        univariate_summary = perform_univariate_analysis(working_df, numeric_cols, categorical_cols)
        bivariate_summary = perform_bivariate_analysis(working_df, target_present, numeric_cols)

        # Required visualizations
        charts_dir = config.CHARTS_DIR
        charts_dir.mkdir(parents=True, exist_ok=True)
        chart_paths: Dict[str, str] = {
            "numeric_histograms": plot_numeric_histograms(working_df, numeric_cols, charts_dir),
            "boxplots": plot_boxplots(working_df, numeric_cols, charts_dir),
            "correlation_heatmap": plot_correlation_heatmap(correlation_matrix, charts_dir),
        }

        if target_present:
            chart_paths["failure_distribution"] = plot_failure_distribution(
                working_df, target_present, charts_dir
            )

        if "Type" in working_df.columns and target_present:
            chart_paths["failure_by_type"] = plot_failure_by_type(
                working_df, "Type", target_present, charts_dir
            )

        tool_wear_bin_col = binning_info.get("Tool wear [min]", {}).get("bin_column")
        if tool_wear_bin_col and target_present:
            chart_paths["failure_by_operational_parameter"] = plot_failure_by_operational_parameter(
                working_df, tool_wear_bin_col, target_present, charts_dir
            )

        if {"Torque [Nm]", "Rotational speed [rpm]"}.issubset(working_df.columns):
            chart_paths["torque_vs_rotational_speed"] = plot_torque_vs_rotational_speed(
                working_df, target_present, charts_dir
            )

        if {"Air temperature [K]", "Process temperature [K]"}.issubset(working_df.columns):
            chart_paths["temperature_analysis"] = plot_temperature_analysis(
                working_df, target_present, charts_dir
            )

        if "Tool wear [min]" in working_df.columns and target_present:
            chart_paths["tool_wear_vs_failure"] = plot_tool_wear_vs_failure(
                working_df, target_present, charts_dir
            )

        if feature_importance:
            chart_paths["feature_importance"] = plot_feature_importance(feature_importance, charts_dir)

        # Requirement: generate the EDA summary report
        report: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp": timestamp,
            "dataset_shape": list(working_df.shape),
            "summary_statistics": summary_stats.to_dict(),
            "missing_values": missing_info,
            "numeric_feature_analysis": numeric_analysis,
            "categorical_feature_analysis": categorical_analysis,
            "correlation_matrix": correlation_matrix.round(4).to_dict(),
            "categorical_numeric_relationships": cat_numeric_relationships,
            "binning_info": binning_info,
            "encoding_info": encoding_info,
            "feature_importance": feature_importance,
            "univariate_analysis": univariate_summary,
            "bivariate_analysis": bivariate_summary,
            "chart_paths": chart_paths,
        }

        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        config.EDA_REPORT_PATH.write_text(
            json.dumps(_sanitize_for_json(report), indent=2, default=str), encoding="utf-8"
        )
        logger.info("EDA report saved to: %s", config.EDA_REPORT_PATH)

        logger.info("Exploratory data analysis completed successfully | run_id=%s", run_id)
        return working_df, report, chart_paths

    except EDAError as exc:
        logger.error("EDA failed | run_id=%s | reason=%s", run_id, exc)
        raise
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure gracefully
        logger.error("Unexpected EDA error | run_id=%s | reason=%s", run_id, exc)
        raise EDAError(f"Unexpected error during EDA: {exc}") from exc


if __name__ == "__main__":
    input_df = pd.read_csv(config.PROCESSED_DATASET_PATH)
    run_eda(input_df)
