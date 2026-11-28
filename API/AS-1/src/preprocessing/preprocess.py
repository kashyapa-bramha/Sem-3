"""Data preprocessing module.

Cleans and transforms the ingested AI4I 2020 Predictive Maintenance Dataset:
missing-value handling, duplicate removal, outlier detection, feature
scaling, and categorical encoding. Produces a cleaned DataFrame, a JSON
preprocessing report, and the fitted transformation objects so the same
transformations can be reused downstream (modeling, API, dashboard).

Designed to be imported and reused by the DataOps pipeline
(``src/pipeline/maintenance_pipeline.py``) as well as executed standalone.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Make the project root (AS-1) importable so `config` resolves regardless
# of whether this module is run as a script or imported as part of `src`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402 (import must follow sys.path setup above)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AI4I 2020 dataset schema knowledge, used to avoid data leakage:
# - ID_COLUMNS are identifiers, not predictive features.
# - TARGET_COLUMN is the prediction target and must never be scaled.
# - LEAKAGE_COLUMNS are failure-mode flags that directly determine the
#   target, so they are excluded from feature scaling/encoding.
# ---------------------------------------------------------------------------
ID_COLUMNS = ["UDI", "Product ID"]
TARGET_COLUMN = "Machine failure"
LEAKAGE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


class DataPreprocessingError(Exception):
    """Raised when the dataset cannot be preprocessed."""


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


def get_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for all columns."""
    stats = df.describe(include="all")
    logger.info("Descriptive statistics:\n%s", stats.to_string())
    return stats


def check_missing_values(df: pd.DataFrame) -> Dict[str, int]:
    """Return the missing-value count for every column."""
    missing_counts = df.isna().sum().to_dict()
    logger.info("Missing value counts: %s", missing_counts)
    return missing_counts


def missing_value_percentage(df: pd.DataFrame) -> Dict[str, float]:
    """Return the percentage of missing values for every column."""
    percentages = (df.isna().mean() * 100).round(2).to_dict()
    logger.info("Missing value percentages: %s", percentages)
    return percentages


def identify_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Split columns into numeric and categorical groups based on dtype."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "str"]).columns.tolist()
    logger.info("Numeric columns: %s", numeric_cols)
    logger.info("Categorical columns: %s", categorical_cols)
    return numeric_cols, categorical_cols


def impute_numeric_missing(
    df: pd.DataFrame, numeric_cols: List[str]
) -> Tuple[pd.DataFrame, List[str]]:
    """Impute missing numeric values using the median (robust to outliers)."""
    cols_with_missing = [c for c in numeric_cols if df[c].isna().any()]
    if not cols_with_missing:
        logger.info("No missing numeric values detected; skipping imputation.")
        return df, cols_with_missing

    imputer = SimpleImputer(strategy="median")
    df[cols_with_missing] = imputer.fit_transform(df[cols_with_missing])
    logger.info("Imputed missing numeric values (median strategy) in: %s", cols_with_missing)
    return df, cols_with_missing


def impute_categorical_missing(
    df: pd.DataFrame, categorical_cols: List[str]
) -> Tuple[pd.DataFrame, List[str]]:
    """Impute missing categorical values using the most frequent category."""
    cols_with_missing = [c for c in categorical_cols if df[c].isna().any()]
    if not cols_with_missing:
        logger.info("No missing categorical values detected; skipping imputation.")
        return df, cols_with_missing

    imputer = SimpleImputer(strategy="most_frequent")
    df[cols_with_missing] = imputer.fit_transform(df[cols_with_missing])
    logger.info("Imputed missing categorical values (mode strategy) in: %s", cols_with_missing)
    return df, cols_with_missing


def detect_duplicates(df: pd.DataFrame) -> int:
    """Return the number of duplicate rows in the dataset."""
    duplicate_count = int(df.duplicated().sum())
    logger.info("Duplicate rows detected: %d", duplicate_count)
    return duplicate_count


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove duplicate rows and report how many were removed."""
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = rows_before - len(df)
    logger.info("Duplicate rows removed: %d", removed)
    return df, removed


def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Dict[str, Any]]:
    """Identify outliers in numeric columns using the IQR method.

    Outliers are only flagged/reported, not removed: in predictive
    maintenance, extreme sensor readings often represent genuine failure
    signals rather than data errors.
    """
    outlier_summary: Dict[str, Dict[str, Any]] = {}
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
        outlier_summary[col] = {
            "lower_bound": round(float(lower_bound), 4),
            "upper_bound": round(float(upper_bound), 4),
            "outlier_count": outlier_count,
        }
    logger.info("Outlier summary (IQR method): %s", outlier_summary)
    return outlier_summary


def scale_numeric_features(
    df: pd.DataFrame, columns_to_scale: List[str]
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Standardize numeric feature columns (zero mean, unit variance)."""
    scaler = StandardScaler()
    if columns_to_scale:
        df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
        logger.info("Scaled numeric columns with StandardScaler: %s", columns_to_scale)
    else:
        logger.info("No numeric columns eligible for scaling.")
    return df, scaler


def encode_categorical_features(
    df: pd.DataFrame, categorical_cols: List[str]
) -> Tuple[pd.DataFrame, OneHotEncoder, List[str]]:
    """One-hot encode categorical feature columns."""
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older scikit-learn versions use `sparse`
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    if not categorical_cols:
        logger.info("No categorical columns eligible for encoding.")
        return df, encoder, []

    encoded_array = encoder.fit_transform(df[categorical_cols])
    encoded_columns = list(encoder.get_feature_names_out(categorical_cols))
    encoded_df = pd.DataFrame(encoded_array, columns=encoded_columns, index=df.index)

    df = pd.concat([df.drop(columns=categorical_cols), encoded_df], axis=1)
    logger.info("Encoded categorical columns %s into: %s", categorical_cols, encoded_columns)
    return df, encoder, encoded_columns


def _json_safe_report(report: Dict[str, Any]) -> str:
    """Serialize the report to JSON, converting any non-native types to strings."""
    return json.dumps(report, indent=2, default=str)


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Clean, transform, and persist the predictive maintenance dataset.

    Parameters
    ----------
    df:
        The ingested dataset to preprocess.

    Returns
    -------
    tuple
        ``(cleaned_df, report, transformation_info)`` where ``report`` is a
        JSON-serializable summary of every preprocessing activity and
        ``transformation_info`` holds the fitted transformers and column
        metadata needed to replay the same transformations later.

    Raises
    ------
    DataPreprocessingError
        If preprocessing fails for any reason.
    """
    _configure_logging()

    run_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat(timespec="seconds")
    logger.info("Starting data preprocessing | run_id=%s | timestamp=%s", run_id, timestamp)

    try:
        if df is None or df.empty:
            raise DataPreprocessingError("Input DataFrame is missing or empty.")

        # Requirement 16: preserve the original, untouched dataset for comparison
        original_df = df.copy(deep=True)
        working_df = df.copy(deep=True)

        # Requirements 2-4: descriptive stats + missing value diagnostics
        descriptive_stats = get_descriptive_statistics(working_df)
        missing_counts = check_missing_values(working_df)
        missing_pct = missing_value_percentage(working_df)

        # Requirement 5: identify numeric vs categorical columns
        numeric_cols, categorical_cols = identify_column_types(working_df)

        # Requirements 6-7: impute missing numeric/categorical values
        working_df, numeric_imputed_cols = impute_numeric_missing(working_df, numeric_cols)
        working_df, categorical_imputed_cols = impute_categorical_missing(working_df, categorical_cols)

        # Requirement 8: display all column data types
        dtypes = working_df.dtypes.astype(str).to_dict()
        logger.info("Column data types: %s", dtypes)

        # Requirements 9-10: duplicate detection and removal
        duplicate_count = detect_duplicates(working_df)
        working_df, duplicates_removed = remove_duplicates(working_df)

        # Columns excluded from scaling/encoding to avoid leakage and
        # meaningless transformations of IDs/target/failure-mode flags
        id_cols_present = [c for c in ID_COLUMNS if c in working_df.columns]
        leakage_cols_present = [c for c in LEAKAGE_COLUMNS if c in working_df.columns]
        target_present = TARGET_COLUMN if TARGET_COLUMN in working_df.columns else None
        excluded_numeric = set(id_cols_present + leakage_cols_present + ([target_present] if target_present else []))
        scalable_numeric_cols = [c for c in numeric_cols if c not in excluded_numeric]
        encodable_categorical_cols = [c for c in categorical_cols if c not in id_cols_present]

        # Requirement 11: outlier detection on scalable numeric columns
        outliers = detect_outliers_iqr(working_df, scalable_numeric_cols)

        # Requirements 12-13: scale numeric features, excluding the target
        working_df, scaler = scale_numeric_features(working_df, scalable_numeric_cols)

        # Requirement 14: encode categorical features (IDs excluded, requirement 15)
        working_df, encoder, encoded_columns = encode_categorical_features(
            working_df, encodable_categorical_cols
        )

        # Requirement 17: save the processed dataset
        config.PREPROCESSED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        working_df.to_csv(config.PREPROCESSED_DATASET_PATH, index=False)
        logger.info("Preprocessed dataset saved to: %s", config.PREPROCESSED_DATASET_PATH)

        # Persist fitted transformers for reuse by modeling/inference
        joblib.dump(scaler, config.SCALER_PATH)
        joblib.dump(encoder, config.ENCODER_PATH)
        logger.info("Scaler saved to: %s", config.SCALER_PATH)
        logger.info("Encoder saved to: %s", config.ENCODER_PATH)

        # Requirement 18: generate and persist the preprocessing report
        report: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp": timestamp,
            "original_shape": list(original_df.shape),
            "final_shape": list(working_df.shape),
            "descriptive_statistics": descriptive_stats.to_dict(),
            "missing_values": missing_counts,
            "missing_value_percentage": missing_pct,
            "column_dtypes": dtypes,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "numeric_columns_imputed": numeric_imputed_cols,
            "categorical_columns_imputed": categorical_imputed_cols,
            "duplicate_rows_detected": duplicate_count,
            "duplicate_rows_removed": duplicates_removed,
            "outlier_summary": outliers,
            "scaled_columns": scalable_numeric_cols,
            "encoded_source_columns": encodable_categorical_cols,
            "encoded_output_columns": encoded_columns,
            "excluded_from_transformation": {
                "id_columns": id_cols_present,
                "target_column": target_present,
                "leakage_columns": leakage_cols_present,
            },
        }

        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        config.PREPROCESSING_REPORT_PATH.write_text(_json_safe_report(report), encoding="utf-8")
        logger.info("Preprocessing report saved to: %s", config.PREPROCESSING_REPORT_PATH)

        transformation_info: Dict[str, Any] = {
            "run_id": run_id,
            "scaler": scaler,
            "encoder": encoder,
            "scaled_columns": scalable_numeric_cols,
            "encoded_source_columns": encodable_categorical_cols,
            "encoded_output_columns": encoded_columns,
            "id_columns": id_cols_present,
            "target_column": target_present,
            "leakage_columns": leakage_cols_present,
            "original_dataframe": original_df,
            "artifact_paths": {
                "scaler": str(config.SCALER_PATH),
                "encoder": str(config.ENCODER_PATH),
                "processed_dataset": str(config.PREPROCESSED_DATASET_PATH),
                "report": str(config.PREPROCESSING_REPORT_PATH),
            },
        }

        logger.info("Data preprocessing completed successfully | run_id=%s", run_id)
        return working_df, report, transformation_info

    except DataPreprocessingError as exc:
        logger.error("Data preprocessing failed | run_id=%s | reason=%s", run_id, exc)
        raise
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure gracefully
        logger.error("Unexpected preprocessing error | run_id=%s | reason=%s", run_id, exc)
        raise DataPreprocessingError(f"Unexpected error during preprocessing: {exc}") from exc


if __name__ == "__main__":
    input_df = pd.read_csv(config.PROCESSED_DATASET_PATH)
    preprocess_data(input_df)
