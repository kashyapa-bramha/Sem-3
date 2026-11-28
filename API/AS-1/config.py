"""Central configuration module.

Defines every filesystem path used by the Predictive Maintenance &
Component Failure Risk Analytics application (raw/processed data, logs,
charts, reports, and model artifacts) and guarantees that all required
directories exist as soon as this module is imported.

Paths are built with pathlib so the project runs unchanged on Windows,
macOS, and Linux.
"""

from pathlib import Path

# Root directory of the project = the folder containing this file
BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Data directories
# ---------------------------------------------------------------------------
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Default dataset file locations (AI4I 2020 Predictive Maintenance Dataset)
RAW_DATASET_PATH = RAW_DATA_DIR / "ai4i2020.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "ai4i2020_processed.csv"
PREPROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "ai4i2020_preprocessed.csv"

# ---------------------------------------------------------------------------
# Artifact directories (outputs produced by the pipeline)
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
CHARTS_DIR = ARTIFACTS_DIR / "charts"

# Fitted preprocessing artifacts (persisted for reuse in modeling/inference)
SCALER_PATH = MODEL_DIR / "scaler.joblib"
ENCODER_PATH = MODEL_DIR / "encoder.joblib"
PREPROCESSING_REPORT_PATH = REPORTS_DIR / "preprocessing_report.json"
EDA_REPORT_PATH = REPORTS_DIR / "eda_report.json"

# Trained model artifacts
LOGISTIC_REGRESSION_MODEL_PATH = MODEL_DIR / "logistic_regression_model.joblib"
RANDOM_FOREST_MODEL_PATH = MODEL_DIR / "random_forest_model.joblib"
MODEL_FEATURE_SCALER_PATH = MODEL_DIR / "model_feature_scaler.joblib"
MODEL_EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.json"

# DataOps pipeline artifacts
PIPELINE_SUMMARY_REPORT_PATH = REPORTS_DIR / "pipeline_summary_report.json"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOGS_DIR = BASE_DIR / "logs"
PIPELINE_LOG_FILE = LOGS_DIR / "pipeline.log"
PIPELINE_RUN_HISTORY_PATH = LOGS_DIR / "pipeline_run_history.json"
API_LOG_FILE = LOGS_DIR / "api.log"

# All directories that must exist before any pipeline stage runs
REQUIRED_DIRECTORIES = (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    MODEL_DIR,
    REPORTS_DIR,
    CHARTS_DIR,
    LOGS_DIR,
)


def ensure_directories() -> None:
    """Create every required project directory if it does not already exist."""
    for directory in REQUIRED_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)


# Guarantee the folder structure exists as soon as config is imported
ensure_directories()
