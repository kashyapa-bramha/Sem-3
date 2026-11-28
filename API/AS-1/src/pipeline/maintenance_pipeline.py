"""DataOps pipeline for Predictive Maintenance & Component Failure Risk Analytics.

Orchestrates the full workflow with Prefect: ingestion, validation,
preprocessing, exploratory data analysis, feature-importance analysis,
model training/evaluation, and report generation. Every run is traceable
via a unique run ID, and start/end time, duration, status, records
processed, and errors are persisted to a JSON execution history file.

Run manually:
    python src/pipeline/maintenance_pipeline.py

Run on a 2-minute schedule (keeps the process alive and triggers Prefect runs):
    python src/pipeline/maintenance_pipeline.py serve
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
from prefect import flow, get_run_logger, task

# Make the project root (AS-1) importable so `config` resolves regardless
# of whether this module is run as a script or imported as part of `src`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402 (import must follow sys.path setup above)
from src.analysis.eda import run_eda  # noqa: E402
from src.ingestion.ingest_data import ingest_data  # noqa: E402
from src.modeling.train_model import train_and_evaluate_models  # noqa: E402
from src.preprocessing.preprocess import (  # noqa: E402
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    preprocess_data,
)

logger = logging.getLogger(__name__)

# Columns the ingested dataset must contain for the pipeline to proceed
EXPECTED_COLUMNS = set(
    ID_COLUMNS
    + ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
       "Torque [Nm]", "Tool wear [min]", TARGET_COLUMN]
    + LEAKAGE_COLUMNS
)


class PipelineValidationError(Exception):
    """Raised when the ingested dataset fails schema/quality validation."""


class PipelineExecutionError(Exception):
    """Raised when the DataOps pipeline fails to complete."""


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
# Tasks
# ---------------------------------------------------------------------------
@task(name="ingest-data", retries=2, retry_delay_seconds=5)
def ingestion_task() -> pd.DataFrame:
    """Step 1: ingest the raw dataset."""
    run_logger = get_run_logger()
    run_logger.info("Starting data ingestion task.")
    df = ingest_data()
    run_logger.info("Ingestion task complete: %d rows, %d columns.", df.shape[0], df.shape[1])
    return df


@task(name="validate-data", retries=1, retry_delay_seconds=5)
def validation_task(df: pd.DataFrame) -> Dict[str, Any]:
    """Step 2: validate schema and basic data quality before downstream processing."""
    run_logger = get_run_logger()

    missing_columns = EXPECTED_COLUMNS - set(df.columns)
    fully_null_columns = df.columns[df.isna().all()].tolist()
    validation_result = {
        "row_count": len(df),
        "column_count": df.shape[1],
        "missing_columns": sorted(missing_columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "fully_null_columns": fully_null_columns,
    }

    if df.empty or missing_columns or fully_null_columns:
        raise PipelineValidationError(f"Data validation failed: {validation_result}")

    run_logger.info("Data validation passed: %s", validation_result)
    return validation_result


@task(name="preprocess-data", retries=2, retry_delay_seconds=5)
def preprocessing_task(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Step 3: clean, scale, and encode the dataset for modeling."""
    run_logger = get_run_logger()
    run_logger.info("Starting data preprocessing task.")
    cleaned_df, report, _ = preprocess_data(df)
    run_logger.info("Preprocessing task complete. Final shape: %s", cleaned_df.shape)
    return cleaned_df, report


@task(name="exploratory-data-analysis", retries=2, retry_delay_seconds=5)
def eda_task(df: pd.DataFrame) -> Dict[str, Any]:
    """Step 4: run exploratory data analysis and generate charts/report."""
    run_logger = get_run_logger()
    run_logger.info("Starting exploratory data analysis task.")
    _, report, _ = run_eda(df)
    run_logger.info("EDA task complete.")
    return report


@task(name="feature-importance-analysis")
def feature_importance_task(eda_report: Dict[str, Any]) -> Dict[str, float]:
    """Step 5: surface the feature-importance ranking computed during EDA."""
    run_logger = get_run_logger()
    importance = eda_report.get("feature_importance", {})
    top_features = dict(list(importance.items())[:5])
    run_logger.info("Top predictive features: %s", top_features)
    return importance


@task(name="train-and-evaluate-models", retries=2, retry_delay_seconds=5)
def modeling_task(df: pd.DataFrame) -> Dict[str, Any]:
    """Step 6: train, evaluate, and persist the Logistic Regression and Random Forest models."""
    run_logger = get_run_logger()
    run_logger.info("Starting model training and evaluation task.")
    _, evaluation_report, _ = train_and_evaluate_models(df)
    run_logger.info("Modeling task complete. Best model: %s", evaluation_report.get("best_model"))
    return evaluation_report


@task(name="generate-pipeline-summary-report")
def reporting_task(
    eda_report: Dict[str, Any],
    evaluation_report: Dict[str, Any],
    run_id: str,
) -> str:
    """Step 7: consolidate stage reports/charts into a single pipeline summary report."""
    run_logger = get_run_logger()
    summary = {
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "preprocessing_report_path": str(config.PREPROCESSING_REPORT_PATH),
        "eda_report_path": str(config.EDA_REPORT_PATH),
        "model_evaluation_report_path": str(config.MODEL_EVALUATION_REPORT_PATH),
        "chart_paths": {
            **eda_report.get("chart_paths", {}),
            **evaluation_report.get("chart_paths", {}),
        },
        "best_model": evaluation_report.get("best_model"),
        "model_results": evaluation_report.get("model_results"),
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PIPELINE_SUMMARY_REPORT_PATH.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    run_logger.info("Pipeline summary report saved to: %s", config.PIPELINE_SUMMARY_REPORT_PATH)
    return str(config.PIPELINE_SUMMARY_REPORT_PATH)


@task(name="record-execution-metrics")
def record_execution_metrics_task(run_metrics: Dict[str, Any]) -> None:
    """Steps 8-9: append this run's execution metrics to the persistent JSON history."""
    run_logger = get_run_logger()

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    history = []
    if config.PIPELINE_RUN_HISTORY_PATH.exists():
        try:
            history = json.loads(config.PIPELINE_RUN_HISTORY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []

    history.append(run_metrics)
    config.PIPELINE_RUN_HISTORY_PATH.write_text(
        json.dumps(history, indent=2, default=str), encoding="utf-8"
    )
    run_logger.info("Execution metrics recorded to: %s", config.PIPELINE_RUN_HISTORY_PATH)


# ---------------------------------------------------------------------------
# Flow
# ---------------------------------------------------------------------------
@flow(name="predictive-maintenance-pipeline", log_prints=True)
def maintenance_pipeline_flow() -> Dict[str, Any]:
    """Run the full predictive maintenance DataOps pipeline end to end."""
    _configure_logging()

    run_id = str(uuid.uuid4())
    start_time = datetime.now()
    logger.info("=== Pipeline run started | run_id=%s | start_time=%s ===", run_id, start_time.isoformat())

    status = "SUCCESS"
    error_message: str | None = None
    records_processed = 0

    try:
        raw_df = ingestion_task()
        records_processed = len(raw_df)

        validation_task(raw_df)

        cleaned_df, _ = preprocessing_task(raw_df)

        eda_report = eda_task(raw_df)

        feature_importance_task(eda_report)

        evaluation_report = modeling_task(cleaned_df)

        reporting_task(eda_report, evaluation_report, run_id)

    except Exception as exc:  # noqa: BLE001 - any stage failure must be recorded, not silently dropped
        status = "FAILED"
        error_message = str(exc)
        logger.error("Pipeline run failed | run_id=%s | reason=%s", run_id, error_message)

    end_time = datetime.now()
    duration_seconds = round((end_time - start_time).total_seconds(), 3)

    run_metrics: Dict[str, Any] = {
        "run_id": run_id,
        "start_time": start_time.isoformat(timespec="seconds"),
        "end_time": end_time.isoformat(timespec="seconds"),
        "duration_seconds": duration_seconds,
        "status": status,
        "records_processed": records_processed,
        "error": error_message,
    }
    record_execution_metrics_task(run_metrics)

    logger.info(
        "=== Pipeline run finished | run_id=%s | status=%s | duration=%.3fs ===",
        run_id, status, duration_seconds,
    )

    if status == "FAILED":
        raise PipelineExecutionError(error_message)

    return run_metrics


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        # Keeps this process running and triggers a new flow run every 2 minutes
        maintenance_pipeline_flow.serve(
            name="predictive-maintenance-scheduled-pipeline",
            interval=120,
        )
    else:
        maintenance_pipeline_flow()
