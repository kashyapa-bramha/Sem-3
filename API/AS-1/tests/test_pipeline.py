"""Automated tests for the Predictive Maintenance DataOps application.

Uses small, deterministic synthetic datasets (mirroring the AI4I 2020
schema) instead of the real raw dataset file, so the suite is fast,
reproducible, and does not require ``data/raw/ai4i2020.csv`` to exist.

Run the tests:
    pytest tests/test_pipeline.py -v

Run with a short summary of slow tests:
    pytest tests/test_pipeline.py -v --durations=5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

# Make the project root (AS-1) importable so `config` and `src` resolve
# regardless of how pytest is invoked.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
import src.pipeline.maintenance_pipeline as pipeline_module  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from src.api.main import app  # noqa: E402
from src.ingestion.ingest_data import DataIngestionError, ingest_data  # noqa: E402
from src.modeling.train_model import select_features  # noqa: E402
from src.preprocessing.preprocess import (  # noqa: E402
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    check_missing_values,
    detect_duplicates,
    identify_column_types,
    missing_value_percentage,
    preprocess_data,
    remove_duplicates,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Small, deterministic synthetic dataset mirroring the AI4I 2020 schema."""
    n = 40
    types = (["L"] * 20) + (["M"] * 12) + (["H"] * 8)
    failures = ([1] * 12) + ([0] * 28)

    return pd.DataFrame({
        "UDI": list(range(1, n + 1)),
        "Product ID": [f"{t}{1000 + i}" for i, t in enumerate(types)],
        "Type": types,
        "Air temperature [K]": [295.0 + (i % 10) * 0.5 for i in range(n)],
        "Process temperature [K]": [305.0 + (i % 8) * 0.4 for i in range(n)],
        "Rotational speed [rpm]": [1300 + (i * 17) % 500 for i in range(n)],
        "Torque [Nm]": [20.0 + (i % 15) * 2.1 for i in range(n)],
        "Tool wear [min]": [(i * 7) % 220 for i in range(n)],
        "Machine failure": failures,
        "TWF": [1 if i < 5 else 0 for i in range(n)],
        "HDF": [1 if 5 <= i < 9 else 0 for i in range(n)],
        "PWF": [0] * n,
        "OSF": [0] * n,
        "RNF": [0] * n,
    })


@pytest.fixture
def sample_dataset_csv(tmp_path: Path, sample_dataframe: pd.DataFrame) -> Path:
    """Write the synthetic dataset to a temporary CSV file (stands in for the raw dataset)."""
    csv_path = tmp_path / "sample_raw.csv"
    sample_dataframe.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def api_client() -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1-3: Dataset ingestion, loading, row count
# ---------------------------------------------------------------------------
def test_ingest_data_loads_and_returns_dataframe(tmp_path, sample_dataset_csv, sample_dataframe):
    """Requirements 1-2: ingestion loads the CSV into a DataFrame and persists a snapshot."""
    processed_path = tmp_path / "ingested_processed.csv"

    df = ingest_data(raw_path=sample_dataset_csv, processed_path=processed_path)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == list(sample_dataframe.columns)
    assert processed_path.exists()


def test_ingest_data_row_count_matches_source(tmp_path, sample_dataset_csv, sample_dataframe):
    """Requirement 3: ingestion preserves the exact row count of the source file."""
    processed_path = tmp_path / "ingested_processed.csv"

    df = ingest_data(raw_path=sample_dataset_csv, processed_path=processed_path)

    assert len(df) == len(sample_dataframe)


def test_ingest_data_missing_file_raises_error(tmp_path):
    """Ingestion fails gracefully (via a custom exception) when the raw file is missing."""
    missing_path = tmp_path / "does_not_exist.csv"
    processed_path = tmp_path / "processed.csv"

    with pytest.raises(DataIngestionError):
        ingest_data(raw_path=missing_path, processed_path=processed_path)


# ---------------------------------------------------------------------------
# 4: Missing-value analysis
# ---------------------------------------------------------------------------
def test_missing_value_analysis(sample_dataframe):
    """Requirement 4: missing-value counts and percentages are computed correctly."""
    df = sample_dataframe.copy()
    df.loc[0:3, "Air temperature [K]"] = None  # 4 missing numeric values
    df.loc[0, "Type"] = None  # 1 missing categorical value

    missing_counts = check_missing_values(df)
    missing_percent = missing_value_percentage(df)

    assert missing_counts["Air temperature [K]"] == 4
    assert missing_counts["Type"] == 1
    assert missing_percent["Air temperature [K]"] == round(4 / len(df) * 100, 2)


# ---------------------------------------------------------------------------
# 5: Preprocessing output
# ---------------------------------------------------------------------------
def test_preprocessing_output(monkeypatch, tmp_path, sample_dataframe):
    """Requirement 5: preprocess_data returns a cleaned DataFrame, report, and transformation info."""
    monkeypatch.setattr(config, "PREPROCESSED_DATASET_PATH", tmp_path / "preprocessed.csv")
    monkeypatch.setattr(config, "SCALER_PATH", tmp_path / "scaler.joblib")
    monkeypatch.setattr(config, "ENCODER_PATH", tmp_path / "encoder.joblib")
    monkeypatch.setattr(config, "PREPROCESSING_REPORT_PATH", tmp_path / "preprocessing_report.json")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path)

    cleaned_df, report, transformation_info = preprocess_data(sample_dataframe)

    assert isinstance(cleaned_df, pd.DataFrame)
    assert "missing_values" in report
    assert "duplicate_rows_removed" in report
    assert "scaler" in transformation_info
    assert "encoder" in transformation_info
    assert (tmp_path / "preprocessed.csv").exists()
    assert (tmp_path / "preprocessing_report.json").exists()


# ---------------------------------------------------------------------------
# 6: Duplicate removal
# ---------------------------------------------------------------------------
def test_duplicate_removal(sample_dataframe):
    """Requirement 6: duplicate rows are detected and removed, with an accurate count."""
    df_with_duplicates = pd.concat([sample_dataframe, sample_dataframe.iloc[[0, 1]]], ignore_index=True)

    duplicate_count = detect_duplicates(df_with_duplicates)
    cleaned_df, removed_count = remove_duplicates(df_with_duplicates)

    assert duplicate_count == 2
    assert removed_count == 2
    assert len(cleaned_df) == len(sample_dataframe)
    assert cleaned_df.duplicated().sum() == 0


# ---------------------------------------------------------------------------
# 7: Data type handling
# ---------------------------------------------------------------------------
def test_data_type_handling(sample_dataframe):
    """Requirement 7: numeric and categorical columns are correctly separated by dtype."""
    numeric_cols, categorical_cols = identify_column_types(sample_dataframe)

    assert "Torque [Nm]" in numeric_cols
    assert "Tool wear [min]" in numeric_cols
    assert "Type" in categorical_cols
    assert "Product ID" in categorical_cols
    assert "Type" not in numeric_cols


# ---------------------------------------------------------------------------
# 8: Feature engineering
# ---------------------------------------------------------------------------
def test_feature_engineering_excludes_leakage_and_encodes_type(sample_dataframe):
    """Requirement 8: feature selection excludes IDs/leakage/target and encodes machine type."""
    X, y, feature_cols = select_features(sample_dataframe)

    for excluded_col in ID_COLUMNS + LEAKAGE_COLUMNS + [TARGET_COLUMN]:
        assert excluded_col not in feature_cols

    type_dummy_cols = [c for c in feature_cols if c.startswith("Type_")]
    assert type_dummy_cols, "Expected one-hot encoded 'Type_*' columns in the feature set"
    assert list(y) == list(sample_dataframe[TARGET_COLUMN])


# ---------------------------------------------------------------------------
# 9: Pipeline execution
# ---------------------------------------------------------------------------
def test_pipeline_execution(monkeypatch, tmp_path, sample_dataframe):
    """Requirement 9: the full DataOps pipeline runs end to end and records execution metrics.

    Ingestion is stubbed to return the synthetic DataFrame directly (no file
    I/O), so this test never touches the original dataset file while still
    exercising every real pipeline stage: validation, preprocessing, EDA,
    feature-importance analysis, modeling, reporting, and metrics recording.
    """
    charts_dir = tmp_path / "charts"
    reports_dir = tmp_path / "reports"
    models_dir = tmp_path / "models"
    logs_dir = tmp_path / "logs"
    for directory in (charts_dir, reports_dir, models_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(pipeline_module, "ingest_data", lambda: sample_dataframe.copy())

    monkeypatch.setattr(config, "CHARTS_DIR", charts_dir)
    monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(config, "MODEL_DIR", models_dir)
    monkeypatch.setattr(config, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(config, "PIPELINE_LOG_FILE", logs_dir / "pipeline.log")
    monkeypatch.setattr(config, "SCALER_PATH", models_dir / "scaler.joblib")
    monkeypatch.setattr(config, "ENCODER_PATH", models_dir / "encoder.joblib")
    monkeypatch.setattr(config, "PREPROCESSED_DATASET_PATH", tmp_path / "preprocessed.csv")
    monkeypatch.setattr(config, "PREPROCESSING_REPORT_PATH", reports_dir / "preprocessing_report.json")
    monkeypatch.setattr(config, "EDA_REPORT_PATH", reports_dir / "eda_report.json")
    monkeypatch.setattr(config, "LOGISTIC_REGRESSION_MODEL_PATH", models_dir / "logistic_regression_model.joblib")
    monkeypatch.setattr(config, "RANDOM_FOREST_MODEL_PATH", models_dir / "random_forest_model.joblib")
    monkeypatch.setattr(config, "MODEL_FEATURE_SCALER_PATH", models_dir / "model_feature_scaler.joblib")
    monkeypatch.setattr(config, "MODEL_EVALUATION_REPORT_PATH", reports_dir / "model_evaluation_report.json")
    monkeypatch.setattr(config, "PIPELINE_SUMMARY_REPORT_PATH", reports_dir / "pipeline_summary_report.json")
    monkeypatch.setattr(config, "PIPELINE_RUN_HISTORY_PATH", logs_dir / "pipeline_run_history.json")

    result = pipeline_module.maintenance_pipeline_flow()

    assert result["status"] == "SUCCESS"
    assert result["records_processed"] == len(sample_dataframe)
    assert result["error"] is None
    assert config.PIPELINE_RUN_HISTORY_PATH.exists()
    assert config.PIPELINE_SUMMARY_REPORT_PATH.exists()
    assert config.MODEL_EVALUATION_REPORT_PATH.exists()


# ---------------------------------------------------------------------------
# 10-12: API endpoints
# ---------------------------------------------------------------------------
def test_api_health_endpoint(api_client):
    """Requirement 10: the /health endpoint reports a healthy status."""
    response = api_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert "timestamp" in body


def test_api_dataset_endpoint(monkeypatch, tmp_path, api_client, sample_dataframe):
    """Requirement 11: the /dataset endpoint reports record/column counts from the ingested file."""
    dataset_path = tmp_path / "ingested_processed.csv"
    sample_dataframe.to_csv(dataset_path, index=False)
    monkeypatch.setattr(config, "PROCESSED_DATASET_PATH", dataset_path)

    response = api_client.get("/dataset")

    assert response.status_code == 200
    body = response.json()
    assert body["record_count"] == len(sample_dataframe)
    assert body["column_count"] == sample_dataframe.shape[1]
    assert body["dataset_path"] == str(dataset_path)


def test_api_dataset_endpoint_missing_file_returns_404(monkeypatch, tmp_path, api_client):
    """The /dataset endpoint responds with 404 when the dataset has not been ingested yet."""
    monkeypatch.setattr(config, "PROCESSED_DATASET_PATH", tmp_path / "does_not_exist.csv")

    response = api_client.get("/dataset")

    assert response.status_code == 404


def test_api_failure_summary_endpoint(monkeypatch, tmp_path, api_client):
    """Requirement 12: the /analytics/failure-summary endpoint surfaces EDA/model report data."""
    eda_report = {
        "bivariate_analysis": {
            "correlation_with_target": {"Torque [Nm]": 0.35, TARGET_COLUMN: 1.0},
            "tool_wear_mean_by_failure": {"0": 90.0, "1": 180.0},
        },
        "categorical_numeric_relationships": {
            "Type": {TARGET_COLUMN: {"L": 0.4, "M": 0.2, "H": 0.1}}
        },
    }
    evaluation_report = {"class_distribution": {"0": 0.7, "1": 0.3}}

    eda_path = tmp_path / "eda_report.json"
    model_path = tmp_path / "model_evaluation_report.json"
    eda_path.write_text(json.dumps(eda_report), encoding="utf-8")
    model_path.write_text(json.dumps(evaluation_report), encoding="utf-8")

    monkeypatch.setattr(config, "EDA_REPORT_PATH", eda_path)
    monkeypatch.setattr(config, "MODEL_EVALUATION_REPORT_PATH", model_path)

    response = api_client.get("/analytics/failure-summary")

    assert response.status_code == 200
    body = response.json()
    assert body["class_distribution"] == {"0": 0.7, "1": 0.3}
    assert body["failure_rate_by_machine_type"] == {"L": 0.4, "M": 0.2, "H": 0.1}
    assert body["tool_wear_mean_by_failure"] == {"0": 90.0, "1": 180.0}
