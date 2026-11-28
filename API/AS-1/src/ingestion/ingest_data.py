"""Data ingestion module.

Loads the AI4I 2020 Predictive Maintenance Dataset from ``data/raw``,
validates it, logs/displays key dataset information, and persists a copy
of the ingested data to ``data/processed`` so downstream pipeline stages
(preprocessing, EDA, modeling, API, dashboard) rely on a consistent
snapshot.

Designed to be imported and reused by the DataOps pipeline
(``src/pipeline/maintenance_pipeline.py``) as well as executed standalone.
"""

from __future__ import annotations

import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

# Make the project root (AS-1) importable so `config` resolves regardless
# of whether this module is run as a script or imported as part of `src`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402 (import must follow sys.path setup above)

logger = logging.getLogger(__name__)


class DataIngestionError(Exception):
    """Raised when the raw dataset cannot be ingested."""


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


def _validate_raw_file(raw_path: Path) -> None:
    """Ensure the raw dataset file exists before attempting to load it."""
    if not raw_path.exists():
        raise DataIngestionError(f"Raw dataset not found at: {raw_path}")


def _log_dataset_summary(df: pd.DataFrame) -> None:
    """Log/display the key characteristics of the ingested dataset."""
    logger.info("Row count: %d", df.shape[0])
    logger.info("Column count: %d", df.shape[1])
    logger.info("Column names: %s", list(df.columns))
    logger.info("Data types:\n%s", df.dtypes.to_string())
    logger.info("First five records:\n%s", df.head().to_string())


def ingest_data(
    raw_path: Path = config.RAW_DATASET_PATH,
    processed_path: Path = config.PROCESSED_DATASET_PATH,
) -> pd.DataFrame:
    """Load, validate, log, and persist the raw predictive maintenance dataset.

    Parameters
    ----------
    raw_path:
        Location of the raw CSV dataset. Defaults to ``config.RAW_DATASET_PATH``.
    processed_path:
        Destination for the ingested snapshot. Defaults to
        ``config.PROCESSED_DATASET_PATH``.

    Returns
    -------
    pandas.DataFrame
        The ingested dataset.

    Raises
    ------
    DataIngestionError
        If the file is missing, empty, or cannot be parsed.
    """
    _configure_logging()

    # Unique identifier + timestamp so each ingestion run is traceable in the logs
    run_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat(timespec="seconds")
    logger.info("Starting data ingestion | run_id=%s | timestamp=%s", run_id, timestamp)

    try:
        _validate_raw_file(raw_path)

        df = pd.read_csv(raw_path)

        if df.empty:
            raise DataIngestionError(f"Dataset at {raw_path} is empty.")

        _log_dataset_summary(df)

        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)
        logger.info("Ingested dataset saved to: %s", processed_path)

        logger.info("Data ingestion completed successfully | run_id=%s", run_id)
        return df

    except DataIngestionError as exc:
        logger.error("Data ingestion failed | run_id=%s | reason=%s", run_id, exc)
        raise
    except pd.errors.EmptyDataError as exc:
        logger.error("Dataset file has no content | run_id=%s | reason=%s", run_id, exc)
        raise DataIngestionError(f"Dataset at {raw_path} is empty: {exc}") from exc
    except pd.errors.ParserError as exc:
        logger.error("Failed to parse CSV | run_id=%s | reason=%s", run_id, exc)
        raise DataIngestionError(f"Could not parse CSV at {raw_path}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure gracefully
        logger.error("Unexpected ingestion error | run_id=%s | reason=%s", run_id, exc)
        raise DataIngestionError(f"Unexpected error during ingestion: {exc}") from exc


if __name__ == "__main__":
    ingest_data()
