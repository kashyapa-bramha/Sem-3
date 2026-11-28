"""Machine learning module for Predictive Maintenance & Component Failure Risk Analytics.

Business objective: predict whether a machine is likely to experience a
failure (target: ``Machine failure``) from its operational parameters
(air/process temperature, rotational speed, torque, tool wear, machine
type). Trains and compares a Logistic Regression model and a Random
Forest classifier, then persists the trained models, evaluation metrics,
and comparison charts.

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
import matplotlib

matplotlib.use("Agg")  # headless backend: charts are saved, never shown

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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
)

logger = logging.getLogger(__name__)

RANDOM_STATE = 42


class ModelTrainingError(Exception):
    """Raised when the model training workflow cannot be completed."""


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


def select_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Requirements 1-2: select predictive features and encode machine type.

    Excludes identifier columns and failure-mode flag columns (``TWF``,
    ``HDF``, ``PWF``, ``OSF``, ``RNF``) since they directly determine the
    target and would otherwise leak the answer into the feature set.
    """
    if TARGET_COLUMN not in df.columns:
        raise ModelTrainingError(f"Target column '{TARGET_COLUMN}' not found in the dataset.")

    working_df = df.copy()

    # Handle the categorical 'Type' feature if it has not already been encoded.
    # Checked via is_numeric_dtype (not `dtype == object`) so it also matches
    # pandas' newer dedicated string dtype, not just the legacy object dtype.
    if "Type" in working_df.columns and not pd.api.types.is_numeric_dtype(working_df["Type"]):
        working_df = pd.get_dummies(working_df, columns=["Type"], prefix="Type")

    dummy_cols = [c for c in working_df.columns if c.startswith("Type_")]
    if dummy_cols:
        working_df[dummy_cols] = working_df[dummy_cols].astype(int)

    excluded = set(ID_COLUMNS + LEAKAGE_COLUMNS + [TARGET_COLUMN])
    feature_cols = [c for c in working_df.columns if c not in excluded]

    X = working_df[feature_cols]
    y = working_df[TARGET_COLUMN]
    logger.info("Selected %d features for modeling: %s", len(feature_cols), feature_cols)
    return X, y, feature_cols


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Requirement 3: stratified train/test split to preserve the failure rate in both sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(
        "Train/test split -> train: %d rows (%.2f%% failures), test: %d rows (%.2f%% failures)",
        len(X_train), y_train.mean() * 100, len(X_test), y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


def scale_continuous_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, List[str]]:
    """Requirement 4: fit the scaler on the training set only, then transform both sets.

    Fitting on the full dataset before splitting would leak test-set
    statistics into training; fitting here (post-split) avoids that.
    """
    continuous_cols = [c for c in X_train.columns if X_train[c].nunique() > 2]
    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    if continuous_cols:
        X_train[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
        X_test[continuous_cols] = scaler.transform(X_test[continuous_cols])
        logger.info("Scaled continuous features (fit on training data only): %s", continuous_cols)
    return X_train, X_test, scaler, continuous_cols


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Requirement 5: train Logistic Regression, weighting classes to offset imbalance."""
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    logger.info("Logistic Regression model trained.")
    return model


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Requirement 6: train a Random Forest classifier, weighting classes to offset imbalance."""
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X_train, y_train)
    logger.info("Random Forest model trained.")
    return model


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> Dict[str, Any]:
    """Requirement 8: compute accuracy, precision, recall, F1 score, and confusion matrix."""
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    logger.info("Evaluation metrics for %s: %s", model_name, metrics)
    return metrics


def compare_models(results: Dict[str, Dict[str, Any]]) -> str:
    """Requirement 7: pick the better model using F1 score (robust to class imbalance)."""
    best_model_name = max(results, key=lambda name: results[name]["f1_score"])
    logger.info("Model comparison complete. Best model (by F1 score): %s", best_model_name)
    return best_model_name


def get_random_forest_feature_importance(
    model: RandomForestClassifier, feature_cols: List[str]
) -> Dict[str, float]:
    """Requirement 10: rank Random Forest feature importances."""
    importance = {col: float(score) for col, score in zip(feature_cols, model.feature_importances_)}
    importance = dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))
    logger.info("Random Forest feature importance: %s", importance)
    return importance


def plot_feature_importance_chart(importance: Dict[str, float], charts_dir: Path) -> str:
    """Requirement 10: visualize Random Forest feature importance."""
    sorted_items = sorted(importance.items(), key=lambda kv: kv[1], reverse=True)
    features = [k for k, _ in sorted_items]
    scores = [v for _, v in sorted_items]

    fig, ax = plt.subplots(figsize=(8, max(4, len(features) * 0.4)))
    ax.barh(features, scores, color="seagreen")
    ax.invert_yaxis()
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    path = charts_dir / "rf_feature_importance.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Random Forest feature importance chart to: %s", path)
    return str(path)


def plot_model_comparison_chart(results: Dict[str, Dict[str, Any]], charts_dir: Path) -> str:
    """Requirement 13: grouped bar chart comparing accuracy/precision/recall/F1 across models."""
    metric_names = ["accuracy", "precision", "recall", "f1_score"]
    model_names = list(results.keys())
    width = 0.35
    x_positions = list(range(len(metric_names)))

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, model_name in enumerate(model_names):
        values = [results[model_name][metric] for metric in metric_names]
        offsets = [pos + (i - 0.5) * width for pos in x_positions]
        ax.bar(offsets, values, width=width, label=model_name.replace("_", " ").title())

    ax.set_xticks(x_positions)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metric_names])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison: Logistic Regression vs Random Forest")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.legend(title="Model")
    path = charts_dir / "model_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved model comparison chart to: %s", path)
    return str(path)


def train_and_evaluate_models(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    """Select features, train both models, evaluate, and persist all artifacts.

    Parameters
    ----------
    df:
        The preprocessed predictive maintenance dataset.

    Returns
    -------
    tuple
        ``(models_info, evaluation_report, chart_paths)`` where
        ``models_info`` holds the fitted estimators/scaler/feature
        metadata, ``evaluation_report`` is the JSON-serializable summary
        persisted to disk, and ``chart_paths`` maps chart names to their
        saved file paths.

    Raises
    ------
    ModelTrainingError
        If training fails for any reason.
    """
    _configure_logging()

    run_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat(timespec="seconds")
    logger.info("Starting model training | run_id=%s | timestamp=%s", run_id, timestamp)

    try:
        if df is None or df.empty:
            raise ModelTrainingError("Input DataFrame is missing or empty.")

        # Requirements 1-2
        X, y, feature_cols = select_features(df)

        # Requirement 9: inspect class balance before training
        class_distribution = y.value_counts(normalize=True).round(4).to_dict()
        logger.info("Target class distribution (class imbalance check): %s", class_distribution)

        # Requirement 3
        X_train, X_test, y_train, y_test = split_data(X, y)

        # Requirement 4
        X_train, X_test, scaler, scaled_cols = scale_continuous_features(X_train, X_test)

        # Requirements 5-6 (class_weight="balanced" addresses requirement 9)
        logistic_model = train_logistic_regression(X_train, y_train)
        random_forest_model = train_random_forest(X_train, y_train)

        # Requirement 8
        results = {
            "logistic_regression": evaluate_model(logistic_model, X_test, y_test, "Logistic Regression"),
            "random_forest": evaluate_model(random_forest_model, X_test, y_test, "Random Forest"),
        }

        # Requirement 7
        best_model_name = compare_models(results)
        best_model = logistic_model if best_model_name == "logistic_regression" else random_forest_model

        # Requirement 10
        feature_importance = get_random_forest_feature_importance(random_forest_model, feature_cols)

        # Requirement 11: persist trained models
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(logistic_model, config.LOGISTIC_REGRESSION_MODEL_PATH)
        joblib.dump(random_forest_model, config.RANDOM_FOREST_MODEL_PATH)
        joblib.dump(scaler, config.MODEL_FEATURE_SCALER_PATH)
        logger.info("Logistic Regression model saved to: %s", config.LOGISTIC_REGRESSION_MODEL_PATH)
        logger.info("Random Forest model saved to: %s", config.RANDOM_FOREST_MODEL_PATH)

        # Requirements 10, 13: charts
        charts_dir = config.CHARTS_DIR
        charts_dir.mkdir(parents=True, exist_ok=True)
        chart_paths = {
            "rf_feature_importance": plot_feature_importance_chart(feature_importance, charts_dir),
            "model_comparison": plot_model_comparison_chart(results, charts_dir),
        }

        # Requirement 12: save evaluation results
        evaluation_report: Dict[str, Any] = {
            "run_id": run_id,
            "timestamp": timestamp,
            "feature_columns": feature_cols,
            "scaled_columns": scaled_cols,
            "class_distribution": class_distribution,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "model_results": results,
            "best_model": best_model_name,
            "random_forest_feature_importance": feature_importance,
            "chart_paths": chart_paths,
            "artifact_paths": {
                "logistic_regression_model": str(config.LOGISTIC_REGRESSION_MODEL_PATH),
                "random_forest_model": str(config.RANDOM_FOREST_MODEL_PATH),
                "feature_scaler": str(config.MODEL_FEATURE_SCALER_PATH),
            },
        }

        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        config.MODEL_EVALUATION_REPORT_PATH.write_text(
            json.dumps(evaluation_report, indent=2, default=str), encoding="utf-8"
        )
        logger.info("Model evaluation report saved to: %s", config.MODEL_EVALUATION_REPORT_PATH)

        models_info: Dict[str, Any] = {
            "logistic_regression": logistic_model,
            "random_forest": random_forest_model,
            "best_model_name": best_model_name,
            "best_model": best_model,
            "scaler": scaler,
            "feature_columns": feature_cols,
            "scaled_columns": scaled_cols,
        }

        logger.info(
            "Model training completed successfully | run_id=%s | best_model=%s", run_id, best_model_name
        )
        return models_info, evaluation_report, chart_paths

    except ModelTrainingError as exc:
        logger.error("Model training failed | run_id=%s | reason=%s", run_id, exc)
        raise
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure gracefully
        logger.error("Unexpected model training error | run_id=%s | reason=%s", run_id, exc)
        raise ModelTrainingError(f"Unexpected error during model training: {exc}") from exc


if __name__ == "__main__":
    input_df = pd.read_csv(config.PREPROCESSED_DATASET_PATH)
    train_and_evaluate_models(input_df)
