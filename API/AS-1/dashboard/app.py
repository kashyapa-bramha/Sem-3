"""Streamlit dashboard for Predictive Maintenance & Component Failure Risk Analytics.

Reads live data from the FastAPI service (``src/api/main.py``) and, as a
graceful fallback, directly from the generated artifacts (ingested
dataset, preprocessing/EDA/model JSON reports, pipeline run history) so
the dashboard still renders useful information even if the API is not
running. No analytics values are hardcoded.

Run:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# Make the project root (AS-1) importable so `config` resolves regardless
# of how Streamlit launches this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402 (import must follow sys.path setup above)
from src.preprocessing.preprocess import ID_COLUMNS, TARGET_COLUMN  # noqa: E402

REFRESH_TTL_SECONDS = 30
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
API_ENDPOINTS = [
    ("/", "Application Info"),
    ("/health", "Health Check"),
    ("/dataset", "Dataset Information"),
    ("/pipeline/status", "Pipeline Status"),
    ("/pipeline/runs", "Pipeline Execution History"),
    ("/analytics/failure-summary", "Failure Summary Analytics"),
    ("/analytics/feature-importance", "Feature Importance Analytics"),
    ("/model/metrics", "Model Evaluation Metrics"),
]

st.set_page_config(
    page_title="Predictive Maintenance Analytics",
    page_icon="\U0001F3ED",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetric"] {
        background-color: #f4f6f8;
        border: 1px solid #d7dde3;
        border-radius: 8px;
        padding: 10px 14px;
    }
    div[data-testid="stMetricLabel"] { color: #35424a; font-weight: 600; }
    h1, h2, h3 { color: #1f3a4d; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Artifact / API access helpers
# ---------------------------------------------------------------------------
def _fetch_api_json(api_base_url: str, endpoint: str, timeout: float = 3.0) -> Optional[Any]:
    """Return the JSON body of a GET request, or None if the API is unreachable."""
    try:
        response = requests.get(f"{api_base_url}{endpoint}", timeout=timeout)
        return response.json() if response.status_code == 200 else None
    except requests.exceptions.RequestException:
        return None


def _check_api_endpoint(api_base_url: str, endpoint: str, timeout: float = 3.0) -> Dict[str, Any]:
    """Ping an API endpoint and report its online status, HTTP code, and latency."""
    start = time.perf_counter()
    try:
        response = requests.get(f"{api_base_url}{endpoint}", timeout=timeout)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return {"status_code": response.status_code, "online": response.status_code == 200, "latency_ms": latency_ms}
    except requests.exceptions.RequestException:
        return {"status_code": None, "online": False, "latency_ms": None}


def _load_json_artifact(path: Path) -> Optional[Any]:
    """Load a JSON artifact from disk, returning None if missing or unreadable."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


@st.cache_data(ttl=REFRESH_TTL_SECONDS)
def load_dataset() -> Optional[pd.DataFrame]:
    """Load the ingested dataset artifact, cached and periodically refreshed."""
    path = config.PROCESSED_DATASET_PATH
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=REFRESH_TTL_SECONDS)
def load_preprocessing_report() -> Optional[Dict[str, Any]]:
    return _load_json_artifact(config.PREPROCESSING_REPORT_PATH)


@st.cache_data(ttl=REFRESH_TTL_SECONDS)
def load_eda_report() -> Optional[Dict[str, Any]]:
    return _load_json_artifact(config.EDA_REPORT_PATH)


@st.cache_data(ttl=REFRESH_TTL_SECONDS)
def load_model_report() -> Optional[Dict[str, Any]]:
    return _load_json_artifact(config.MODEL_EVALUATION_REPORT_PATH)


@st.cache_data(ttl=REFRESH_TTL_SECONDS)
def load_pipeline_history(api_base_url: str) -> List[Dict[str, Any]]:
    """Prefer the live API; fall back to the local execution history file."""
    api_data = _fetch_api_json(api_base_url, "/pipeline/runs")
    if api_data is not None:
        return api_data
    return _load_json_artifact(config.PIPELINE_RUN_HISTORY_PATH) or []


@st.cache_data(ttl=REFRESH_TTL_SECONDS)
def load_dataset_info(api_base_url: str) -> Optional[Dict[str, Any]]:
    """Prefer the live API; fall back to deriving info from the local dataset."""
    api_data = _fetch_api_json(api_base_url, "/dataset")
    if api_data is not None:
        return api_data

    df = load_dataset()
    if df is None:
        return None
    return {
        "dataset_name": "AI4I 2020 Predictive Maintenance Dataset",
        "record_count": len(df),
        "column_count": df.shape[1],
        "dataset_path": str(config.PROCESSED_DATASET_PATH),
        "last_ingestion_time": None,
    }


# ---------------------------------------------------------------------------
# Section 1: Application Overview
# ---------------------------------------------------------------------------
def render_overview(api_base_url: str) -> None:
    st.header("Application Overview")

    root_info = _fetch_api_json(api_base_url, "/") or {}
    dataset_info = load_dataset_info(api_base_url)
    pipeline_status = _fetch_api_json(api_base_url, "/pipeline/status")
    if pipeline_status is None:
        history = load_pipeline_history(api_base_url)
        pipeline_status = history[-1] if history else None

    st.subheader(root_info.get("name", "Predictive Maintenance & Component Failure Risk Analytics"))
    if root_info.get("description"):
        st.caption(root_info["description"])

    df = load_dataset()

    kpi_cols = st.columns(4)
    if dataset_info:
        kpi_cols[0].metric("Dataset", dataset_info.get("dataset_name", "N/A"))
        kpi_cols[1].metric("Total Records", f"{dataset_info.get('record_count', 0):,}")
        kpi_cols[2].metric("Total Features", dataset_info.get("column_count", "N/A"))
    else:
        st.warning("Dataset information unavailable. Run the ingestion stage first.")

    if df is not None and TARGET_COLUMN in df.columns:
        total_failures = int(df[TARGET_COLUMN].sum())
        failure_pct = round(df[TARGET_COLUMN].mean() * 100, 2)
        kpi_cols[3].metric("Total Machine Failures", f"{total_failures:,}", delta=f"{failure_pct}% of records")
    else:
        kpi_cols[3].metric("Total Machine Failures", "N/A")

    kpi_cols2 = st.columns(2)
    if pipeline_status:
        kpi_cols2[0].metric("Pipeline Status", pipeline_status.get("status", "UNKNOWN"))
        kpi_cols2[1].metric("Last Pipeline Execution", pipeline_status.get("end_time", "N/A"))
    else:
        st.warning("No pipeline execution data available yet. Run the DataOps pipeline.")


# ---------------------------------------------------------------------------
# Section 2: Data Quality
# ---------------------------------------------------------------------------
def render_data_quality() -> None:
    st.header("Data Quality")

    report = load_preprocessing_report()
    if report is None:
        st.warning("Preprocessing report not found. Run the preprocessing stage first.")
        return

    missing_values = report.get("missing_values", {})
    col1, col2 = st.columns([2, 1])

    with col1:
        if missing_values:
            missing_df = pd.DataFrame(list(missing_values.items()), columns=["Column", "Missing Count"])
            fig = px.bar(
                missing_df, x="Column", y="Missing Count",
                title="Missing Values per Column", labels={"Missing Count": "Missing Values"},
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        duplicates_detected = report.get("duplicate_rows_detected", 0)
        total_missing = sum(missing_values.values()) if missing_values else 0
        st.metric("Duplicate Records", duplicates_detected)
        st.metric("Duplicates Removed", report.get("duplicate_rows_removed", 0))
        quality_ok = total_missing == 0 and duplicates_detected == 0
        st.metric("Data Quality Summary", "\u2705 Good" if quality_ok else "\u26A0\uFE0F Issues Found")

    st.subheader("Column Data Types")
    dtypes = report.get("column_dtypes", {})
    if dtypes:
        dtypes_df = pd.DataFrame(list(dtypes.items()), columns=["Column", "Data Type"])
        st.dataframe(dtypes_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Section 3: Exploratory Data Analysis
# ---------------------------------------------------------------------------
def render_eda() -> None:
    st.header("Exploratory Data Analysis")

    df = load_dataset()
    if df is None:
        st.warning("Dataset not found. Run the ingestion stage first.")
        return

    numeric_cols = [c for c in df.select_dtypes(include="number").columns if c not in ID_COLUMNS]
    has_target = TARGET_COLUMN in df.columns
    failure_label = df[TARGET_COLUMN].astype(str) if has_target else None

    st.subheader("Numeric Feature Distributions")
    default_index = numeric_cols.index("Torque [Nm]") if "Torque [Nm]" in numeric_cols else 0
    selected_col = st.selectbox("Select a numeric feature", numeric_cols, index=default_index)
    st.plotly_chart(
        px.histogram(df, x=selected_col, nbins=40, title=f"Distribution of {selected_col}"),
        use_container_width=True,
    )

    st.subheader("Failure Distribution")
    if has_target:
        counts = df[TARGET_COLUMN].value_counts().rename({0: "No Failure", 1: "Failure"})
        st.plotly_chart(
            px.bar(x=counts.index, y=counts.values, title="Machine Failure Distribution",
                   labels={"x": "Outcome", "y": "Count"}),
            use_container_width=True,
        )

    st.subheader("Correlation Heatmap")
    corr_matrix = df[numeric_cols].corr()
    st.plotly_chart(
        px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
                  title="Correlation Heatmap of Numeric Features"),
        use_container_width=True,
    )

    st.subheader("Machine Type Analysis")
    if "Type" in df.columns and has_target:
        type_summary = df.groupby("Type")[TARGET_COLUMN].mean().reset_index(name="Failure Rate")
        st.plotly_chart(
            px.bar(type_summary, x="Type", y="Failure Rate", title="Failure Rate by Machine Type"),
            use_container_width=True,
        )

    st.subheader("Torque Analysis")
    if "Torque [Nm]" in df.columns and has_target:
        st.plotly_chart(
            px.box(df, x=failure_label, y="Torque [Nm]", title="Torque Distribution by Machine Failure",
                   labels={"x": "Machine Failure"}),
            use_container_width=True,
        )

    st.subheader("Rotational Speed Analysis")
    if "Rotational speed [rpm]" in df.columns and has_target:
        st.plotly_chart(
            px.box(df, x=failure_label, y="Rotational speed [rpm]",
                   title="Rotational Speed Distribution by Machine Failure", labels={"x": "Machine Failure"}),
            use_container_width=True,
        )

    st.subheader("Temperature Analysis")
    if {"Air temperature [K]", "Process temperature [K]"}.issubset(df.columns):
        st.plotly_chart(
            px.scatter(df, x="Air temperature [K]", y="Process temperature [K]", color=failure_label,
                       title="Air Temperature vs Process Temperature", labels={"color": "Machine Failure"}),
            use_container_width=True,
        )

    st.subheader("Tool Wear Analysis")
    if "Tool wear [min]" in df.columns and has_target:
        st.plotly_chart(
            px.box(df, x=failure_label, y="Tool wear [min]", title="Tool Wear Distribution by Machine Failure",
                   labels={"x": "Machine Failure"}),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Section 4: Failure Risk Analytics
# ---------------------------------------------------------------------------
def render_failure_risk() -> None:
    st.header("Failure Risk Analytics")

    df = load_dataset()
    eda_report = load_eda_report()
    model_report = load_model_report()

    if df is not None and TARGET_COLUMN in df.columns:
        col1, col2 = st.columns(2)
        col1.metric("Failure Count", f"{int(df[TARGET_COLUMN].sum()):,}")
        col2.metric("Failure Percentage", f"{round(df[TARGET_COLUMN].mean() * 100, 2)}%")
    else:
        st.warning("Dataset unavailable; cannot compute failure counts.")

    st.subheader("Failure Category Analysis")
    failure_by_type = (
        (eda_report or {}).get("categorical_numeric_relationships", {}).get("Type", {}).get(TARGET_COLUMN, {})
    )
    if failure_by_type:
        st.plotly_chart(
            px.bar(x=list(failure_by_type.keys()), y=list(failure_by_type.values()),
                   title="Failure Rate by Machine Type Category", labels={"x": "Machine Type", "y": "Failure Rate"}),
            use_container_width=True,
        )
    else:
        st.info("Failure category breakdown not available. Run the EDA stage first.")

    st.subheader("Important Operational Parameters")
    correlations = (eda_report or {}).get("bivariate_analysis", {}).get("correlation_with_target", {})
    if correlations:
        corr_series = pd.Series(correlations).drop(labels=[TARGET_COLUMN], errors="ignore").abs().sort_values()
        st.plotly_chart(
            px.bar(x=corr_series.values, y=corr_series.index, orientation="h",
                   title="Operational Parameters Ranked by Correlation with Failure",
                   labels={"x": "Absolute Correlation", "y": "Parameter"}),
            use_container_width=True,
        )
    else:
        st.info("Correlation analysis not available. Run the EDA stage first.")

    st.subheader("Feature Importance")
    tab_model, tab_eda = st.tabs(["Model (Random Forest)", "EDA (Random Forest)"])
    with tab_model:
        importance = (model_report or {}).get("random_forest_feature_importance", {})
        if importance:
            series = pd.Series(importance).sort_values()
            st.plotly_chart(
                px.bar(x=series.values, y=series.index, orientation="h",
                       title="Feature Importance (Trained Model)", labels={"x": "Importance", "y": "Feature"}),
                use_container_width=True,
            )
        else:
            st.info("Model feature importance not available yet. Run the modeling stage first.")
    with tab_eda:
        importance = (eda_report or {}).get("feature_importance", {})
        if importance:
            series = pd.Series(importance).sort_values()
            st.plotly_chart(
                px.bar(x=series.values, y=series.index, orientation="h",
                       title="Feature Importance (EDA)", labels={"x": "Importance", "y": "Feature"}),
                use_container_width=True,
            )
        else:
            st.info("EDA feature importance not available yet. Run the EDA stage first.")


# ---------------------------------------------------------------------------
# Section 5: Machine Learning
# ---------------------------------------------------------------------------
def render_machine_learning() -> None:
    st.header("Machine Learning")

    report = load_model_report()
    if report is None:
        st.warning("Model evaluation report not found. Run the modeling stage first.")
        return

    model_results = report.get("model_results", {})
    best_model = report.get("best_model")
    if not model_results:
        st.info("No model results available yet.")
        return

    model_names = list(model_results.keys())
    default_index = model_names.index(best_model) if best_model in model_names else 0
    selected_model = st.selectbox("Select model", model_names, index=default_index)
    metrics = model_results.get(selected_model, {})

    title_suffix = " \U0001F3C6 Best Model" if selected_model == best_model else ""
    st.subheader(f"{selected_model.replace('_', ' ').title()}{title_suffix}")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
    kpi_cols[1].metric("Precision", f"{metrics.get('precision', 0):.2%}")
    kpi_cols[2].metric("Recall", f"{metrics.get('recall', 0):.2%}")
    kpi_cols[3].metric("F1 Score", f"{metrics.get('f1_score', 0):.2%}")

    st.subheader("Confusion Matrix")
    confusion_matrix = metrics.get("confusion_matrix")
    if confusion_matrix:
        st.plotly_chart(
            px.imshow(
                confusion_matrix, text_auto=True, color_continuous_scale="Blues",
                x=["Predicted No Failure", "Predicted Failure"], y=["Actual No Failure", "Actual Failure"],
                title=f"Confusion Matrix - {selected_model.replace('_', ' ').title()}",
            ),
            use_container_width=True,
        )

    st.subheader("Model Comparison")
    comparison_rows = [
        {"Model": name.replace("_", " ").title(), "Metric": metric.replace("_", " ").title(), "Score": result.get(metric)}
        for name, result in model_results.items()
        for metric in ("accuracy", "precision", "recall", "f1_score")
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    st.plotly_chart(
        px.bar(comparison_df, x="Metric", y="Score", color="Model", barmode="group",
               title="Model Comparison: Logistic Regression vs Random Forest", range_y=[0, 1]),
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Section 6: DataOps Monitoring
# ---------------------------------------------------------------------------
def render_dataops_monitoring(api_base_url: str) -> None:
    st.header("DataOps Monitoring")

    history = load_pipeline_history(api_base_url)
    if not history:
        st.warning("No pipeline execution history found yet. Run the pipeline to populate this section.")
        return

    history_df = pd.DataFrame(history)
    total_runs = len(history_df)
    failed_runs = int((history_df["status"] == "FAILED").sum())
    success_rate = round(((total_runs - failed_runs) / total_runs) * 100, 2) if total_runs else 0
    latest = history[-1]

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Total Runs", total_runs)
    kpi_cols[1].metric("Success Rate", f"{success_rate}%")
    kpi_cols[2].metric("Failed Executions", failed_runs)
    kpi_cols[3].metric("Last Execution", latest.get("end_time", "N/A"))

    kpi_cols2 = st.columns(3)
    kpi_cols2[0].metric("Last Status", latest.get("status", "N/A"))
    kpi_cols2[1].metric("Last Duration (s)", latest.get("duration_seconds", "N/A"))
    kpi_cols2[2].metric("Records Processed", f"{latest.get('records_processed', 0):,}")

    st.subheader("Execution Duration Over Time")
    history_df = history_df.reset_index().rename(columns={"index": "run_sequence"})
    st.plotly_chart(
        px.line(history_df, x="run_sequence", y="duration_seconds", markers=True,
                title="Pipeline Execution Duration per Run", labels={"run_sequence": "Run #", "duration_seconds": "Duration (s)"}),
        use_container_width=True,
    )

    st.subheader("Execution History")
    display_cols = ["run_id", "start_time", "end_time", "duration_seconds", "status", "records_processed", "error"]
    st.dataframe(
        history_df[[c for c in display_cols if c in history_df.columns]],
        use_container_width=True, hide_index=True,
    )


# ---------------------------------------------------------------------------
# Section 7: API Information
# ---------------------------------------------------------------------------
def render_api_information(api_base_url: str) -> None:
    st.header("API Information")
    st.caption(f"API base URL: {api_base_url}")

    rows = []
    for endpoint, description in API_ENDPOINTS:
        result = _check_api_endpoint(api_base_url, endpoint)
        rows.append({
            "Endpoint": endpoint,
            "Description": description,
            "Status": "\U0001F7E2 Online" if result["online"] else "\U0001F534 Offline",
            "HTTP Code": result.get("status_code") or "N/A",
            "Latency (ms)": result.get("latency_ms") or "N/A",
        })

    status_df = pd.DataFrame(rows)
    st.dataframe(status_df, use_container_width=True, hide_index=True)

    online_count = sum(1 for row in rows if "Online" in row["Status"])
    st.metric("API Endpoints Online", f"{online_count}/{len(rows)}")

    if online_count == 0:
        st.error("The API server appears to be offline. Start it with: `uvicorn src.api.main:app --reload --port 8000`")


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("\U0001F3ED Predictive Maintenance & Component Failure Risk Analytics")
    st.caption("AIMLCZG549 \u2013 API-driven Cloud Native Solutions")

    st.sidebar.title("\U0001F3ED Navigation")
    section = st.sidebar.radio(
        "Go to section",
        [
            "1. Application Overview",
            "2. Data Quality",
            "3. Exploratory Data Analysis",
            "4. Failure Risk Analytics",
            "5. Machine Learning",
            "6. DataOps Monitoring",
            "7. API Information",
        ],
    )

    st.sidebar.divider()
    api_base_url = st.sidebar.text_input("API Base URL", value=DEFAULT_API_BASE_URL)
    if st.sidebar.button("\U0001F504 Refresh Now"):
        st.cache_data.clear()
        st.rerun()
    auto_refresh = st.sidebar.toggle(f"Auto-refresh every {REFRESH_TTL_SECONDS}s", value=False)
    st.sidebar.caption(f"Data cache refreshes every {REFRESH_TTL_SECONDS}s")

    if section == "1. Application Overview":
        render_overview(api_base_url)
    elif section == "2. Data Quality":
        render_data_quality()
    elif section == "3. Exploratory Data Analysis":
        render_eda()
    elif section == "4. Failure Risk Analytics":
        render_failure_risk()
    elif section == "5. Machine Learning":
        render_machine_learning()
    elif section == "6. DataOps Monitoring":
        render_dataops_monitoring(api_base_url)
    elif section == "7. API Information":
        render_api_information(api_base_url)

    if auto_refresh:
        time.sleep(REFRESH_TTL_SECONDS)
        st.rerun()


main()
