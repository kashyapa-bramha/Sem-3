# Predictive Maintenance & Component Failure Risk Analytics

**Course:** AIMLCZG549 – API-driven Cloud Native Solutions
**Assignment:** Assignment 1 — Cloud-based Data Science / Machine Learning Application

## Project Description

This project implements a cloud-oriented Data Science / DataOps application that predicts
industrial equipment component failures using the **AI4I 2020 Predictive Maintenance
Dataset**. The system covers the full lifecycle of a predictive maintenance solution:
data ingestion, preprocessing, exploratory data analysis (EDA), model training, an
automated monitoring pipeline, a REST API for serving application details, and a
dashboard for visualizing results.

## Business Problem

Unplanned failures of industrial machine components (tool wear, heat dissipation,
power failure, overstrain, random failures) lead to costly downtime, safety risks, and
inefficient maintenance scheduling. Manufacturers need a data-driven way to anticipate
component failure risk before it happens, so maintenance can be scheduled proactively
instead of reactively. This project builds an analytics pipeline that ingests machine
sensor data, analyzes failure patterns, and trains a model to flag high-risk equipment.

## Project Objectives

1. Ingest and validate the AI4I 2020 Predictive Maintenance Dataset from a public source.
2. Preprocess the data: handle missing values, check data types, and normalize features.
3. Perform exploratory data analysis: correlations, feature importance, binning,
   encoding, and univariate/bivariate visualizations.
4. Automate preprocessing and EDA steps in a scheduled DataOps pipeline with full
   activity logging.
5. Train and persist a predictive maintenance risk model.
6. Expose key application details and pipeline results through a REST API.
7. Visualize pipeline activity and results on a dashboard.

## Technology Stack

| Layer                  | Technology                          |
|------------------------|--------------------------------------|
| Language               | Python 3.11                          |
| Data processing         | pandas, numpy, scipy                 |
| Machine learning        | scikit-learn, joblib                 |
| Visualization           | matplotlib, seaborn, plotly          |
| DataOps / orchestration | prefect                              |
| REST API                | FastAPI, uvicorn                     |
| Dashboard               | streamlit                            |
| Configuration           | python-dotenv, pathlib               |
| Testing                 | pytest                               |
| Environment             | venv (virtual environment)           |

## Project Folder Structure

```
API/AS-1/
│
├── data/
│   ├── raw/            # Original, unmodified dataset
│   ├── processed/      # Cleaned / transformed dataset
│   └── external/       # Any supplementary external data
│
├── artifacts/
│   ├── models/         # Trained model files
│   ├── reports/        # Generated analysis/EDA reports
│   └── charts/         # Generated visualizations
│
├── logs/                # Pipeline and application logs
│
├── src/
│   ├── ingestion/       # Data ingestion module
│   ├── preprocessing/   # Data cleaning & transformation module
│   ├── analysis/        # Exploratory data analysis module
│   ├── modeling/        # Model training module
│   ├── pipeline/        # DataOps orchestration (scheduled pipeline)
│   └── api/             # FastAPI application
│
├── dashboard/
│   └── app.py           # Streamlit dashboard
│
├── tests/
│   └── test_pipeline.py # Unit tests
│
├── README.md
└── config.py             # Centralized, pathlib-based path configuration
```

## Installation Instructions

1. Ensure **Python 3.11** is installed.
2. Open the project in VS Code.
3. Create and activate a virtual environment from `API/AS-1`:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install the project dependencies:

   ```powershell
   pip install -r ../requirements.txt
   ```

5. Place the AI4I 2020 Predictive Maintenance Dataset CSV file in `data/raw/`.

## Execution Instructions

> **Note:** This repository currently contains the initial project scaffold and
> configuration only. The ingestion, preprocessing, analysis, modeling, pipeline,
> API, and dashboard modules will be implemented in subsequent steps.

Once implemented, the application will be run as follows:

```powershell
# Run the DataOps pipeline (ingestion -> preprocessing -> EDA)
python -m src.pipeline.maintenance_pipeline

# Start the REST API
uvicorn src.api.main:app --reload

# Launch the dashboard
streamlit run dashboard/app.py

# Run the test suite
pytest
```
