# Predictive Maintenance & Component Failure Risk Analytics

**Course:** AIMLCZG549 – API-driven Cloud Native Solutions
**Assignment:** Assignment 1 — Cloud-based Data Science / Machine Learning Application

## Project Description

This project implements a cloud-oriented Data Science / DataOps application for analysing and predicting industrial equipment component failures using the **AI4I 2020 Predictive Maintenance Dataset**. The intended workflow covers data ingestion, preprocessing, exploratory data analysis (EDA), model training, an automated pipeline, a REST API, and a dashboard.

> **Verified implementation:** `src/pipeline/maintenance_pipeline.py` explicitly checks `sys.argv` for the literal argument `serve`. Running the file with that argument calls
> `maintenance_pipeline_flow.serve(name="predictive-maintenance-scheduled-pipeline", interval=120)`, which registers the deployment and keeps the process polling for scheduled runs every 120 seconds. Running the file (or its `-m` module form) **without** `serve` executes the flow exactly once. Confirmed both by reading the source and by inspecting the live Prefect UI, where the deployment `predictive-maintenance-scheduled-pipeline` shows an "Every 2 minutes" schedule.

## Business Problem

Unplanned industrial machine failures—including failures associated with tool wear, heat dissipation, power, overstrain, and random events—can cause downtime, maintenance costs, and operational disruption. Manufacturers can use machine operating measurements to understand failure patterns and estimate equipment risk, supporting more proactive maintenance planning.

This project analyses machine sensor data and trains a model to estimate machine-failure risk.

## Project Objectives

1. Ingest and validate the AI4I 2020 Predictive Maintenance Dataset from a public source.
2. Preprocess the data by checking data types, identifying missing values, applying suitable imputation where required, and scaling or normalizing numeric features.
3. Perform EDA, including summary statistics, correlation analysis, binning, encoding, feature-importance analysis, and univariate/bivariate visualizations.
4. Automate the required preprocessing and EDA activities through a DataOps pipeline scheduled to run every two minutes.
5. Train and persist a predictive maintenance model.
6. Expose application and orchestration details through APIs, and test request/response behaviour and status codes.
7. Display relevant pipeline activity and analysis results on a dashboard.
8. Maintain logs for pipeline and application activity.

## Technology Stack

| Layer                   | Technology                  |
| ----------------------- | --------------------------- |
| Language                | Python 3.11                 |
| Data processing         | pandas, numpy, scipy        |
| Machine learning        | scikit-learn, joblib        |
| Visualization           | matplotlib, seaborn, plotly |
| DataOps / orchestration | Prefect                     |
| REST API                | FastAPI, uvicorn            |
| Dashboard               | Streamlit                   |
| Configuration           | python-dotenv, pathlib      |
| Testing                 | pytest                      |
| Environment             | venv (virtual environment)  |

## Project Folder Structure

```text
API/AS-1/
│
├── data/
│   ├── raw/                 # Original, unmodified dataset
│   ├── processed/           # Cleaned / transformed dataset
│   └── external/            # Supplementary external data, if any
│
├── artifacts/
│   ├── models/              # Trained model files
│   ├── reports/             # Generated analysis / EDA reports
│   └── charts/              # Generated visualizations
│
├── logs/                    # Pipeline and application logs
│
├── src/
│   ├── ingestion/           # Data ingestion module
│   ├── preprocessing/       # Data cleaning and transformation
│   ├── analysis/            # Exploratory data analysis
│   ├── modeling/            # Model training and evaluation
│   ├── pipeline/            # DataOps orchestration
│   └── api/                 # FastAPI application
│
├── dashboard/
│   └── app.py               # Streamlit dashboard
│
├── tests/
│   └── test_pipeline.py     # Pipeline tests
│
├── README.md
└── config.py                # Centralized path configuration
```

## Installation Instructions

1. Ensure **Python 3.11** is installed.
2. Open the project in VS Code.
3. Open a PowerShell terminal and create the shared virtual environment from `API/` (one level above `AS-1`):

   ```powershell
   cd API
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks script activation, use the activation method permitted by your machine's execution policy, or activate the environment from a Command Prompt terminal:

   ```bat
   .venv\Scripts\activate.bat
   ```
4. Install the dependencies. Run this from `API/AS-1` if `requirements.txt` is located there:

   ```powershell
   cd AS-1
   pip install -r requirements.txt
   ```
5. Place the AI4I 2020 Predictive Maintenance CSV file at:

   ```text
   AS-1/data/raw/ai4i2020.csv
   ```
6. Unless a command below explicitly says otherwise, run project commands from `API/AS-1` with the virtual environment active.

> **Path check:** The original instructions specify `requirements.txt` but do not show its location in the folder tree. Confirm whether it is in `API/` or `API/AS-1` and run `pip install -r` from the corresponding directory. If it is in `API/`, use `pip install -r requirements.txt` before changing into `AS-1`.

## Execution Instructions

The steps below separate one-time commands from services that remain running. Start the Prefect server before running a flow that is configured to use the local Prefect API at `http://127.0.0.1:4200/api`.

### Terminal overview

Use separate VS Code terminals for the services so that one running process does not block another.

| Terminal          | Command / purpose                                                | Expected behaviour               |
| ----------------- | ---------------------------------------------------------------- | -------------------------------- |
| Terminal 1        | `prefect server start`                                         | Long-running Prefect server      |
| Terminal 2        | Manual pipeline or scheduled flow serving (see Sections 2 and 3) | Depends on the selected mode     |
| Terminal 3        | `uvicorn src.api.main:app --reload --port 8000`                | Long-running FastAPI service     |
| Terminal 4        | `streamlit run dashboard/app.py`                               | Long-running Streamlit dashboard |
| Any free terminal | `pytest tests/test_pipeline.py -v`                             | One-shot test command            |

**Important:** Keep Terminals 1–4 running while testing the complete application. Do not execute one-time commands in a terminal currently occupied by a long-running service.

### 1. Run individual stages

Run these commands from `API/AS-1`. They are the stage commands documented for this project; check the output paths and filenames against the corresponding module implementation.

```powershell
# Data ingestion
python -m src.ingestion.ingest_data

# Preprocessing
python -m src.preprocessing.preprocess

# Exploratory Data Analysis
python -m src.analysis.eda

# Model training and evaluation
python -m src.modeling.train_model
```

The expected outputs described by the project are:

- Ingestion: processed dataset and an ingestion summary/log.
- Preprocessing: transformed dataset and preprocessing report.
- EDA: charts under `artifacts/charts/` and an EDA report under `artifacts/reports/`.
- Modeling: persisted model files and a model-evaluation report.

The exact filenames depend on the implementation. Confirm them in the source code or generated output directories.

### 2. Start the Prefect server and run the pipeline once

**Terminal 1 — start the local Prefect server:**

```powershell
prefect server start
```

Keep this terminal open. By default, the local Prefect UI is available at:

```text
http://127.0.0.1:4200
```

**Terminal 2 — configure the Prefect API URL:**

```powershell
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
prefect config view
```

Check that the configured API URL is `http://127.0.0.1:4200/api`.

**Verify that the server is reachable:**

```powershell
Invoke-RestMethod http://127.0.0.1:4200/api/health
```

Proceed only after the health request succeeds. If it fails, check that Terminal 1 is still running and that the URL and port are correct.

**Run one pipeline execution:**

```powershell
python -m src.pipeline.maintenance_pipeline
```

This command assumes that the module's `__main__` behaviour runs the flow once. If the module uses a different entry point, use the invocation defined in that source file.

### 3. Configure the pipeline to run every two minutes

`src/pipeline/maintenance_pipeline.py` already implements scheduled serving — no
code changes are needed. Run this in Terminal 2, replacing the one-shot command
from Section 2 (keep Terminal 1's Prefect server running):

```powershell
python src/pipeline/maintenance_pipeline.py serve
```

Do not close this terminal; the process must keep running to keep triggering
scheduled runs. This registers (or updates) the deployment
`predictive-maintenance-scheduled-pipeline` with a 120-second interval schedule,
tied to the entrypoint `src/pipeline/maintenance_pipeline.py:maintenance_pipeline_flow`.

**How to validate:**

1. Open `http://127.0.0.1:4200` and go to **Deployments**.
2. Open `predictive-maintenance-scheduled-pipeline` → **Details** tab. Confirm the
   Schedules section shows **"Every 2 minutes"**.
3. Go to the **Runs** tab and confirm new runs appear roughly every 2 minutes and
   complete successfully.
4. The deployment reads **Ready** once the Terminal 2 serving process is active; it
   shows no recent runs / **Not Ready** if that process has stopped — restart it
   with the command above if so.

**Note:** `python -m src.pipeline.maintenance_pipeline serve` (module form) also
works, since `-m` still passes `serve` through as `sys.argv[1]`. Either invocation
is equivalent.

### 4. Start the REST API

Run this from `API/AS-1` in Terminal 3:

```powershell
uvicorn src.api.main:app --reload --port 8000
```

Keep the terminal open while using the API.

Interactive API documentation (if enabled by the FastAPI application):

```text
http://127.0.0.1:8000/docs
```

Use the endpoints actually implemented in `src/api/main.py`. Test the requests and record the response bodies and HTTP status codes for the assignment report.

### 5. Launch the dashboard

Run this from `API/AS-1` in Terminal 4:

```powershell
streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

If the dashboard asks for an API base URL, use:

```text
http://127.0.0.1:8000
```

The FastAPI service in Terminal 3 must be running for dashboard sections that make live API requests.

### 6. Run the automated test suite

Run this from `API/AS-1` in any free terminal:

```powershell
pytest tests/test_pipeline.py -v
```

This is a one-shot command. Review the test summary and investigate any failures before treating the pipeline as validated.

## End-to-End Validation Checklist

- [ ] The virtual environment is active and the dependencies are installed.
- [ ] The raw dataset exists at `data/raw/ai4i2020.csv`.
- [ ] The Prefect server starts and the local health check succeeds.
- [ ] The Prefect API URL is configured correctly.
- [ ] A manual pipeline run completes successfully.
- [ ] The scheduled deployment is visible in the Prefect UI.
- [ ] Scheduled flow runs are created at a 120-second interval.
- [ ] Pipeline activity is written to the expected log location.
- [ ] The FastAPI application starts and its implemented endpoints return expected responses and status codes.
- [ ] The dashboard starts and can reach the API where required.
- [ ] The automated tests pass.

## Assignment Evidence to Capture

Capture screenshots from your own running application. Useful evidence includes:

1. Successful dataset ingestion and validation.
2. Preprocessing output, including missing-value handling, data types, and scaling/normalization.
3. EDA charts and reports.
4. Feature-importance output and model evaluation.
5. Prefect deployment configuration and evidence of runs at the two-minute interval.
6. Pipeline logs and the dashboard displaying pipeline activity/results.
7. At least four relevant details retrieved through the required built-in APIs, with sample requests, responses, and HTTP status codes.
8. FastAPI endpoint tests, where relevant, clearly distinguished from the built-in orchestration API evidence.

> **API evidence distinction:** The project's FastAPI endpoints and Prefect's built-in API are different interfaces. If the assignment requires details retrieved through built-in APIs (for example, orchestration or deployment details), document requests to the relevant built-in API endpoints and show their responses. Do not count four fields displayed by your own FastAPI endpoint as built-in API evidence unless the assignment specification explicitly permits that interpretation.

## Notes and Assumptions

- Run commands from the working directory stated in each section.
- Keep the Prefect server, flow-serving process, FastAPI service, and dashboard running in their respective terminals while testing the integrated application.
- The scheduled pipeline interval is **120 seconds (2 minutes)**.
- This README does not verify the implementation details of the Python modules, the exact dependency versions, or the actual API endpoint paths. Confirm these against the source files and `requirements.txt` before execution.
