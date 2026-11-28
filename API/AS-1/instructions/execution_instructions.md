
# Assignment I – Execution Instructions

## Predictive Maintenance & Component Failure Risk Analytics

**Course:** AIMLCZG549 – API-driven Cloud Native Solutions
**Assignment:** Assignment I (15 Marks)
**Duration:** 3 Weeks
**Project:** Predictive Maintenance & Component Failure Risk Analytics

---

## 1. Assignment Objective

Build a cloud-based Data Science / Machine Learning application that includes:

1. **Data Pipeline (10 marks)**

   - Business understanding
   - Dataset ingestion
   - Data preprocessing
   - Exploratory Data Analysis (EDA)
   - DataOps automation
   - Scheduling every 2 minutes
   - Activity logging and cloud dashboard monitoring
2. **API Access (5 marks)**

   - Use built-in APIs to retrieve application details such as flows and deployments.
   - Display at least four details retrieved through APIs.
   - Test API requests, responses, and HTTP status codes.
   - Document API examples and screenshots.

> **Implementation approach:** Complete each phase in sequence. Run and validate every phase before moving forward. Keep screenshots and notes as you go.

---

## 2. Selected Project

### Project Name

**Predictive Maintenance & Component Failure Risk Analytics**

### Business Problem

Manufacturing equipment can fail unexpectedly, resulting in downtime, maintenance costs, production losses, and safety risks. Operational sensor data can be analyzed to identify patterns associated with machine failure and estimate failure risk.

### Project Objective

Develop an automated pipeline that ingests machine operational data, validates and preprocesses it, performs EDA, trains a failure-risk model, and periodically runs the pipeline. Expose application and pipeline information through APIs and present operational and analytical results through a dashboard.

### Proposed Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Use the CSV file commonly named:

`ai4i2020.csv`

Dataset fields may include:

- Product type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine failure
- Failure-mode indicators

Confirm the actual column names and data types from the downloaded dataset before coding.

### Main Target

Use `Machine failure` as the primary target variable for binary failure prediction.

---

## 3. Technology Stack

| Purpose               | Technology                  |
| --------------------- | --------------------------- |
| Programming language  | Python 3.11                 |
| IDE                   | Visual Studio Code          |
| Data handling         | Pandas, NumPy               |
| Statistical analysis  | SciPy                       |
| Machine learning      | Scikit-learn                |
| Model persistence     | Joblib                      |
| Visualization         | Matplotlib, Seaborn, Plotly |
| DataOps orchestration | Prefect                     |
| Dashboard             | Streamlit                   |
| API                   | FastAPI                     |
| API server            | Uvicorn                     |
| API testing           | Swagger UI / Requests       |
| Testing               | Pytest                      |
| Data format           | CSV                         |

---

# PHASE 1 – Environment Setup

## Step 1.1 – Verify Python Installation

Open PowerShell or the VS Code terminal and execute:

```powershell
python --version
```

Expected: Python 3.11.x

If Python is not installed or the version is unsuitable, install Python 3.11 and ensure it is available in PATH.

## Step 1.2 – Install VS Code Extensions

Install the following extensions:

- Python
- Pylance
- Python Debugger

## Step 1.3 – Create the Project Folder

Create a folder named:

`PredictiveMaintenanceDataOps`

Open this folder in VS Code.

## Step 1.4 – Create a Virtual Environment

Open the VS Code terminal and execute:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, execute the following in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

Confirm that the terminal shows the virtual environment prefix, usually `(.venv)`.

## Step 1.5 – Select the Python Interpreter in VS Code

1. Press `Ctrl + Shift + P`.
2. Search for **Python: Select Interpreter**.
3. Select the interpreter inside the project’s `.venv` folder.

## Step 1.6 – Create `requirements.txt`

Create a file named `requirements.txt` in the project root:

```text
numpy
pandas
scipy
scikit-learn
joblib
matplotlib
seaborn
plotly
prefect
streamlit
fastapi
uvicorn[standard]
requests
python-dotenv
openpyxl
pytest
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify the important packages:

```powershell
python -c "import pandas, numpy, sklearn, prefect, streamlit, fastapi; print('Environment setup successful')"
```

### Phase 1 Validation

- [ ] Python version verified
- [ ] VS Code configured
- [ ] Virtual environment created and activated
- [ ] Interpreter selected
- [ ] Packages installed successfully

---

# PHASE 2 – Create the Project Structure

Create the following directories and files in VS Code:

```text
PredictiveMaintenanceDataOps/
│
├── .venv/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── artifacts/
│   ├── models/
│   ├── reports/
│   └── charts/
│
├── logs/
│
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── ingest_data.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── preprocess.py
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── eda.py
│   │
│   ├── modeling/
│   │   ├── __init__.py
│   │   └── train_model.py
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── maintenance_pipeline.py
│   │
│   └── api/
│       ├── __init__.py
│       └── main.py
│
├── dashboard/
│   └── app.py
│
├── tests/
│   └── test_pipeline.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── config.py
```

Create empty `__init__.py` files in the indicated package folders. These allow Python modules to be imported consistently.

## Step 2.1 – Create `.gitignore`

Add:

```text
.venv/
__pycache__/
*.pyc
.env
data/
artifacts/
logs/
.pytest_cache/
```

If you use Git, do not commit the virtual environment or generated files unnecessarily.

### Phase 2 Validation

- [ ] Folder structure created
- [ ] Package `__init__.py` files created
- [ ] `.gitignore` created

---

# PHASE 3 – Dataset Acquisition

## Step 3.1 – Download the Dataset

Download the AI4I 2020 Predictive Maintenance Dataset from a public repository such as the UCI Machine Learning Repository or Kaggle.

Save the CSV file to:

```text
data/raw/ai4i2020.csv
```

## Step 3.2 – Verify the File

In the VS Code terminal:

```powershell
Get-ChildItem .\data\raw
```

Verify:

- File exists
- File size is not zero
- Filename is correct
- File is readable

Do not rename columns or modify the source CSV manually at this stage.

### Phase 3 Validation

- [ ] Dataset downloaded
- [ ] Dataset placed in `data/raw`
- [ ] Dataset filename verified

**Screenshot to capture:** Dataset file in the project folder and/or a preview of the CSV.

---

# PHASE 4 – Configuration and Data Ingestion

## Step 4.1 – Create `config.py`

Define:

- Project root directory
- Raw dataset path
- Processed dataset path
- Artifact directories
- Report directory
- Chart directory
- Log directory
- Model directory

Ensure the script creates required directories if they do not exist.

Run:

```powershell
python config.py
```

## Step 4.2 – Implement Data Ingestion

Create:

`src/ingestion/ingest_data.py`

The ingestion module should:

1. Read the CSV file.
2. Validate that the file exists.
3. Load the dataset using Pandas.
4. Display the number of records and columns.
5. Display column names.
6. Display data types.
7. Display a sample of rows.
8. Record ingestion timestamp and status.
9. Log the operation.
10. Save or pass the ingested data to the next stage.

Use proper error handling if the file is missing or unreadable.

## Step 4.3 – Execute Ingestion

```powershell
python -m src.ingestion.ingest_data
```

Verify the output.

### Phase 4 Validation

- [X] CSV loads successfully
- [X] Record and column counts displayed
- [X] Column names displayed
- [X] Data types displayed
- [X] Sample rows displayed
- [X] Log generated
- [X] No unhandled exception

**Screenshots to capture:**

- Terminal output showing successful ingestion
- Dataset shape and column information

---

# PHASE 5 – Data Preprocessing

Create:

`src/preprocessing/preprocess.py`

Implement the following operations.

## Step 5.1 – Data Quality Assessment

Display and record:

- Dataset dimensions
- Data types
- Missing values by column
- Missing-value percentage
- Duplicate records
- Unique values for categorical columns
- Numeric summary statistics

## Step 5.2 – Missing-Value Handling

For numeric columns:

- Identify missing values.
- Impute missing values using an appropriate strategy, such as median or mean.
- Document which strategy is used.

If there are no missing values, report that clearly rather than artificially introducing missing values.

## Step 5.3 – Data Type Validation

Verify that:

- Numeric columns are numeric.
- Categorical columns are identified correctly.
- Target variable is correctly represented.
- Identifier columns are not accidentally treated as predictive features.

## Step 5.4 – Duplicate Handling

Identify duplicate rows and decide whether to remove them.

Record:

- Number of duplicates detected
- Number removed, if applicable

## Step 5.5 – Outlier Analysis

Use an appropriate method such as:

- Interquartile Range (IQR)
- Box plots
- Z-score analysis, where appropriate

Do not automatically remove every outlier. Machine operating extremes may be meaningful signals of impending failure. Explain any removal or retention decision.

## Step 5.6 – Normalization / Scaling

Normalize or scale appropriate numeric features using a method such as:

- StandardScaler
- MinMaxScaler

Fit transformations on training data only when preparing data for model evaluation, to avoid data leakage.

## Step 5.7 – Categorical Encoding

Encode categorical variables using an appropriate method:

- One-hot encoding
- Ordinal encoding, if the categories have a genuine order

## Step 5.8 – Save Preprocessed Data

Save the output to:

```text
data/processed/
```

The preprocessing module should also generate a data-quality report.

## Step 5.9 – Execute Preprocessing

```powershell
python -m src.preprocessing.preprocess
```

### Phase 5 Validation

- [X] Missing values assessed
- [X] Numeric imputation implemented where required
- [X] Data types verified
- [X] Duplicates assessed
- [X] Outliers assessed
- [X] Scaling/normalization performed
- [X] Categorical encoding performed
- [X] Processed data saved
- [X] Data-quality report saved

**Screenshots to capture:**

- Missing-value report
- Summary statistics
- Data types
- Preprocessing terminal output

---

# PHASE 6 – Exploratory Data Analysis (EDA)

Create:

`src/analysis/eda.py`

The EDA must demonstrate the assignment's requested analytical activities.

## Step 6.1 – Univariate Analysis

Analyze individual variables using:

- Histograms
- Bar charts
- Box plots
- Frequency distributions

Include:

- Machine failure distribution
- Failure-mode distributions, if present
- Numeric feature distributions
- Categorical feature distributions

## Step 6.2 – Bivariate Analysis

Analyze relationships between pairs of variables using:

- Scatter plots
- Box plots grouped by failure
- Bar charts
- Correlation plots

Suggested analyses:

- Torque vs rotational speed
- Air temperature vs process temperature
- Tool wear vs machine failure
- Machine type vs machine failure
- Failure vs operating parameters

## Step 6.3 – Correlation Analysis

Calculate correlation coefficients for numeric features.

Generate:

- Correlation matrix
- Correlation heatmap
- A summary of strongest positive and negative relationships

For categorical variables, use appropriate techniques or encoding before calculating relationships. Explain the method used.

## Step 6.4 – Binning

Demonstrate binning of one or more numeric features.

Possible examples:

- Tool wear grouped into ranges
- Torque grouped into low/medium/high categories
- Temperature grouped into ranges

Document the bin definitions.

## Step 6.5 – Encoding

Demonstrate categorical encoding as part of the analysis or preprocessing.

Explain:

- Which categorical variable was encoded
- Encoding method
- Why the method was selected

## Step 6.6 – Feature Importance

Use a model-based method, such as Random Forest feature importance, to assess which features contribute most to machine failure prediction.

Visualize feature importance using a bar chart.

## Step 6.7 – Save EDA Outputs

Save charts under:

```text
artifacts/charts/
```

Save analytical reports under:

```text
artifacts/reports/
```

## Step 6.8 – Execute EDA

```powershell
python -m src.analysis.eda
```

### Phase 6 Validation

- [X] Univariate analysis completed
- [X] Bivariate analysis completed
- [X] Correlation coefficients calculated
- [X] Correlation heatmap generated
- [X] Binning demonstrated
- [X] Encoding demonstrated
- [X] Feature importance assessed
- [X] Charts saved
- [X] EDA summary saved

**Screenshots to capture:**

- Failure distribution
- Correlation heatmap
- Feature-importance chart
- At least two univariate charts
- At least two bivariate charts

---

# PHASE 7 – Machine Learning Model

Create:

`src/modeling/train_model.py`

Although the assignment's core is the pipeline and EDA, a predictive model strengthens the selected business problem and provides useful failure-risk analytics.

## Step 7.1 – Define Features and Target

Target:

`Machine failure`

Exclude:

- Identifier columns that do not provide meaningful predictive information
- Any target leakage columns, depending on the experiment design

Clearly document the selected features.

## Step 7.2 – Split the Dataset

Create training and testing datasets.

Use a reproducible random seed. Consider stratification because machine-failure examples may be less frequent than normal operating records.

## Step 7.3 – Train Models

Start with a simple baseline, such as:

- Logistic Regression

Then train a second model, such as:

- Random Forest Classifier

Compare model performance.

## Step 7.4 – Evaluate the Models

Report:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Because failures may be relatively uncommon, do not rely on accuracy alone. Discuss precision and recall, especially the ability to identify failures.

## Step 7.5 – Model Artifacts

Save:

- Trained model
- Evaluation metrics
- Confusion matrix
- Feature importance
- Model metadata

Use:

```text
artifacts/models/
artifacts/reports/
artifacts/charts/
```

## Step 7.6 – Execute Model Training

```powershell
python -m src.modeling.train_model
```

### Phase 7 Validation

- [X] Dataset split performed
- [X] Baseline model trained
- [X] Second model trained
- [X] Metrics calculated
- [X] Models compared
- [X] Model saved
- [X] Evaluation report saved

**Screenshots to capture:**

- Model performance metrics
- Confusion matrix
- Feature importance
- Model comparison

---

# PHASE 8 – Build the DataOps Pipeline

Create:

`src/pipeline/maintenance_pipeline.py`

Use Prefect to orchestrate and automate the workflow.

## Step 8.1 – Define Pipeline Tasks

Create separate tasks for the stages, where practical:

1. Data ingestion
2. Data validation
3. Preprocessing
4. EDA
5. Model training / evaluation
6. Report generation
7. Pipeline logging

## Step 8.2 – Define the Flow

Create a Prefect flow that executes the tasks in the correct sequence.

The flow should:

- Record the run start time.
- Execute the stages.
- Record completion time.
- Track success or failure.
- Log stage-level activity.
- Handle exceptions appropriately.
- Record duration and relevant record counts.

## Step 8.3 – Run Manually First

Before creating the schedule, run the pipeline manually:

```powershell
python -m src.pipeline.maintenance_pipeline
```

Confirm that:

- All stages execute.
- Outputs are generated.
- Logs are generated.
- Failures are visible in the run status.

Do not schedule a pipeline that has not completed a successful manual run.

## Step 8.4 – Start Prefect Server

In a separate VS Code terminal:

```powershell
prefect server start
```

Open the Prefect UI:

```text
http://127.0.0.1:4200
```

Keep the server terminal running while using the Prefect dashboard.

## Step 8.5 – Configure and Verify Prefect

Configure the local Prefect environment to use the running server, if required by the installed Prefect version.

Verify:

- Flow registration
- Flow runs
- Run status
- Logs
- Deployment
- Schedule

The exact deployment commands can vary by Prefect version. Use the commands supported by the installed version and verify them in the Prefect UI.

## Step 8.6 – Create a 2-Minute Schedule

Configure the pipeline deployment to run every:

**2 minutes (120 seconds)**

Verify that multiple scheduled runs appear in the Prefect UI.

Ensure the pipeline is designed to handle repeated executions safely:

- Avoid unnecessary duplicate output accumulation.
- Use timestamps or run IDs.
- Do not corrupt generated files when runs overlap.
- Consider concurrency limits.
- Ensure run failures are recorded.

## Step 8.7 – Logging

Record useful activity details, such as:

- Pipeline run ID
- Start and end time
- Current stage
- Status
- Record count
- Data-quality summary
- Error details
- Duration
- Model evaluation results, if included

### Phase 8 Validation

- [ ] Pipeline runs manually
- [ ] Prefect flow visible
- [ ] Flow run history visible
- [ ] Logs available
- [ ] Deployment created
- [ ] Schedule set to 2 minutes
- [ ] Multiple scheduled runs verified
- [ ] Failures/status visible

**Screenshots to capture:**

- Prefect flow
- Successful run
- Failed run, if safely demonstrated
- Logs
- Deployment details
- Two-minute schedule
- Run history

---

# PHASE 9 – API Development

Create:

`src/api/main.py`

Use FastAPI to expose project and pipeline details.

## Step 9.1 – Create Application Endpoints

Suggested application endpoints:

| Endpoint                          | Purpose                           |
| --------------------------------- | --------------------------------- |
| `/`                             | Application information           |
| `/health`                       | Health status                     |
| `/dataset`                      | Dataset metadata                  |
| `/pipeline/status`              | Current or latest pipeline status |
| `/pipeline/runs`                | Pipeline run summary              |
| `/analytics/failure-summary`    | Failure statistics                |
| `/analytics/feature-importance` | Feature-importance results        |
| `/model/metrics`                | Model evaluation metrics          |

Implement only endpoints for which the underlying data is available and reliable.

## Step 9.2 – Start the API

```powershell
uvicorn src.api.main:app --reload --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Step 9.3 – Test API Endpoints

Use Swagger UI, an API client, or `requests`.

For every tested endpoint, record:

- HTTP method
- URL
- Request parameters/body, if applicable
- HTTP status code
- Response body
- Purpose

Test successful requests and appropriate error cases where practical.

## Step 9.4 – Built-in Prefect APIs

The assignment specifically requests built-in APIs for retrieving application information, such as flow and deployment details.

Identify and test the relevant Prefect API endpoints supported by your installed Prefect version. Retrieve at least four distinct application details, for example:

- Flow information
- Deployment information
- Flow-run information
- Run state/status
- Schedule information
- Log information

Do not assume endpoint names or response structures. Verify them using the Prefect API documentation, Swagger/OpenAPI interface if available, or the installed version's API.

Document the API requests and responses in the report.

### Phase 9 Validation

- [X] API server starts
- [X] Swagger UI opens
- [X] Application endpoints tested
- [X] HTTP status codes verified
- [X] At least four API-retrieved application details demonstrated
- [X] Built-in Prefect API calls tested
- [X] API responses documented

**Screenshots to capture:**

- Swagger UI
- Successful API request and response
- Status code
- Four or more retrieved application details
- Built-in API test results

---

# PHASE 10 – Dashboard

Create:

`dashboard/app.py`

Use Streamlit to build a dashboard that presents both analytical and DataOps information.

## Step 10.1 – Dashboard Sections

Suggested sections:

### A. Project Overview

- Project name
- Dataset name
- Number of records
- Number of features
- Latest pipeline execution
- Pipeline status

### B. Data Quality

- Missing values
- Duplicate records
- Data types
- Preprocessing status

### C. EDA

- Failure distribution
- Correlation heatmap
- Feature distributions
- Bivariate charts
- Feature importance

### D. Machine Learning

- Model name
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### E. DataOps Monitoring

- Pipeline run history
- Last run time
- Run duration
- Success/failure status
- Logs
- Scheduled execution information

### F. API Information

- API base URL
- Endpoint list
- Latest response/status
- Selected API-retrieved details

## Step 10.2 – Run the Dashboard

```powershell
streamlit run dashboard/app.py
```

Open the URL printed by Streamlit, normally:

```text
http://localhost:8501
```

## Step 10.3 – Validate Dashboard

Confirm:

- Data is loaded from actual generated outputs.
- Charts are readable.
- Pipeline status is displayed.
- Run information is updated.
- Dashboard does not crash if an output is temporarily unavailable.

### Phase 10 Validation

- [ ] Dashboard starts
- [ ] Project overview displayed
- [ ] Data-quality information displayed
- [ ] EDA charts displayed
- [ ] Model metrics displayed
- [ ] Pipeline status/history displayed
- [ ] API information displayed

**Screenshots to capture:** Full dashboard and each important section.

---

# PHASE 11 – Integration and End-to-End Validation

## Step 11.1 – Run All Components

Use separate VS Code terminals as needed:

### Terminal 1 – Prefect Server

```powershell
prefect server start
```

### Terminal 2 – API

```powershell
uvicorn src.api.main:app --reload --port 8000
```

### Terminal 3 – Dashboard

```powershell
streamlit run dashboard/app.py
```

### Terminal 4 – Pipeline / Testing

Run manual pipeline, tests, or inspect logs.

## Step 11.2 – End-to-End Workflow

Verify this sequence:

1. Dataset is available.
2. Ingestion succeeds.
3. Preprocessing succeeds.
4. EDA outputs are generated.
5. Model training/evaluation succeeds.
6. Pipeline execution is recorded.
7. Prefect displays run status and logs.
8. Scheduled execution occurs every two minutes.
9. Dashboard reflects current results.
10. API endpoints return valid responses.
11. Built-in APIs return the requested application details.

## Step 11.3 – Test Error Handling

Where practical, test a controlled failure:

- Temporarily use an incorrect dataset path.
- Observe the pipeline failure.
- Confirm the failure is logged.
- Restore the correct path.
- Rerun successfully.

Do not leave the project in a failed state before the demonstration.

## Step 11.4 – Run Automated Tests

```powershell
pytest
```

Create tests for at least:

- Dataset loading
- Preprocessing output
- Expected target column
- Pipeline task/flow behavior, where feasible
- API health endpoint

### Phase 11 Validation

- [ ] Full workflow successful
- [ ] Pipeline scheduled and running
- [ ] Dashboard reflects results
- [ ] API tested
- [ ] Error handling demonstrated
- [ ] Tests pass

---

# PHASE 12 – Documentation and Report

Prepare the Word/PDF report according to the assignment submission instructions.

Suggested report structure:

1. Cover Page
2. Assignment Details
3. Project Title
4. Team Members
5. Individual Contributions
6. Business Problem
7. Objectives
8. Proposed Solution
9. Dataset Description and Source
10. System Architecture
11. Technology Stack
12. Data Ingestion
13. Data Preprocessing
14. Exploratory Data Analysis
15. Machine Learning Model and Evaluation
16. DataOps Pipeline
17. Scheduling – Every 2 Minutes
18. Monitoring and Dashboard
19. API Implementation
20. Built-in API Details
21. API Testing and Status Codes
22. Results
23. Challenges
24. Conclusion
25. Future Enhancements
26. References

## Report Quality Guidelines

- Include screenshots with captions.
- Explain what each screenshot proves.
- Do not insert screenshots without context.
- Include actual metrics, not fabricated values.
- Include the dataset source.
- Clearly identify the contribution of every group member.
- Keep the architecture diagram and workflow understandable.
- Ensure screenshots are legible.

---

# PHASE 13 – Demo Video

Prepare a concise end-to-end demonstration video.

## Suggested Demo Order

1. Introduce the business problem.
2. Explain the dataset.
3. Show the project structure.
4. Demonstrate ingestion.
5. Demonstrate preprocessing.
6. Show EDA outputs.
7. Show model results.
8. Demonstrate the pipeline execution.
9. Show Prefect monitoring and logs.
10. Show the 2-minute deployment schedule.
11. Show the dashboard.
12. Demonstrate API endpoints in Swagger.
13. Demonstrate at least four API-retrieved application details.
14. Summarize the solution and results.

Before recording:

- Close irrelevant applications.
- Ensure the dataset is present.
- Ensure services start correctly.
- Wait for a successful pipeline run.
- Ensure the dashboard is populated.
- Avoid showing passwords, tokens, or personal information.

Upload the video to the shared Google Drive location specified for the assignment.

---

# PHASE 14 – Final Submission Checklist

## Data Pipeline – 10 Marks

- [ ] Business problem clearly defined
- [ ] Public dataset selected
- [ ] Dataset ingestion demonstrated
- [ ] Sufficient dataset records
- [ ] Summary statistics shown
- [ ] Missing values checked
- [ ] Numeric missing values imputed where applicable
- [ ] Data types shown
- [ ] Normalization/scaling demonstrated
- [ ] EDA completed
- [ ] Correlation coefficients calculated
- [ ] Numeric/categorical relationships assessed
- [ ] Binning demonstrated
- [ ] Encoding demonstrated
- [ ] Feature importance assessed
- [ ] Univariate visualizations included
- [ ] Bivariate visualizations included
- [ ] DataOps pipeline automated
- [ ] Pipeline scheduled every 2 minutes
- [ ] Activity details logged
- [ ] Cloud/dashboard monitoring demonstrated

## API Access – 5 Marks

- [ ] Built-in APIs used
- [ ] Flow details retrieved
- [ ] Deployment details retrieved
- [ ] At least four application details demonstrated
- [ ] API requests tested
- [ ] Responses documented
- [ ] HTTP status codes verified
- [ ] API screenshots included

## Submission

- [ ] Report saved as Word or PDF
- [ ] Screenshots included with explanations
- [ ] Team member contributions documented
- [ ] File named using the required group ID convention
- [ ] One group member uploads the report
- [ ] Demo video completed
- [ ] Video uploaded to the shared Google Drive
- [ ] Final submission completed before deadline

---

# Recommended Three-Week Execution Plan

## Week 1 – Foundation and Data Analysis

**Day 1**

- Environment setup
- Project structure
- Dataset download

**Day 2**

- Data ingestion
- Dataset validation

**Day 3**

- Preprocessing
- Missing values and data types

**Day 4**

- Normalization, encoding, and outlier analysis

**Day 5**

- EDA: statistics and visualizations

**Day 6**

- Correlation, binning, and feature importance

**Day 7**

- Review and capture screenshots for completed stages

## Week 2 – Modeling, DataOps, and APIs

**Day 8**

- Model training and evaluation

**Day 9**

- Integrate pipeline stages

**Day 10**

- Prefect flow and manual execution

**Day 11**

- Prefect server, deployment, and monitoring

**Day 12**

- Two-minute schedule and logging

**Day 13**

- FastAPI application endpoints

**Day 14**

- Built-in API testing and documentation

## Week 3 – Dashboard, Integration, and Submission

**Day 15**

- Streamlit dashboard – overview and data quality

**Day 16**

- Dashboard – EDA, model, and DataOps

**Day 17**

- End-to-end integration

**Day 18**

- Automated tests and error handling

**Day 19**

- Report preparation and screenshots

**Day 20**

- Demo video preparation and recording

**Day 21**

- Final review, submission, and backup

---

# Execution Rules

1. **Do not skip validation steps.** Confirm the current phase works before proceeding.
2. **Keep the original dataset unchanged.** Save processed datasets separately.
3. **Use reproducible experiments.** Set random seeds and document model configurations.
4. **Avoid data leakage.** Fit preprocessing transformations using training data when evaluating models.
5. **Do not fabricate results.** Report the metrics and screenshots produced by your actual execution.
6. **Capture screenshots continuously.** Do not wait until the end to recreate every result.
7. **Keep logs and outputs organized.** Use consistent folders and run timestamps.
8. **Test the schedule.** A deployment configuration alone is not enough; demonstrate actual scheduled runs.
9. **Demonstrate APIs with real responses.** Include request, response, and status code.
10. **Prioritize assignment requirements.** If time becomes limited, complete the required data pipeline, DataOps schedule/dashboard, and API demonstration before adding optional enhancements.

---

## Definition of Done

The assignment is complete when a reviewer can:

- Understand the business problem.
- See the dataset being ingested.
- Verify preprocessing and EDA.
- Review the analysis and model results.
- Observe the automated pipeline running.
- Confirm the 2-minute schedule and logs.
- View the monitoring dashboard.
- Call the API and receive valid responses.
- See at least four application details retrieved through APIs.
- Review the report and video as evidence of the implementation.
