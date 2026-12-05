# AIMLCZG549 – API-driven Cloud Native Solutions
# Assignment I – Project Report
> **Project:** Predictive Maintenance & Component Failure Risk Analytics  
> **Group ID:** `[Enter group ID]`  
> **Submission date:** `[DD Month YYYY]`

## Cover Page
- Course: AIMLCZG549 – API-driven Cloud Native Solutions
- Assignment: Assignment I
- Project title: Predictive Maintenance & Component Failure Risk Analytics
- Group ID: `[Enter group ID]`

### Group Members
| No. | Student name | Student ID | Contribution |
|---:|---|---|---|
| 1 | `[Name]` | `[ID]` | `[Contribution]` |
| 2 | `[Name]` | `[ID]` | `[Contribution]` |
| 3 | `[Name]` | `[ID]` | `[Contribution]` |
| 4 | `[Name]` | `[ID]` | `[Contribution]` |

---

## 1. Executive Summary
[Summarize the business problem, dataset, implemented pipeline, DataOps automation, dashboard, API access, and actual results. Complete this section last.]

---

## 2. Business Understanding
### 2.1 Business Problem
[Describe the operational problem and why it matters.]

### 2.2 Project Objectives
1. [Objective]
2. [Objective]
3. [Objective]

### 2.3 Proposed Solution
[Explain how the application addresses the problem.]

### 2.4 Scope
**Included:** [List implemented capabilities.]  
**Not included:** [List exclusions, if any.]

---

## 3. Dataset Description and Ingestion
### 3.1 Dataset Source
| Attribute | Details |
|---|---|
| Dataset | AI4I 2020 Predictive Maintenance Dataset |
| Public source URL | `[URL]` |
| File name | `ai4i2020.csv` |
| Format | CSV |
| Records | `[Actual count]` |
| Columns | `[Actual count]` |
| Target variable | `Machine failure` |

### 3.2 Feature Description
| Column | Description | Data type | Role |
|---|---|---|---|
| `[Name]` | `[Description]` | `[Type]` | `[Feature/Target/Identifier]` |

### 3.3 Ingestion Method
[Describe file acquisition, loading, validation, and logging.]

### 3.4 Ingestion Results
| Check | Actual result |
|---|---|
| File exists and is readable | `[Result]` |
| Records loaded | `[Count]` |
| Columns loaded | `[Count]` |
| Data types inspected | `[Result]` |

**Figure 1 – Dataset source/file:** `[Insert screenshot]`  
*Explanation:* [What this screenshot demonstrates.]

**Figure 2 – Ingestion output:** `[Insert screenshot]`  
*Explanation:* [Explain successful loading and validation.]

---

## 4. Data Preprocessing
### 4.1 Preprocessing Workflow
[Describe the order of preprocessing operations.]

### 4.2 Summary Statistics
[Insert summary statistics table/output and explain important observations.]

### 4.3 Missing-Value Analysis and Imputation
| Column | Missing count | Missing % | Treatment |
|---|---:|---:|---|
| `[Column]` | `[Count]` | `[Percent]` | `[Method / none required]` |

[Explain numeric imputation strategy. If no missing values exist, state that.]

### 4.4 Data Types and Duplicates
| Column/check | Before | After | Action |
|---|---|---|---|
| `[Column or duplicate check]` | `[Value]` | `[Value]` | `[Action]` |

### 4.5 Outlier Analysis
[Describe method (e.g. IQR), findings, and whether outliers were retained or removed. Explain why.]

### 4.6 Normalization / Scaling
| Feature | Method | Reason |
|---|---|---|
| `[Feature]` | `[Scaler]` | `[Reason]` |

[Explain how fitting transformations was handled to avoid data leakage, if model evaluation is performed.]

### 4.7 Categorical Encoding
| Feature | Encoding method | Reason |
|---|---|---|
| `[Feature]` | `[Method]` | `[Reason]` |

### 4.8 Preprocessing Output
[State final dimensions, output file path, and data-quality results.]

**Figure 3 – Preprocessing/data-quality output:** `[Insert screenshot]`  
*Explanation:* [Describe what is demonstrated.]

---

## 5. Exploratory Data Analysis (EDA)
### 5.1 EDA Objectives
[Explain the questions explored.]

### 5.2 Univariate Analysis
Include distributions of the target, numeric features, and categorical features.

**Figure 4 – Machine failure distribution:** `[Insert chart]`  
*Observation:* [Interpret actual distribution.]

**Figure 5 – Numeric feature distribution:** `[Insert chart]`  
*Observation:* [Interpret actual distribution.]

**Figure 6 – Categorical feature distribution:** `[Insert chart]`  
*Observation:* [Interpret actual distribution.]

### 5.3 Bivariate Analysis
**Figure 7 – Operating feature vs. machine failure:** `[Insert chart]`  
*Observation:* [Explain the observed relationship.]

**Figure 8 – Categorical feature vs. machine failure:** `[Insert chart]`  
*Observation:* [Explain the observed relationship.]

[Add further charts and concise interpretations.]

### 5.4 Correlation Analysis
[Describe the coefficient/method used and the features included.]

**Figure 9 – Correlation heatmap:** `[Insert chart]`

| Feature 1 | Feature 2 | Coefficient | Interpretation |
|---|---|---:|---|
| `[Feature]` | `[Feature]` | `[Value]` | `[Observation]` |

[Discuss relevant positive/negative correlations. Do not interpret correlation as causation.]

### 5.5 Numeric and Categorical Relationships
[Explain the method used to analyze relationships involving categorical features.]

### 5.6 Binning
| Feature | Bin | Range / definition |
|---|---|---|
| `[Feature]` | `[Low]` | `[Range]` |
| `[Feature]` | `[Medium]` | `[Range]` |
| `[Feature]` | `[High]` | `[Range]` |

[Explain bin boundaries and why binning was used. Insert output/chart.]

### 5.7 Encoding
[Identify the categorical variable, encoding method, and resulting representation.]

### 5.8 Feature Importance
[Describe the technique and model used to assess feature importance.]

**Figure 10 – Feature importance:** `[Insert chart]`  
*Observation:* [Discuss actual most important features.]

### 5.9 EDA Summary
[Summarize key findings from univariate/bivariate analysis, correlations, binning, encoding, and feature importance.]

---

## 6. DataOps Pipeline and Automation
### 6.1 DataOps Design
[Explain which activities are automated and why.]

### 6.2 Pipeline Architecture
**Figure 11 – Implemented pipeline architecture:** `[Insert diagram]`

[Describe the actual flow, for example: data source → ingestion → validation → preprocessing → EDA → outputs/monitoring.]

### 6.3 Pipeline Components
| Stage | Module / task | Description |
|---|---|---|
| Ingestion | `[Name]` | `[Description]` |
| Preprocessing | `[Name]` | `[Description]` |
| EDA | `[Name]` | `[Description]` |
| Logging | `[Name]` | `[Description]` |
| Monitoring | `[Name]` | `[Description]` |

### 6.4 Workflow Execution
[Explain orchestration, task sequence, status tracking, and error handling.]

**Figure 12 – Pipeline execution:** `[Insert screenshot]`

### 6.5 Two-Minute Schedule
| Attribute | Actual configuration |
|---|---|
| Orchestration tool | `[Tool]` |
| Deployment | `[Name]` |
| Schedule type | `[Type]` |
| Interval | **2 minutes / 120 seconds** |
| Evidence of scheduled runs | `[Run IDs/timestamps]` |

[Explain how the schedule was configured and verified through actual scheduled executions.]

**Figure 13 – Deployment schedule:** `[Insert screenshot]`

### 6.6 Logging and Activity Tracking
[Describe recorded run ID, timestamps, stage, status, duration, record count, and errors.]

**Figure 14 – Run history/logs:** `[Insert screenshot]`

### 6.7 Dashboard Monitoring
[Explain how pipeline activity is displayed on the cloud/monitoring dashboard.]

**Figure 15 – Monitoring dashboard:** `[Insert screenshot]`

---

## 7. Application Dashboard
### 7.1 Overview
[Describe dashboard purpose and implementation technology.]

### 7.2 Dashboard Contents
| Section | Information shown |
|---|---|
| Project overview | `[Actual information]` |
| Data quality | `[Actual information]` |
| EDA | `[Charts/metrics]` |
| Pipeline monitoring | `[Runs/status/logs]` |
| API details | `[Retrieved details]` |
| Optional model analytics | `[Metrics, if implemented]` |

**Figure 16 – Dashboard overview:** `[Insert screenshot]`  
**Figure 17 – Analytical section:** `[Insert screenshot]`  
**Figure 18 – Monitoring section:** `[Insert screenshot]`

[Add a short explanation under each screenshot.]

---

## 8. API Access and Testing
### 8.1 Objective and Implementation
[Explain how APIs are used to retrieve application details, including flow and deployment information.]

| Attribute | Details |
|---|---|
| API platform/framework | `[Name]` |
| Base URL | `[URL]` |
| API documentation URL | `[URL]` |
| Testing tool | `[Swagger / Postman / Requests / other]` |

### 8.2 Built-in API Details Retrieved
Document at least four distinct application details retrieved through built-in APIs.

| No. | Detail retrieved | API endpoint/operation | Actual returned information |
|---:|---|---|---|
| 1 | Flow information | `[Endpoint]` | `[Fields/values]` |
| 2 | Deployment information | `[Endpoint]` | `[Fields/values]` |
| 3 | Flow-run information | `[Endpoint]` | `[Fields/values]` |
| 4 | Run state / schedule / logs | `[Endpoint]` | `[Fields/values]` |

### 8.3 API Test Cases
Repeat this subsection for each tested API.

#### API Test `[Number]` – `[Name]`
| Attribute | Details |
|---|---|
| HTTP method | `[GET/POST/etc.]` |
| Endpoint | `[URL]` |
| Purpose | `[Purpose]` |
| Request parameters/body | `[Actual request or none]` |
| Expected status | `[Code]` |
| Actual status | `[Code]` |
| Result | `[Pass/Fail]` |

**Request**
```http
[Insert actual request]
```

**Response**
```json
{
  "replace": "with actual response"
}
```

**Figure `[N]` – API request and response:** `[Insert screenshot]`  
*Explanation:* [Explain request, response, and status code.]

### 8.4 API Test Summary
| No. | Endpoint | Method | Expected status | Actual status | Result |
|---:|---|---|---:|---:|---|
| 1 | `[Endpoint]` | `[Method]` | `[Code]` | `[Code]` | `[Pass/Fail]` |
| 2 | `[Endpoint]` | `[Method]` | `[Code]` | `[Code]` | `[Pass/Fail]` |
| 3 | `[Endpoint]` | `[Method]` | `[Code]` | `[Code]` | `[Pass/Fail]` |
| 4 | `[Endpoint]` | `[Method]` | `[Code]` | `[Code]` | `[Pass/Fail]` |

### 8.5 API Results
[Summarize the application details retrieved, request/response testing, and status-code verification.]

---

## 9. Optional Machine Learning Model and Evaluation
> Keep this section only if a predictive model is actually implemented. Do not present this optional enhancement as an explicit assignment requirement.

### 9.1 Prediction Objective and Target
[Describe the prediction task and target variable.]

### 9.2 Features and Data Split
[Document selected features, excluded columns, train/test split, and random seed.]

### 9.3 Models
| Model | Configuration |
|---|---|
| `[Model 1]` | `[Parameters]` |
| `[Model 2]` | `[Parameters]` |

### 9.4 Evaluation
| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| `[Model 1]` | `[Value]` | `[Value]` | `[Value]` | `[Value]` |

[Discuss actual results and class imbalance where relevant. Insert confusion matrix if available.]

---

## 10. Testing and Validation
### 10.1 Functional Tests
| Test ID | Component | Test | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| T01 | Ingestion | `[Test]` | `[Expected]` | `[Actual]` | `[Pass/Fail]` |
| T02 | Preprocessing | `[Test]` | `[Expected]` | `[Actual]` | `[Pass/Fail]` |
| T03 | EDA | `[Test]` | `[Expected]` | `[Actual]` | `[Pass/Fail]` |
| T04 | DataOps schedule | `[Test]` | `[Expected]` | `[Actual]` | `[Pass/Fail]` |
| T05 | Dashboard | `[Test]` | `[Expected]` | `[Actual]` | `[Pass/Fail]` |
| T06 | API | `[Test]` | `[Expected]` | `[Actual]` | `[Pass/Fail]` |

### 10.2 Error Handling
[Describe controlled failure tests, logging, and recovery.]

### 10.3 Test Summary
| Total tests | Passed | Failed | Not run |
|---:|---:|---:|---:|
| `[Count]` | `[Count]` | `[Count]` | `[Count]` |

---

## 11. Results and Discussion
[Summarize actual ingestion, preprocessing, EDA, DataOps scheduling, monitoring, dashboard, and API outcomes. Include model results only if implemented.]

---

## 12. Challenges and Resolutions
| No. | Challenge | Impact | Resolution |
|---:|---|---|---|
| 1 | `[Challenge]` | `[Impact]` | `[Resolution]` |
| 2 | `[Challenge]` | `[Impact]` | `[Resolution]` |

---

## 13. Individual Contributions
| Group member | Activities performed | Deliverables/evidence |
|---|---|---|
| `[Member 1]` | `[Specific work]` | `[Modules/report/screenshots]` |
| `[Member 2]` | `[Specific work]` | `[Modules/report/screenshots]` |
| `[Member 3]` | `[Specific work]` | `[Modules/report/screenshots]` |
| `[Member 4]` | `[Specific work]` | `[Modules/report/screenshots]` |

---

## 14. Conclusion
[State what was implemented, how it addresses the business problem, and which objectives were achieved. Refer only to demonstrated results.]

---

## 15. Future Enhancements
1. [Enhancement]
2. [Enhancement]
3. [Enhancement]

---

## 16. References
List the dataset source, official technology documentation, and other sources actually used. Use a consistent citation style.

1. `[Dataset title, organization, URL, access date]`
2. `[Documentation title, organization, URL, access date]`
3. `[Additional reference]`

---

## Appendix A – Final Project Structure
[Insert the final project folder structure.]

---

## Appendix B – Execution Commands
| Component | Command |
|---|---|
| Activate virtual environment | `[Command]` |
| Run ingestion | `[Command]` |
| Run preprocessing | `[Command]` |
| Run EDA | `[Command]` |
| Run pipeline | `[Command]` |
| Start orchestration server | `[Command]` |
| Start API | `[Command]` |
| Start dashboard | `[Command]` |
| Run tests | `[Command]` |

---

## Appendix C – Additional Screenshots
[Insert any additional implementation screenshots not included in the main report.]

---

## Report Preparation Checklist
- [ ] Replace all placeholders with actual project information.
- [ ] Remove sections for features not implemented.
- [ ] Use actual outputs, metrics, API responses, and screenshots.
- [ ] Add a figure number, caption, and explanation for every screenshot.
- [ ] Do not include passwords, tokens, or private credentials.
- [ ] Show evidence of actual scheduled runs at two-minute intervals.
- [ ] Demonstrate at least four application details retrieved through built-in APIs.
- [ ] Clearly state each group member's contribution.
- [ ] Ensure the report matches the code and demonstration video.
- [ ] Save as `<groupid.docx>` or `<groupid.pdf>` as required.
