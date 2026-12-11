# Group 72 — Film-Production Location and Permit Coordination Assistant

A conversational application for exploring filming locations, checking permit information and location restrictions, checking date availability, and managing filming bookings.

**Programme:** BITS Pilani Work Integrated Learning Programme (WILP)
**Group:** 72
**GitHub repository:** [https://](https://github.com/kashyapa-bramha/Sem-3/tree/2ad170b6d5533116f2db634d82342dfe9fc43b36/CONAI/AS-1)[github.com/kashyapa-bramha/Sem-3/tree/2ad170b6d5533116f2db634d82342dfe9fc43b36/CONAI/AS-1](https://github.com/kashyapa-bramha/Sem-3/tree/2ad170b6d5533116f2db634d82342dfe9fc43b36/CONAI/AS-1)
**Deployed Streamlit application:** [grp72-krv.streamlit.app](https://grp72-krv.streamlit.app/) 

> **Implementation note:** The chatbot currently uses rule-based intent detection and entity extraction. It is not connected to a large language model (LLM), external AI API, government permit portal, or live production scheduling system. Location and permit records are synthetic demonstration data.

## 1. Project purpose

Film production planning requires teams to identify suitable filming locations, understand location-specific restrictions, verify permit information, check date availability, and avoid conflicting reservations. This project brings these demonstration workflows together in one Streamlit application with a conversational interface.

The assistant supports users in:

1. Discovering sample filming locations by city.
2. Checking permit status for one or more locations.
3. Reviewing location-specific restrictions.
4. Checking whether a location is already booked on a requested date.
5. Validating location, permit, date, and availability before booking.
6. Confirming or cancelling a pending chatbot booking using a `Yes` or `No` response.
7. Viewing existing booking records.
8. Asking follow-up questions using context retained during the active Streamlit session.

**Intended users:** Production coordinators and crew members who need to review location information and initiate filming booking requests.

**Project boundary:** This is an academic prototype. It records demonstration bookings in a local SQLite database; it does not reserve a real venue or obtain a real filming permit.

## 2. Main features

| Feature                     | Description                                                                                  |
| --------------------------- | -------------------------------------------------------------------------------------------- |
| Location discovery          | Displays sample locations, city, type, and restrictions.                                     |
| Permit checking             | Retrieves recorded permit status for selected locations.                                     |
| Restriction lookup          | Displays restrictions associated with a location.                                            |
| Availability checking       | Checks the local booking database for an existing booking on the requested date.             |
| Booking validation          | Validates location existence, date, permit status/validity, and availability before booking. |
| Conversational confirmation | Requests `Yes` or `No` before completing or cancelling a pending chatbot booking.        |
| Booking history             | Displays booking records stored in SQLite.                                                   |
| Conversation memory         | Retains relevant context during the active Streamlit session.                                |
| Testing and administration  | Provides the testing/administration interface available in the application.                  |

## 3. System architecture

The application follows a layered design. The Streamlit interface receives user input, the NLP/dialogue component interprets it, conversation memory resolves follow-up references, the backend applies business rules, and the database component reads or writes SQLite records.

### 3.1 Request and response flow

```text
+-------------------------------+
|             User              |
|       Chat message / UI        |
+---------------+---------------+
                |
                v
+-------------------------------+
|          Streamlit UI         |
|            src/app.py         |
| Navigation, forms, chatbot    |
+---------------+---------------+
                |
                v
+-------------------------------+
|       NLP / Dialogue Logic    |
|        src/nlp_engine.py      |
| Intent and entity extraction  |
+---------------+---------------+
                |
                v
+-------------------------------+
|       Conversation Memory     |
|          src/memory.py        |
| Session context and follow-up |
| reference resolution          |
+---------------+---------------+
                |
                v
+-------------------------------+
|         Business Logic        |
|         src/backend.py        |
| Permit/date/availability and  |
| booking validation            |
+---------------+---------------+
                |
                v
+-------------------------------+
|         Database Layer        |
|        src/database.py        |
| SQLite operations and         |
| sample-data initialization    |
+---------------+---------------+
                |
                v
+-------------------------------+
|          SQLite DB            |
|    locations / permits /      |
|           bookings            |
+---------------+---------------+
                |
                v
+-------------------------------+
|      Response in Streamlit    |
+-------------------------------+
```

Conversation memory retains relevant context for follow-up questions. The backend uses the database layer for persistence and record retrieval.

### 3.2 Component responsibilities

| Component                | File                              | Responsibility                                                                            |
| ------------------------ | --------------------------------- | ----------------------------------------------------------------------------------------- |
| User interface           | `src/app.py`                    | Streamlit pages, navigation, chatbot interface, forms, tables, and result display.        |
| NLP and dialogue manager | `src/nlp_engine.py`             | Rule-based intent detection, entity extraction, and request interpretation.               |
| Conversation memory      | `src/memory.py`                 | Maintains session context such as selected locations, dates, and pending booking details. |
| Business logic           | `src/backend.py`                | Applies location, date, permit, availability, restriction, and booking rules.             |
| Database access          | `src/database.py`               | Creates SQLite tables, initializes sample records, and performs database operations.      |
| Sample data              | `src/data/sample_locations.csv` | Supplies demonstration filming-location records.                                          |

### 3.3 Data model

| Table         | Purpose                                              | Example information                                  |
| ------------- | ---------------------------------------------------- | ---------------------------------------------------- |
| `locations` | Stores filming-location details.                     | Location ID, name, city, type, restrictions.         |
| `permits`   | Stores permit information associated with locations. | Permit ID, location ID, status, validity dates.      |
| `bookings`  | Stores filming booking records.                      | Booking ID, location ID, shoot date, booking status. |

The booking logic prevents a second booking for the same location and shoot date.

## 4. Technology stack

| Technology              | Usage                                                                                         |
| ----------------------- | --------------------------------------------------------------------------------------------- |
| Python                  | Application, NLP rules, and business logic.                                                   |
| Streamlit               | Web-based user interface and chatbot interaction.                                             |
| SQLite                  | Local relational data storage.                                                                |
| Pandas                  | Tabular data handling and display.                                                            |
| Python standard library | Date handling, regular expressions, CSV processing, UUID generation, and SQLite connectivity. |
| `unittest`            | Automated unit testing.                                                                       |

A separate database server is not required.

## 5. Repository structure

The intended submission layout is:

```text
Group_72_Conversational_AI/
├── report/
│   └── Group_72_PhaseI_Final_Report.docx
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── backend.py
│   ├── database.py
│   ├── nlp_engine.py
│   ├── memory.py
│   └── data/
│       └── sample_locations.csv
├── tests/
│   └── test_core.py
├── evidence/
│   ├── screenshots/
│   └── conversation_transcripts.txt
├── docs/
│   ├── ARCHITECTURE.md
│   ├── architecture.png
│   └── TEST_MATRIX.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── CONTRIBUTIONS.md
└── STREAM_LINK.txt
```

## 6. Prerequisites

- Python 3.9 or newer (Python 3.11 or 3.12 is recommended where available).
- `pip`, the Python package installer.
- A terminal: Linux Terminal, Windows PowerShell, or Command Prompt.
- Git, if cloning the repository.
- A modern web browser.

Check the installed Python version:

**Linux**

```bash
python3 --version
```

**Windows**

```powershell
python --version
```

SQLite is accessed through Python's standard library; a separate SQLite server is not required.

## 7. Setup and installation

### 7.1 Obtain the project

```bash
git clone https://github.com/rahullshinde/Group_72_Conversational_AI.git
cd Group_72_Conversational_AI
```

Alternatively, download and extract the GitHub ZIP. Open the terminal in the project root, where `requirements.txt` is located.

### 7.2 Create and activate a virtual environment (recommended)

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If a Linux lab environment does not provide `venv` or does not permit virtual-environment creation, use the Python environment provided by the lab. Do not run system package-manager commands unless the environment provides them and grants the required permissions.

### 7.3 Install dependencies

With the intended Python environment selected:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project dependencies listed in `requirements.txt` are `streamlit` and `pandas`. If your environment uses `python3` rather than `python`, use `python3 -m pip` for these commands.

### 7.4 Environment configuration

The current implementation does not require API keys, passwords, or external service credentials. `.env.example` is a template for possible future configuration. No `.env` file is required to run the current prototype.

## 8. Run the application

Run from the project root:

```bash
python -m streamlit run src/app.py
```

If the environment uses `python3`:

```bash
python3 -m streamlit run src/app.py
```

Streamlit prints a local URL, usually:

```text
http://localhost:8501
```

Open the displayed address in a browser. In a remote lab, use the browser preview or port-forwarding mechanism provided by that environment.

**Deployed Streamlit application:**
https://group72conversationalai-f6vfqd2vln8b8qceaa374b.streamlit.app/

The deployed link is provided for demonstration. The commands above explain how to run the source project locally.

### Database initialization

The application initializes its SQLite database when it starts, using the database module and sample data in `src/data/sample_locations.csv`. The database is local to the execution environment, not a shared production database.

## 9. Expected inputs and outputs

The chatbot accepts natural-language requests supported by the rules and patterns implemented in the NLP module. Use the sample location IDs and dates available in the database.

### 9.1 Sample location records

| Location ID | Location name  | City      | Type       | Restriction                      |
| ----------- | -------------- | --------- | ---------- | -------------------------------- |
| L001        | Palace Grounds | Bangalore | Outdoor    | Noise restrictions after 10 PM   |
| L002        | Heritage Villa | Mysore    | Indoor     | No structural modifications      |
| L003        | Riverside Park | Bangalore | Outdoor    | Environmental clearance required |
| L004        | Old Fort       | Mysore    | Historical | No heavy equipment               |
| L005        | City Studio    | Bangalore | Studio     | Maximum 50 people                |

These are synthetic records for academic demonstration, not verified real-world venues.

### 9.2 Example chatbot inputs and expected behaviour

| Example input                                      | Expected behaviour                                                                                         |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `Show me locations in Bangalore`                 | Displays matching Bangalore locations, such as L001, L003, and L005.                                       |
| `Check permit status for location L001`          | Displays the permit record/status for L001.                                                                |
| `What are the restrictions for location L001?`   | Displays the restriction recorded for Palace Grounds.                                                      |
| `Is location L001 available on 25 January 2027?` | Checks the booking records for L001 on the requested date and reports availability or an existing booking. |
| `Book location L003 on 26 January 2027`          | Validates location, date, permit, and availability; if valid, asks for confirmation.                       |
| `Yes`                                            | Confirms a pending chatbot booking when confirmation was requested.                                        |
| `No`                                             | Cancels the pending chatbot booking; no booking is created.                                                |
| `Show booking history`                           | Displays booking records stored in SQLite.                                                                 |

Actual outputs depend on the current database contents. A location already booked for a date will be reported as unavailable for that date.

### 9.3 Booking validation

Before creating a chatbot booking, the backend checks:

1. Whether the requested date is valid and can be interpreted.
2. Whether the location ID exists.
3. Whether the location is already booked for that date.
4. Whether a permit record exists.
5. Whether the permit status is approved.
6. Whether the requested filming date is within the permit validity period.

If validation succeeds, the chatbot asks for explicit confirmation. A `Yes` response completes the pending chatbot booking; a `No` response cancels it.

## 10. Testing

Automated unit tests and manual Streamlit scenarios are separate forms of verification.

### 10.1 Automated unit tests

Run from the project root:

**Linux**

```bash
python3 -m unittest discover -s tests -v
```

**Windows**

```powershell
python -m unittest discover -s tests -v
```

**Observed result:** The team ran the test command in the Prayogshala Linux environment. The terminal output showed **11 tests run and all 11 passed (`OK`)**.

The executed tests covered:

- Intent detection for availability, booking, booking history, permit, and restrictions.
- Location ID extraction, including an invalid location ID.
- Unknown-intent handling.
- Conversation memory initialization, date/context resolution, and preservation of a pending booking.

Re-run the tests against the exact final commit before submission. If the test code changes, update this result to match the latest execution.

### 10.2 Manual application tests

Manual scenarios were executed through the Streamlit chatbot. They included:

- Location discovery by city.
- Permit status lookup.
- Location restriction lookup.
- Availability checking.
- Multi-turn follow-up questions using previously selected locations.
- Successful booking after explicit confirmation.
- Booking cancellation after a `No` response.
- Invalid location handling.
- Incomplete booking request handling.
- Duplicate booking prevention.

The detailed test cases, expected results, observed results, and evidence are maintained in `docs/TEST_MATRIX.md` and the `evidence/` folder. Keep manual UI screenshots separate from automated test output.

## 11. Limitations and assumptions

1. **Rule-based NLP:** Intent detection and entity extraction use configured rules, keywords, and patterns. Unexpected phrasing may not be interpreted correctly.
2. **No LLM integration:** The application does not call a large language model or external generative-AI service.
3. **Synthetic demonstration data:** Sample locations and permit records are for testing and demonstration; they are not verified real-world records.
4. **No permit-authority integration:** The application is not connected to municipal, government, property-owner, or film-permit authority systems.
5. **No live venue calendar:** Availability is determined from the local booking database, not an external venue calendar.
6. **Session-based memory:** Conversation context is retained during the active Streamlit session. It is not a persistent user profile.
7. **Local SQLite storage:** SQLite is suitable for this prototype but is not configured as a production multi-user database.
8. **Limited language coverage:** The chatbot supports the intents and input patterns implemented in the project; it is not a general-purpose conversational assistant.
9. **No real-world reservation:** A successful booking creates a demonstration record in the local database. It does not reserve a real venue or grant a filming permit.

## 12. Team ownership and contributions

The project is developed by the following Group 72 members:

| Team member        | Registration number |
| ------------------ | ------------------- |
| Karthik S Kashyap  | 2025AA05388         |
| Rahul L Shinde     | 2025AB05058         |
| Viswanatha Reddy M | 2025AA05375         |
| Ashay Viju Gund    | 2024AD05480         |

**Module ownership and individual contributions:** The detailed allocation of modules, work performed, testing responsibilities, and demonstration responsibilities is maintained in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## 13. Project documentation and evidence

| File or folder            | Purpose                                             |
| ------------------------- | --------------------------------------------------- |
| `report/`               | Final Phase I report in DOCX & PDF format.          |
| `docs/ARCHITECTURE.md`  | Detailed architecture description.                  |
| `docs/architecture.png` | Architecture flow diagram.                          |
| `docs/TEST_MATRIX.md`   | Manual test cases and observed results.             |
| `evidence/`             | Streamlit screenshots and conversation transcripts. |
| `CONTRIBUTIONS.md`      | Team ownership and individual contribution record.  |
| `STREAM_LINK.txt`       | Demonstration video link.                           |

## 14. Future enhancements

Possible extensions beyond the current prototype include:

- Integrating an LLM for more flexible natural-language understanding.
- Connecting to verified permit-authority data sources where access is available.
- Integrating real venue calendars and booking services.
- Adding user authentication and role-based access.
- Moving from local SQLite storage to a managed database for multi-user deployment.
- Adding persistent conversation history and audit logs.
- Expanding automated tests for backend validation, database operations, and end-to-end chatbot workflows.

These are proposed enhancements, not functionality currently implemented.

---

**Project:** Film-Production Location and Permit Coordination Assistant
**Group:** 72
**Programme:** BITS Pilani WILP
