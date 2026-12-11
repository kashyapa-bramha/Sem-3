# Group 72 — System Architecture

## 1. Overview

The Film-Production Location and Permit Coordination Assistant is a Python application with a Streamlit user interface, a rule-based NLP/dialogue module, session-based conversation memory, backend validation logic, and a local SQLite database.

The architecture separates presentation, language handling, conversation context, business rules, and persistence. This makes the prototype easier to understand, test, and extend.

> **Implementation boundary:** The current chatbot uses configured rules and extraction patterns. It is not connected to a general-purpose LLM, an external AI API, a government permit portal, or a live production calendar. Location and permit records are sample/demo data.

## 2. High-level architecture

```mermaid
flowchart TD
    U([User / Production Coordinator])
    UI["Streamlit Presentation Layer<br/>src/app.py<br/>Dashboard · Navigation · Forms · Chat"]
    NLP["NLP and Dialogue Layer<br/>src/nlp_engine.py<br/>Intent detection · Entity/date extraction"]
    MEM[("Session Conversation Memory<br/>src/memory.py<br/>Selected locations · Follow-up context<br/>Pending booking confirmation")]
    BL["Business Logic Layer<br/>src/backend.py<br/>Permit · Restriction · Availability<br/>Booking validation and operations"]
    DAL["Data Access Layer<br/>src/database.py<br/>SQLite queries · Inserts · Initialization"]
    DB[("SQLite Database<br/>locations · permits · bookings")]
    CSV[("Sample CSV Data<br/>src/data/sample_locations.csv")]
    R([Formatted response / result])

    U --> UI
    UI --> NLP
    NLP <--> MEM
    NLP --> BL
    BL <--> DAL
    DAL <--> DB
    CSV --> DAL
    BL --> NLP
    NLP --> UI
    UI --> R
```

The diagram represents the logical request/response flow. The Streamlit application coordinates the modules. The NLP/dialogue module interprets user messages and uses session memory to resolve follow-up references. The backend applies operational rules and uses the database module for persistent records.

## 3. Component responsibilities

| Component | Location | Responsibility |
|---|---|---|
| Presentation and application entry point | `src/app.py` | Renders the Streamlit dashboard, navigation pages, chatbot, forms, tables, and result messages. |
| NLP and dialogue processing | `src/nlp_engine.py` | Detects supported intents, extracts entities such as location identifiers and dates, and coordinates conversational request handling. |
| Conversation memory | `src/memory.py` | Maintains session context such as selected locations and pending booking confirmation so that follow-up messages can refer to earlier messages. |
| Business logic | `src/backend.py` | Applies location, permit, restriction, date, availability, and booking rules. |
| Database access and initialization | `src/database.py` | Creates/initializes SQLite records and provides database operations used by the application. |
| Sample location data | `src/data/sample_locations.csv` | Provides demonstration location records used to initialize or populate the local database. |
| Automated tests | `tests/` | Holds unit or integration tests. |

## 4. Main request flows

### 4.1 Location, permit, and restriction queries

1. The user enters a message in the Streamlit chatbot.
2. The NLP module identifies the request type and extracts any location or city details.
3. If the message refers to previously mentioned locations (for example, “these locations”), conversation memory supplies the relevant context.
4. The backend retrieves the requested location, permit, or restriction information through the database module.
5. The Streamlit interface displays the response, usually as a message and/or table.
6. Relevant context is retained in the current session for subsequent follow-up messages.

### 4.2 Availability query

1. The user requests availability for a location and filming date.
2. The NLP/dialogue layer extracts the location reference and date.
3. The backend validates the location and date.
4. The database is checked for an existing booking for that location/date.
5. The assistant reports whether the location is available or already booked.

### 4.3 Conversational booking

```mermaid
flowchart TD
    A([User requests a booking])
    B[Extract location and filming date]
    C{Are required details present?}
    D[Ask user for missing details]
    E{Does the location exist and is the date valid?}
    F[Reject request with a useful message]
    G{Is the location available?}
    H[Reject duplicate/conflicting booking]
    I{Is the permit approved and valid?}
    J[Reject booking until permit requirements are met]
    K[Store pending booking in session memory]
    L[Ask user to confirm: Yes or No]
    M{User response}
    N[Create booking in SQLite]
    O[Cancel pending request; do not create booking]
    P([Show booking result])

    A --> B --> C
    C -- No --> D
    C -- Yes --> E
    E -- No --> F
    E -- Yes --> G
    G -- No --> H
    G -- Yes --> I
    I -- No --> J
    I -- Yes --> K --> L --> M
    M -- Yes --> N --> P
    M -- No --> O --> P
```

A booking is created only after the validation checks succeed and the user explicitly confirms. A `No` response cancels the pending conversational request. An existing booking for the same location and date must not be duplicated.

## 5. Data model

The application uses a local SQLite database with three main logical tables:

| Table | Purpose | Typical information |
|---|---|---|
| `locations` | Stores filming-location details. | Location ID, name, city, type, restrictions. |
| `permits` | Stores permit information associated with a location. | Permit ID, location ID, status, validity dates. |
| `bookings` | Stores filming booking records. | Booking ID, location ID, shoot date, booking status. |

The booking workflow checks for a conflict for the requested location/date. The database schema and constraints in `src/database.py` are the implementation source of truth.

## 6. State and persistence

- **Persistent application records:** Location, permit, and booking data are stored in the local SQLite database.
- **Initial/demo data:** Sample location records are supplied in `src/data/sample_locations.csv`.
- **Conversational state:** Follow-up context and pending booking confirmation are maintained in the active Streamlit session.
- **Session boundary:** Session memory should not be described as durable memory across separate browser sessions.
- **Deployment boundary:** A local SQLite database is suitable for this academic prototype; it is not a shared, managed production database.

## 7. Technology choices

| Technology | Role |
|---|---|
| Python | Application and business logic. |
| Streamlit | Web interface and conversational interaction. |
| SQLite | Local relational persistence. |
| Pandas | Tabular data handling/display where used by the application. |
| Python standard library | Date handling, regular expressions, CSV handling, UUID generation, and SQLite connectivity. |
| `unittest` | Python automated test framework, where test modules are provided. |

## 8. Repository mapping

```text
Group_72_Conversational_AI/
├── report/                 # Assignment report and supporting report files
├── src/
│   ├── app.py              # Streamlit entry point
│   ├── backend.py          # Business rules and booking operations
│   ├── database.py         # SQLite setup and data access
│   ├── nlp_engine.py       # Rule-based NLP and dialogue processing
│   ├── memory.py           # Session conversation memory
│   └── data/
│       └── sample_locations.csv
├── tests/                  # Automated test modules
├── evidence/
│   ├── screenshots/        # Captured application/test evidence
│   └── conversation_transcripts.txt
├── docs/
│   ├── ARCHITECTURE.md
│   ├── TEST_MATRIX.md
│   └── architecture.png
├── README.md
├── requirements.txt
├── .env.example
├── CONTRIBUTIONS.md
├── STREAM_LINK.txt
└── .gitignore
```

The tree shows the agreed target structure. Keep actual filenames and paths consistent with the files committed to GitHub. Do not create empty test modules merely to make the tree look complete.

## 9. Known limitations and extension points

1. Intent detection and entity extraction are rule-based and may not understand every wording variation.
2. Conversation memory is session-scoped.
3. Sample locations and permits are demonstration records, not authoritative real-world data.
4. No live government permit, calendar, payment, or notification integration is included.
5. The local SQLite design is intended for a prototype and does not provide production-scale multi-user coordination.
6. The architecture can be extended with an LLM/NLU service, authenticated users, authoritative permit integrations, durable conversation storage, and a managed database in a future phase.
