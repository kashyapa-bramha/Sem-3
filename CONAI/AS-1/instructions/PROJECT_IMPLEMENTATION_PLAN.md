# PROJECT_IMPLEMENTATION_PLAN.md
# Group 72 — Film-Production Location and Permit Coordination Assistant

**Course:** AIMLCZG521 — Conversational AI (S1-26)  
**Assignment:** Assignment 1 — Phase I (Core Implementation)  
**Group ID:** 72  
**Team size:** 4  
**Project:** Film-Production Location and Permit Coordination Assistant

---

## 1. Purpose of This Document

This document translates the assignment specification into an implementation-ready plan for a four-member team using **VS Code and GitHub Copilot**.

It is intended to be the project's engineering blueprint and working context for AI-assisted development. It defines:

- Problem scope and objectives
- Users and use cases
- Functional and non-functional requirements
- Proposed architecture and technology stack
- Data model
- Conversation and workflow design
- Tool/function interfaces
- Team work allocation
- Implementation milestones
- Testing and evaluation
- Repository structure
- Copilot prompting workflow
- Phase I acceptance criteria
- Possible Phase II extensions

> **Important:** The assignment requirements are mandatory. Technology choices and detailed implementation approaches in this plan are recommendations that the team may refine after discussion and faculty approval.

---

## 2. Project Summary

### 2.1 Problem Statement

Film production requires coordinating filming locations, dates, permissions, restrictions, production needs, and approval status. Information can be spread across documents, messages, spreadsheets, and different stakeholders. A production coordinator may overlook an approval, schedule a location before permission is granted, or fail to account for restrictions.

The proposed assistant provides a conversational interface to help a production team:

1. Discover and review filming locations.
2. Understand location details and restrictions.
3. Track permit and approval requirements/status.
4. Check whether a location is eligible for a proposed filming date.
5. Create and manage filming requests.
6. Identify missing information and outstanding approvals.
7. Prevent a request from being treated as confirmed when mandatory approvals are incomplete.

### 2.2 Target Users

- **Production Coordinator:** coordinates location requests, dates, requirements and approvals.
- **Location Manager:** manages location information, restrictions and permit requirements.
- **Production Team Member:** asks about available locations and request status.
- **Administrator (demo role):** maintains sample location and permit records.

### 2.3 Project Goal

Build a working, context-aware conversational application that supports realistic film-location coordination tasks through a conversational UI and a backend that performs validated operations.

### 2.4 Scope Boundaries

**In scope for Phase I:**

- A small, controlled sample dataset.
- Location search/listing and details.
- Permit requirements and status tracking.
- Date-based request validation.
- Multi-turn conversation context.
- Create/update/cancel a request in the demo system.
- Approval validation and conflict detection.
- Clear confirmations, errors and simulated-action labeling.
- At least five complete use cases and tests.

**Out of scope for Phase I unless time permits:**

- Real government permit submissions.
- Real payment processing.
- Real email/SMS sending.
- Production-grade authentication and authorization.
- Live integrations with municipal systems.
- Complex GIS/map search.
- Legal interpretation of permit rules.
- Autonomous approval of permits.
- Large-scale multi-agent orchestration.

All external actions must be simulated unless an approved real integration is implemented. The assistant must not claim that a real-world permit has been submitted, approved, or a location officially booked when the application only changes its own demo database.

---

## 3. Success Objectives and Measurable Outcomes

| ID | Objective | Phase I success measure |
|---|---|---|
| OBJ-01 | Find locations conversationally | Correctly return relevant locations for supported queries |
| OBJ-02 | Explain location constraints | Display restrictions, facilities and permit requirements from stored data |
| OBJ-03 | Track permit status | Correctly show required permits and status |
| OBJ-04 | Validate requests | Reject or flag requests with missing mandatory approvals or conflicting dates |
| OBJ-05 | Maintain context | Use information from earlier turns without requiring the user to repeat it |
| OBJ-06 | Handle ambiguity | Ask focused clarification questions when required information is missing |
| OBJ-07 | Execute core operations | Create, view, update or cancel demo requests through backend functions |
| OBJ-08 | Fail safely | Handle invalid input and backend errors without crashing or falsely reporting success |
| OBJ-09 | Reproducibility | A reviewer can install and run the project using documented instructions |
| OBJ-10 | Individual ownership | Each of four members can explain and execute their own technical module |

---

## 4. Phase I Functional Requirements

### FR-01 — Conversational Input

The user must be able to submit a natural-language message through the UI.

### FR-02 — Location Search

Support queries such as:

- “Find locations suitable for a night shoot.”
- “Show locations with indoor facilities.”
- “What locations are available near the city centre?”
- “Find locations that can accommodate a 50-person crew.”

Search should use stored location data and return matching results with relevant attributes.

### FR-03 — Location Details

For a selected location, provide:

- Location name and description
- Address or general area
- Type/category
- Capacity
- Facilities
- Available filming periods (sample data)
- Restrictions
- Required permits
- Current permit/approval status

### FR-04 — Permit Requirements

Explain which permits or approvals are required for a location and/or proposed filming activity. Requirements must come from application data or clearly identified rules, not unsupported LLM invention.

### FR-05 — Request Creation

The assistant may create a **demo filming request** after collecting required fields:

- Production/project name
- Location
- Filming date
- Start and end time
- Crew size
- Activity/scene description
- Contact/requester identifier (synthetic for demo)
- Required permit status

The assistant must summarize the request and ask for confirmation before creation.

### FR-06 — Request Status

Allow the user to ask for the status of a request and show:

- Request ID
- Location
- Date/time
- Current status
- Permit checklist
- Missing approvals
- Next action

### FR-07 — Conflict and Eligibility Validation

Before creating or confirming a request, validate:

- Required fields are present.
- Location is active/usable.
- Requested time is within allowed availability.
- No conflicting request exists in the sample schedule.
- Mandatory permits/approvals are present for a confirmed booking.

### FR-08 — Update or Cancel

Allow a demo request to be updated or cancelled. Require confirmation before the operation.

### FR-09 — Multi-turn Context

The assistant should retain information during the current conversation, such as:

- Selected location
- Requested date
- Crew size
- Production name
- Request ID
- Pending action

Example:

User: “Find a warehouse for a night shoot.”  
Assistant: “I found Warehouse A and Warehouse B. Which one?”  
User: “The first one, for next Friday.”  
Assistant should understand the selected location and date context.

### FR-10 — Clarification

Ask only for information required to complete the current operation. Avoid repeating information already supplied in the conversation.

### FR-11 — Safe and Honest Action Reporting

Every operation must have a truthful status:

- `SUCCESS` — backend operation completed successfully.
- `SIMULATED` — operation was simulated and is explicitly described as such.
- `PENDING_CONFIRMATION` — awaiting user confirmation.
- `PENDING_APPROVAL` — a request exists but approval is outstanding.
- `FAILED` — operation failed.
- `REJECTED` — validation prevented the operation.

Never tell the user that a permit was officially submitted or approved unless a real authorized integration confirms it.

---

## 5. Minimum Use Cases

Implement and demonstrate at least these five use cases. More may be added if time permits.

### UC-01 — Search for a Suitable Location

**User input:** “Find an indoor location for a 40-person crew.”

**Expected flow:**
1. Extract search constraints.
2. Search location data.
3. Rank/filter matching locations.
4. Return location names and key attributes.
5. Ask which location the user wants to inspect.

**Success criteria:** Relevant results are returned; unsupported properties are not invented.

### UC-02 — Get Location Details and Restrictions

**User input:** “Tell me more about Location A. Can we film after 10 PM?”

**Expected flow:**
1. Identify selected location from conversation or ask if ambiguous.
2. Retrieve stored details and restrictions.
3. Answer using the retrieved facts.
4. Highlight any restriction relevant to the proposed activity.

**Success criteria:** Answer is grounded in stored data; missing information is clearly stated.

### UC-03 — Check Permit Requirements

**User input:** “What permits do we need for filming at Location A?”

**Expected flow:**
1. Identify location and activity.
2. Retrieve the location's permit rules.
3. List required approvals and current statuses.
4. Identify missing or pending approvals.

**Success criteria:** Correct checklist and status are returned.

### UC-04 — Create a Filming Request

**User input:** “Request Location A for next Friday, 8 PM to midnight, for 30 people.”

**Expected flow:**
1. Extract location/date/time/crew size.
2. Ask for any required missing fields.
3. Check availability and restrictions.
4. Check permit prerequisites.
5. Present a complete summary.
6. Ask for confirmation.
7. Create the request in the backend.
8. Return the request ID and status.

**Success criteria:** No request is created before confirmation; conflicts and missing approvals are handled correctly.

### UC-05 — Check Request Status

**User input:** “What is the status of request REQ-1001?”

**Expected flow:**
1. Retrieve request by ID.
2. Show date, location, status and permit checklist.
3. Explain next required action.

**Success criteria:** Status is accurate and does not imply approval when approval is pending.

### Additional Recommended Use Cases

- UC-06: Modify a request.
- UC-07: Cancel a request with confirmation.
- UC-08: Detect a scheduling conflict.
- UC-09: Handle incomplete or invalid input.
- UC-10: Recover gracefully when a backend function fails.

---

## 6. Proposed Technology Stack

The stack is intentionally lightweight to reduce Phase I implementation risk.

| Layer | Recommended technology | Purpose |
|---|---|---|
| Language | Python 3.11+ | Backend and application logic |
| UI | Streamlit | Fast conversational demo UI |
| LLM interface | Provider-agnostic adapter | Avoid coupling business logic to one model |
| Initial model | A low-cost API model or locally available model | Intent understanding, response formulation and structured extraction |
| Structured data | SQLite | Persist locations, permits and requests |
| Data access | SQLAlchemy or simple repository layer | Consistent persistence interface |
| Validation | Pydantic | Validate model outputs and tool inputs |
| Testing | pytest | Unit and integration tests |
| Configuration | `.env` + environment variables | API key/model configuration |
| Logging | Python logging | Debugging and evidence |
| Version control | Git + GitHub | Collaboration and contribution evidence |

### Technology Selection Principles

- Prefer simple, explainable components.
- Keep LLM calls separate from business rules.
- Use deterministic backend validation for permit and scheduling rules.
- Use synthetic data.
- Do not require a paid model for every test; provide a mock/fallback mode if feasible.
- Keep provider-specific code isolated so the model can be changed.

### Suggested Dependency File

Initial dependency candidates (final versions should be pinned after testing):

```text
streamlit
pydantic
python-dotenv
sqlalchemy
pytest
```

Add the chosen model SDK only when the model provider is finalized.

---

## 7. System Architecture

### 7.1 Logical Components

1. **Presentation Layer**
   - Streamlit chat interface.
   - Display conversation history.
   - Display structured location/request cards.
   - Confirm potentially consequential actions.

2. **Conversation Orchestrator**
   - Receive user message.
   - Read conversation state.
   - Determine next action.
   - Call LLM for intent/parameter extraction where useful.
   - Invoke deterministic backend functions.
   - Build final response.
   - Update conversation state.

3. **LLM Adapter**
   - Provider/model configuration.
   - Prompt templates.
   - Structured output parsing.
   - Error and timeout handling.
   - Mock mode for tests.

4. **Tool/Function Layer**
   - Search locations.
   - Get location details.
   - List permit requirements.
   - Check availability.
   - Create request.
   - Get request status.
   - Update request.
   - Cancel request.

5. **Business Rules Layer**
   - Required-field validation.
   - Date/time validation.
   - Availability and conflict detection.
   - Permit prerequisite checks.
   - Request-state transitions.
   - Confirmation gating.

6. **Persistence Layer**
   - SQLite database.
   - Repository functions.
   - Seed/demo data.

7. **Observability and Evaluation**
   - Application logs.
   - Test results.
   - Conversation transcripts.
   - Tool execution results.
   - Error reporting.

### 7.2 Architecture Diagram

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Chat UI]
    UI --> ORCH[Conversation Orchestrator]
    ORCH --> STATE[Conversation State]
    ORCH --> LLM[LLM Adapter]
    LLM --> ORCH
    ORCH --> TOOLS[Tool / Function Layer]

    TOOLS --> SEARCH[Location Search]
    TOOLS --> DETAILS[Location Details]
    TOOLS --> PERMITS[Permit Checklist]
    TOOLS --> AVAIL[Availability & Conflict Check]
    TOOLS --> REQUEST[Request CRUD]

    SEARCH --> RULES[Business Rules & Validation]
    DETAILS --> DB[(SQLite)]
    PERMITS --> DB
    AVAIL --> DB
    REQUEST --> RULES
    RULES --> DB

    ORCH --> LOG[Logging & Evaluation]
    UI --> LOG
```

### 7.3 Request Processing Flow

```mermaid
flowchart TD
    A[User Message] --> B[Normalize Input]
    B --> C[Read Conversation Context]
    C --> D[Intent & Entity Extraction]
    D --> E{Required Information Available?}
    E -- No --> F[Ask Clarifying Question]
    F --> A
    E -- Yes --> G[Select Backend Function]
    G --> H[Validate Parameters]
    H --> I{Valid?}
    I -- No --> J[Explain Validation Issue]
    I -- Yes --> K[Execute Function]
    K --> L{Operation Result}
    L -- Success --> M[Update State and Respond]
    L -- Failure --> N[Explain Failure Safely]
    L -- Pending Approval --> O[Report Pending Status]
```

---

## 8. Conversation and Orchestration Design

### 8.1 Supported Intent Categories

Start with a small, explicit set:

| Intent | Example | Backend function |
|---|---|---|
| `SEARCH_LOCATION` | “Find a park for filming” | `search_locations` |
| `GET_LOCATION_DETAILS` | “Tell me about Location A” | `get_location_details` |
| `CHECK_PERMITS` | “Which permits are needed?” | `get_permit_requirements` |
| `CHECK_AVAILABILITY` | “Is it available next Friday?” | `check_availability` |
| `CREATE_REQUEST` | “Book/request it for 8 PM” | `create_request` after confirmation |
| `GET_REQUEST_STATUS` | “Check REQ-1001” | `get_request_status` |
| `UPDATE_REQUEST` | “Change the time” | `update_request` after confirmation |
| `CANCEL_REQUEST` | “Cancel the request” | `cancel_request` after confirmation |
| `GENERAL_HELP` | “What can you do?” | No tool |
| `UNKNOWN` | Unsupported request | Clarify or explain limitation |

### 8.2 Structured Intent Output

The LLM should produce validated structured data, not directly execute operations.

Illustrative schema:

```json
{
  "intent": "CREATE_REQUEST",
  "entities": {
    "location_id": null,
    "location_name": null,
    "date": null,
    "start_time": null,
    "end_time": null,
    "crew_size": null,
    "production_name": null,
    "activity": null,
    "request_id": null
  },
  "missing_fields": [],
  "clarification_question": null,
  "confidence": 0.0
}
```

Validate this response with Pydantic. If parsing fails, use a safe fallback response or ask the user to rephrase.

### 8.3 Conversation State

Keep state for the active session. Suggested structure:

```python
{
    "messages": [],
    "selected_location_id": None,
    "active_request_id": None,
    "draft_request": {},
    "pending_action": None,
    "awaiting_confirmation": False,
    "last_intent": None
}
```

Do not assume that session state is permanent user memory. Phase I only needs session-level context unless persistent conversation memory is explicitly added.

### 8.4 Confirmation Policy

Require explicit confirmation before:

- Creating a request.
- Updating a request.
- Cancelling a request.
- Any external or irreversible operation.

Confirmation should be tied to a summarized action. If the user changes important parameters, show the updated summary and ask for confirmation again.

---

## 9. Data Model

### 9.1 Location

Suggested fields:

| Field | Type | Description |
|---|---|---|
| `location_id` | String/PK | Unique ID |
| `name` | String | Location name |
| `category` | String | Park, warehouse, studio, street, etc. |
| `description` | Text | Location overview |
| `area` | String | General locality |
| `address` | String | Synthetic/demo address |
| `capacity` | Integer | Maximum supported crew |
| `facilities` | JSON/Text | Facilities |
| `restrictions` | JSON/Text | Rules/constraints |
| `active` | Boolean | Whether location is usable |
| `availability_notes` | Text | Demo availability notes |

### 9.2 Permit

| Field | Type | Description |
|---|---|---|
| `permit_id` | String/PK | Permit record ID |
| `location_id` | FK | Related location |
| `permit_name` | String | Permit/approval name |
| `description` | Text | Why required |
| `mandatory` | Boolean | Mandatory or conditional |
| `status` | Enum | NOT_STARTED, PENDING, APPROVED, REJECTED |
| `authority` | String | Responsible authority (sample data) |
| `notes` | Text | Additional information |

### 9.3 Filming Request

| Field | Type | Description |
|---|---|---|
| `request_id` | String/PK | e.g., REQ-1001 |
| `production_name` | String | Production/project |
| `location_id` | FK | Requested location |
| `date` | Date | Filming date |
| `start_time` | Time | Start |
| `end_time` | Time | End |
| `crew_size` | Integer | Number of people |
| `activity` | Text | Planned activity |
| `status` | Enum | DRAFT, PENDING_APPROVAL, APPROVED, REJECTED, CANCELLED |
| `created_at` | DateTime | Creation timestamp |
| `updated_at` | DateTime | Last update |

### 9.4 Request Permit Checklist

Permit checklist may be represented by a relation between request and permit, or generated from location requirements and stored statuses. For the simplest Phase I implementation, use a separate table if request-specific permit status is needed.

### 9.5 Demo Dataset

Create at least 5–8 synthetic locations representing varied cases:

- Outdoor park
- Warehouse
- Indoor studio
- Heritage building
- Public street
- Rooftop
- Waterfront/industrial location

Populate different capacities, restrictions, required permits, facilities and availability so tests exercise multiple paths.

Do not use real personal contact details or represent synthetic permit records as official government records.

---

## 10. Backend Functions / Tool Contracts

Implement functions independently of the LLM.

### 10.1 `search_locations`

**Input:**

```json
{
  "category": null,
  "area": null,
  "minimum_capacity": null,
  "required_facilities": [],
  "activity": null
}
```

**Output:** List of matching locations and relevant attributes.

### 10.2 `get_location_details`

**Input:** `location_id` or unambiguous location name.

**Output:** Location description, facilities, restrictions, permits and relevant availability.

### 10.3 `get_permit_requirements`

**Input:** `location_id`, optional activity.

**Output:** Required/conditional permits and current sample status.

### 10.4 `check_availability`

**Input:** Location ID, date, start time, end time, crew size.

**Output:**

```json
{
  "available": false,
  "conflicts": [],
  "restriction_violations": [],
  "missing_permits": [],
  "reason": "Human-readable explanation"
}
```

### 10.5 `create_request`

Only called after user confirmation and validation.

**Input:** Validated request fields.

**Output:** Request ID, status and permit checklist.

### 10.6 `get_request_status`

**Input:** Request ID.

**Output:** Request record, status and outstanding requirements.

### 10.7 `update_request`

**Input:** Request ID and validated changes.

**Output:** Updated request and status.

### 10.8 `cancel_request`

**Input:** Request ID.

**Output:** Cancellation result.

### 10.9 Tool Design Rules

- Validate every input.
- Return structured results.
- Never rely solely on LLM reasoning for availability, conflicts, permits or status.
- Use deterministic business rules.
- Provide clear error messages.
- Log operation and result.
- Keep functions callable directly from tests.
- Tool outputs should not contain secrets.

---

## 11. Business Rules

Implement the following initial rules in deterministic Python code:

1. A location must exist and be active.
2. Crew size must be positive and not exceed location capacity.
3. End time must be after start time.
4. A request must have all mandatory fields.
5. Requests for the same location may not overlap in time unless an explicit rule allows it.
6. Location restrictions must be checked against the activity/time/crew fields available in the dataset.
7. Mandatory permits must be approved before a request can be marked `APPROVED` or `CONFIRMED`.
8. A request with missing approvals may be created as `PENDING_APPROVAL` if the workflow allows it, but it cannot be presented as confirmed.
9. A user must confirm before create/update/cancel operations.
10. If a backend operation fails, report failure; do not fabricate a request ID or success.
11. Unsupported or unknown rules should be identified as “not available in the demo system” rather than invented.
12. The application is an assistant and coordination prototype, not an official permitting authority.

---

## 12. UI Plan

### Main Screen

- Application title and short disclaimer.
- Chat area with user and assistant messages.
- Input box.
- Clear/new conversation control.
- Sidebar with:
  - Demo data overview
  - Available locations
  - Active requests
  - System mode (LLM or mock)
  - Optional debug/tool trace toggle

### Structured Result Display

Use readable cards/tables for:

- Location search results
- Location details
- Permit checklist
- Availability result
- Request summary
- Request status

### UX Principles

- Do not overwhelm the user with raw JSON.
- Use conversational responses for explanations.
- Use structured UI for facts and status.
- Show request IDs prominently.
- Distinguish pending, approved, rejected and cancelled.
- Label simulated actions clearly.
- Provide a clear next step.

---

## 13. Error Handling and Safety

### Expected Error Cases

- Invalid date.
- Date in the past.
- End time before start time.
- Unknown location.
- Unknown request ID.
- Crew size exceeds capacity.
- Schedule conflict.
- Missing required field.
- Permit not approved.
- Invalid model output.
- LLM provider unavailable.
- Database error.
- Tool timeout.
- User cancels confirmation.
- User asks for unsupported real-world submission.

### Error Response Principles

1. Explain the problem in plain language.
2. Identify what information is missing or invalid.
3. Offer the next reasonable step.
4. Preserve conversation context where appropriate.
5. Do not expose stack traces in the UI.
6. Log technical details for debugging.
7. Never claim an action succeeded if it failed.

---

## 14. Testing and Evaluation Plan

### 14.1 Test Categories

- Unit tests for validation/business rules.
- Tool/function tests.
- Database repository tests.
- Conversation flow tests.
- UI smoke test/manual verification.
- Negative and edge-input tests.
- Multi-turn context tests.

### 14.2 Minimum Test Matrix

| Test ID | Scenario | Expected result |
|---|---|---|
| T01 | Search indoor locations | Matching locations returned |
| T02 | Search by crew capacity | Locations below capacity excluded |
| T03 | Retrieve location details | Correct stored details returned |
| T04 | Ask permit requirements | Correct checklist returned |
| T05 | Request an available time | Availability checked correctly |
| T06 | Request a conflicting time | Conflict detected; no confirmed booking |
| T07 | Crew size exceeds capacity | Request rejected or clarification/error returned |
| T08 | Create request with missing field | Assistant asks for missing field |
| T09 | Create request without confirmation | No write occurs |
| T10 | Create after confirmation | Request created and ID returned |
| T11 | Request status lookup | Correct status displayed |
| T12 | Update request | Change applied only after confirmation |
| T13 | Cancel request | Cancellation only after confirmation |
| T14 | Unknown location | Graceful error and recovery |
| T15 | Invalid date/time | Validation error |
| T16 | Missing permit | Pending/rejected status; never falsely confirmed |
| T17 | LLM/provider unavailable | Mock/fallback or safe error |
| T18 | Multi-turn context | Previously selected location/date reused |
| T19 | Malformed structured model output | Safe recovery |
| T20 | Database/tool failure | Failure reported without false success |

### 14.3 Evaluation Metrics

Use simple, interpretable measures suitable for Phase I.

| Metric | Definition | Target for demo |
|---|---|---|
| Use-case completion rate | Completed supported test scenarios / total supported scenarios | Report actual result; aim ≥ 80% |
| Tool-call correctness | Correct backend function and parameters / tool calls tested | Aim ≥ 90% |
| Constraint validation accuracy | Correctly detected invalid requests / invalid cases | 100% for deterministic rules |
| Context retention | Context-dependent turns handled correctly / context tests | Aim ≥ 80% |
| Clarification correctness | Missing information appropriately requested / clarification tests | Aim ≥ 80% |
| False-success rate | Failed/pending operations incorrectly reported as successful | 0% |
| Error recovery | Errors handled without application crash / error cases | 100% in tested cases |

These are project targets, not claimed results. Record actual measured results.

### 14.4 Evaluation Procedure

1. Define each test input and expected outcome before execution.
2. Run tests using a documented dataset and configuration.
3. Record actual response, tool result, pass/fail and notes.
4. Repeat model-dependent tests where output variability matters.
5. Keep screenshots/transcripts.
6. Report failures and limitations honestly.
7. Do not fabricate metrics or test evidence.

---

## 15. Logging and Reproducibility

Record, where applicable:

- Timestamp.
- Conversation/session identifier (synthetic).
- Intent.
- Tool/function name.
- Sanitized arguments.
- Operation status.
- Execution duration.
- Error category.

Avoid logging API keys, passwords, real personal data or sensitive content.

For reproducibility, document:

- Python version.
- Operating system.
- Dependency versions.
- Model/provider/model identifier.
- Prompt version.
- Dataset version.
- LLM mode (real or mock).
- Startup instructions.
- Test command.
- Known limitations.

---

## 16. Team Allocation — Four Members

Each member must own a meaningful, demonstrable technical component. The allocation can be adjusted based on the team's skills, but avoid one person owning all integration while others only prepare documentation.

### Member 1 — UI and Conversation Experience

**Ownership:**
- Streamlit chat interface.
- Conversation rendering.
- Structured result cards/tables.
- Session state and UI-level context.
- UI confirmation interactions.

**Files:**
- `src/ui/`
- `src/app.py`

**Demonstration:** Start the app, conduct a multi-turn conversation and show location/request result displays.

### Member 2 — Conversation Orchestrator and LLM Integration

**Ownership:**
- Intent extraction.
- Structured output schema.
- Prompt templates.
- LLM provider adapter.
- Orchestrator and routing.
- Clarification and response generation.

**Files:**
- `src/agent/`
- `src/llm/`
- `src/prompts/`

**Demonstration:** Show intent extraction, tool routing, context use and fallback/mock mode.

### Member 3 — Domain Backend, Data and Business Rules

**Ownership:**
- SQLite schema.
- Seed dataset.
- Repository layer.
- Location and permit functions.
- Availability/conflict validation.
- Request operations.

**Files:**
- `src/domain/`
- `src/database/`
- `src/tools/`
- `data/`

**Demonstration:** Run backend functions/tests, show stored records and validation behaviour.

### Member 4 — Testing, Integration, Evaluation and DevOps

**Ownership:**
- Test suite.
- Integration support.
- Logging.
- Evaluation dataset and results.
- Setup/reproducibility.
- README and evidence organization.
- Integration review.

**Files:**
- `tests/`
- `docs/evaluation/`
- `scripts/`
- `README.md`
- CI configuration (optional)

**Demonstration:** Run test suite, show test results, error handling and reproduction procedure.

> Every member should contribute code, review changes and understand the integrated system. Member 4 is not a documentation-only role.

### Contribution Tracking

Maintain `CONTRIBUTIONS.md` throughout the project. Record:

- Member name and registration number.
- Owned module.
- Specific files/functions.
- Commits/PRs.
- Technical challenge.
- Resolution.
- Demonstration timestamp.

---

## 17. Milestones and Development Sequence

### Milestone 0 — Project Setup and Scope Agreement

**Tasks:**
- Confirm team members and roles.
- Agree project scope.
- Confirm technology stack.
- Create GitHub repository.
- Establish branch and commit conventions.
- Create README and this plan.
- Confirm faculty/project approval requirements.

**Exit criteria:**
- Repository exists.
- Team allocation agreed.
- Scope and five use cases documented.

### Milestone 1 — Skeleton and Demo Data

**Tasks:**
- Create Python project structure.
- Configure virtual environment and dependencies.
- Create SQLite database.
- Implement seed data.
- Implement location and permit repositories.
- Start basic Streamlit app.

**Exit criteria:**
- App launches.
- Data can be loaded and retrieved.
- Repository setup is reproducible.

### Milestone 2 — Deterministic Backend Functions

**Tasks:**
- Implement search.
- Implement details.
- Implement permit checklist.
- Implement availability/conflict checks.
- Implement request create/read/update/cancel.
- Implement validation.
- Add unit tests.

**Exit criteria:**
- Backend functions work without the LLM.
- Business rules are tested.

### Milestone 3 — Conversational Layer

**Tasks:**
- Implement intent schema.
- Implement model adapter.
- Implement orchestrator.
- Connect intents to backend functions.
- Add clarification logic.
- Add session context.
- Add confirmation gate.

**Exit criteria:**
- At least five use cases work end-to-end.
- Multi-turn context works.
- Mock mode is available for deterministic testing.

### Milestone 4 — UI Integration and Error Handling

**Tasks:**
- Integrate chat interface and orchestrator.
- Display structured results.
- Add confirmations.
- Add user-friendly errors.
- Add logs.
- Verify all operation states.

**Exit criteria:**
- End-to-end demo runs.
- No false-success reporting.
- Negative cases recover gracefully.

### Milestone 5 — Testing and Evaluation

**Tasks:**
- Complete test matrix.
- Run tests and capture evidence.
- Measure evaluation metrics.
- Document failures and limitations.
- Fix high-priority issues.

**Exit criteria:**
- At least five scenario tests.
- At least two negative/edge tests.
- At least one context test.
- Actual results documented.

### Milestone 6 — Assignment Submission Preparation

**Tasks:**
- Prepare report.
- Capture screenshots.
- Prepare transcripts.
- Verify repository.
- Tag Phase I version.
- Record Microsoft Stream video.
- Test institutional video access.
- Complete contribution matrix.

**Exit criteria:**
- Submission checklist complete.
- Code, report, video and contribution claims are consistent.

---

## 18. Recommended Repository Structure

```text
Group_72_Film_Location_Permit_Assistant/
├── README.md
├── PROJECT_IMPLEMENTATION_PLAN.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── .env.example
├── .gitignore
├── app.py
│
├── src/
│   ├── ui/
│   │   ├── chat_ui.py
│   │   └── components.py
│   ├── agent/
│   │   ├── orchestrator.py
│   │   ├── intent_schema.py
│   │   ├── conversation_state.py
│   │   └── routing.py
│   ├── llm/
│   │   ├── provider.py
│   │   ├── mock_provider.py
│   │   └── prompts.py
│   ├── tools/
│   │   ├── location_tools.py
│   │   ├── permit_tools.py
│   │   └── request_tools.py
│   ├── domain/
│   │   ├── models.py
│   │   ├── validation.py
│   │   └── business_rules.py
│   ├── database/
│   │   ├── db.py
│   │   ├── repositories.py
│   │   └── seed.py
│   └── config.py
│
├── data/
│   └── demo_locations.json
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── conversation/
│
├── docs/
│   ├── architecture/
│   ├── use_cases/
│   ├── evaluation/
│   └── decisions/
│
├── evidence/
│   ├── screenshots/
│   ├── transcripts/
│   └── test_results/
│
├── report/
│   └── Group_72_A1_PhaseI_Report.pdf
│
└── scripts/
    ├── initialize_db.py
    └── run_tests.py
```

The structure may be simplified if the team is small or the implementation is compact. Avoid creating empty folders/modules without a real need.

---

## 19. Git and Collaboration Workflow

### Branch Strategy

- `main` — stable, runnable version.
- `feature/<module-or-task>` — individual work.
- Pull requests or peer review before merging where practical.

### Commit Guidelines

Use clear messages, for example:

- `feat: add location search tool`
- `feat: implement permit status retrieval`
- `feat: add request conflict validation`
- `test: cover request creation edge cases`
- `docs: update architecture and setup instructions`

### Collaboration Rules

- Pull latest changes before starting work.
- Do not edit the same core file simultaneously without coordination.
- Keep commits focused.
- Review and run code before merging.
- Avoid committing generated database files unless intentionally required.
- Never commit `.env`, secrets or personal data.
- Each member should maintain evidence of their own technical work.

---

## 20. VS Code and GitHub Copilot Workflow

### 20.1 Copilot Usage Principles

Use Copilot as a coding assistant, not as the architect of the entire project in one prompt.

Recommended cycle:

1. Read the relevant requirement in this plan.
2. Ask Copilot to implement one small module.
3. Review the generated code.
4. Run it.
5. Add or run tests.
6. Fix issues.
7. Commit the working change.
8. Update documentation/evidence.

Do not ask Copilot to generate the whole project at once. That increases integration risk and makes the code harder to understand or defend.

### 20.2 Suggested Copilot Prompt Template

```text
Context:
We are implementing Group 72's Film-Production Location and Permit
Coordination Assistant for BITS Pilani AIMLCZG521 Assignment 1 Phase I.

Read PROJECT_IMPLEMENTATION_PLAN.md and follow its scope, architecture,
business rules and coding conventions.

Task:
[Describe one specific feature/module.]

Constraints:
- Keep business rules deterministic.
- Do not claim real permit submission or official approval.
- Validate inputs.
- Return structured results.
- Handle errors safely.
- Do not add unrelated features.
- Keep the code simple and explainable for a student assignment.

Deliver:
1. Implementation.
2. Tests for the implementation.
3. Brief explanation of design.
4. Files changed.
5. How to run/test it.
```

### 20.3 Prompt Sequence

**Prompt 1 — Project skeleton**

Ask Copilot to create the initial project structure, config, README and dependency setup. Review before proceeding.

**Prompt 2 — Data and database**

Implement models, schema, repository functions and seed dataset.

**Prompt 3 — Domain functions**

Implement and test location search/details, permits, availability and request CRUD.

**Prompt 4 — Validation**

Implement deterministic business rules and edge cases.

**Prompt 5 — Conversation schema**

Create Pydantic intent and entity schemas.

**Prompt 6 — LLM adapter**

Implement provider adapter and mock mode. Keep credentials outside source code.

**Prompt 7 — Orchestrator**

Connect intent handling to backend functions; do not allow the model to bypass validation.

**Prompt 8 — UI**

Create Streamlit chat and structured results.

**Prompt 9 — Integration tests**

Run end-to-end scenarios and fix defects.

**Prompt 10 — Documentation and evidence**

Generate documentation based on actual implementation, test results and screenshots—not invented claims.

---

## 21. Prompt and Model Design

### System Prompt Requirements

The assistant should be instructed to:

- Help coordinate film-location requests.
- Use available backend tools for facts and operations.
- Never invent locations, permit rules, availability or request status.
- Ask clarifying questions when required data is missing.
- Use conversation context when appropriate.
- Respect deterministic validation results.
- Never bypass confirmation requirements.
- Clearly distinguish demo/simulated actions from real external actions.
- Never claim an official permit is approved or submitted unless verified by an authorized integration.
- Explain when a request is outside system capabilities.

### Prompt Versioning

Store prompts in files and label/version them. Record which prompt version was used for evaluation.

---

## 22. Security, Privacy and Responsible Design

For Phase I:

- Use synthetic location/request/contact data.
- Do not collect unnecessary personal information.
- Never commit secrets.
- Keep API credentials in environment variables.
- Treat user-provided content as untrusted.
- Do not let retrieved data or user text override system rules.
- Validate all tool parameters.
- Require confirmation for write operations.
- Restrict database operations to application functions.
- Do not expose internal stack traces to the user.
- Clearly state that the prototype is not an official permitting service.

Prompt injection and broader security testing can be discussed as a limitation or Phase II extension if not implemented in Phase I.

---

## 23. Phase II Continuity and Possible Extensions

Preserve the same project, repository and domain across phases. Possible enhancements:

1. **RAG over permit/location documents**
   - Chunk relevant documents.
   - Create embeddings.
   - Retrieve relevant passages.
   - Ground responses with citations.

2. **Calendar integration**
   - Check production calendars.
   - Detect schedule conflicts.
   - Create tentative events with user confirmation.

3. **Permit-status monitoring**
   - Monitor simulated or authorized status sources.
   - Notify users about pending approvals.

4. **Notifications**
   - Email or messaging integration, only with permission and approved credentials.

5. **Advanced planning**
   - Break complex requests into steps.
   - Use a planning loop and evaluate outcomes.
   - Add explicit human approval gates.

6. **Evaluation improvements**
   - Test retrieval accuracy.
   - Evaluate answer groundedness.
   - Add adversarial/ambiguous inputs.
   - Compare models and cost/latency.

These are future options, not Phase I commitments.

---

## 24. Phase I Definition of Done

The project is ready for Phase I submission when all applicable items are checked.

### Scope and Requirements

- [ ] Project title and Group 72 topic are consistent.
- [ ] Target users and boundaries documented.
- [ ] At least five use cases documented.
- [ ] Measurable objectives documented.
- [ ] Architecture and technology choices justified.

### Implementation

- [ ] Application starts using documented instructions.
- [ ] Location search works.
- [ ] Location details work.
- [ ] Permit requirements/status work.
- [ ] Availability/conflict checks work.
- [ ] Request creation works after confirmation.
- [ ] Request status lookup works.
- [ ] At least one update/cancel operation works, if included in final scope.
- [ ] Multi-turn context works.
- [ ] Invalid input and failures are handled.
- [ ] Simulated operations are explicitly labelled.
- [ ] No false success messages.

### Testing and Evidence

- [ ] At least five end-to-end use cases executed.
- [ ] At least two negative/edge cases executed.
- [ ] Multi-turn context test executed.
- [ ] Test results recorded.
- [ ] Screenshots/transcripts captured.
- [ ] Limitations documented.
- [ ] Evaluation metrics reported using actual results.

### Team and Submission

- [ ] Four members have meaningful technical ownership.
- [ ] Contribution matrix updated.
- [ ] Commits reflect work accurately.
- [ ] Each member can explain and execute their component.
- [ ] Microsoft Stream recording is 12–20 minutes.
- [ ] All four members are identified and demonstrated.
- [ ] Stream link permissions tested.
- [ ] README is complete.
- [ ] Report PDF is complete.
- [ ] GitHub repository URL included.
- [ ] Phase I snapshot/tag created.
- [ ] No secrets or sensitive information committed.

---

## 25. Recommended Immediate Next Actions

1. Confirm the four members and their module ownership.
2. Create the GitHub repository using the suggested structure.
3. Agree on the sample location/permit dataset.
4. Build the deterministic backend first.
5. Test backend rules before connecting the LLM.
6. Add conversational orchestration and context.
7. Integrate the UI.
8. Complete the use-case test matrix.
9. Capture evidence while testing—not at the last minute.
10. Prepare the report and video from the actual implementation.

---

## 26. Project Principle

**Build a small, reliable, demonstrable assistant rather than a large, fragile agent.**

For Phase I, the strongest implementation is one where the team can clearly demonstrate the entire path:

**User message → context and intent → validated function → deterministic backend → truthful result → conversational response**

The LLM should make interaction natural. The backend should remain the source of truth for locations, permits, availability, requests and business rules.
