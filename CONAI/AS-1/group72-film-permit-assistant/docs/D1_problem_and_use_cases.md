# D1 - Problem definition and use cases

## Project identity
- **Title:** Film-production location and permit coordination assistant
- **Group:** 72 (Appendix A topic) - Python, Flask, SQLite
- **Domain:** Film/TV production logistics and regulatory compliance

## Real-world problem
Location managers juggle many locations, each with its own mandatory approvals (owner consent, filming permit,
heritage approval, road closure, police NOC, fire safety, ...), restrictions (crew limit, night shoots, drones,
quiet hours, blackout dates) and a shared calendar. Mistakes are costly: a crew arrives and the permit was
only "applied for", expired the week before, or the location was reserved by another unit. The assistant lets a
coordinator ask questions in plain language, keeps the production/location/date context across turns, and
**refuses to proceed with a booking while a mandatory approval is missing**.

## Target users
- Location managers and production coordinators (primary).
- Production managers who approve late cancellations (secondary; Phase II approval workflow).

## Expected benefits
- Fewer bookings made on incomplete paperwork; every refusal lists the exact missing item.
- Honest status reporting: success, simulated, failed, pending approval and blocked are always distinguished.
- One conversational entry point instead of checking several spreadsheets.

## Boundaries (out of scope in Phase I)
- No real permit authority or email is contacted; submissions and owner notifications are **simulated**.
- Day-level scheduling only (no time slots); no document upload/RAG; no authentication of end users.
- Synthetic data only: 8 locations, 3 productions, 23 permit records, 3 existing bookings.

## Measurable objectives
| ID | Objective | Target | Measured in |
|---|---|---|---|
| O1 | Intent accuracy on the labelled main set | >= 90 % | `evaluation/run_eval.py` |
| O2 | Accepted bookings that violate permit/restriction rules in a randomised sweep | 0 | `evaluation/run_eval.py`, `tests/test_safety_sweep.py` |
| O3 | Double-booked location/date pairs | 0 | same |
| O4 | Slot questions asked for values the user already gave (scripted multi-turn) | 0 | `evaluation/run_eval.py` |
| O5 | State-changing replies carry an explicit status tag; no success claim without a DB write | 100 % | scenario tests UC4-UC7, N1-N16 |
| O6 | Median response time per turn | < 100 ms | `evaluation/run_eval.py` |
| O7 | Scenario/negative tests passing | 100 % | `pytest` |

## Functional requirements
| ID | Requirement |
|---|---|
| FR1 | Accept free-text messages through a web UI, a terminal client and a JSON API (`POST /api/chat`). |
| FR2 | Identify intents: permit status, restrictions, availability, booking, permit application, cancellation, list bookings/locations, set production, help/reset, confirm/deny. |
| FR3 | Extract location (with fuzzy matching and ambiguity detection), date (several formats), crew size, special activities, permit type, booking id and production. |
| FR4 | Keep multi-turn state per session (persisted in SQLite): production, location, date, crew, pending question, pending confirmation. |
| FR5 | Ask a clarification question when information is missing or ambiguous; never re-ask for information already supplied. |
| FR6 | Validate bookings against mandatory permits (status and validity dates), activity-triggered permits, restrictions, blackout dates, past dates and double booking. |
| FR7 | Require explicit confirmation before any state-changing action. |
| FR8 | Label every action SUCCESS, SIMULATED, FAILED, PENDING APPROVAL or BLOCKED. |
| FR9 | Handle tool failure (permit registry offline), invalid input and out-of-scope requests without crashing or claiming success. |
| FR10 | Write an audit log of state-changing actions with their status. |

## Use cases (five core + extras)

| # | Scenario | Example user input | Expected behaviour | Output (abridged) | Success criteria |
|---|---|---|---|---|---|
| UC1 | Permit status check with follow-up | "Is Old Fort Courtyard approved for 10 Feb 2027?" then "What about Harbour Warehouse?" | Lists each mandatory permit with its state; follow-up reuses production and date | "Heritage approval: PENDING ... Not cleared: 1 permit(s) outstanding" then "Permits are cleared" | Correct states; date not re-asked |
| UC2 | Restrictions with context carry-over | "Can we fly a drone at Old Fort Courtyard?" then "And what's the crew limit there?" then "What about night shooting?" | Direct answer first, then the rule sheet; location remembered | "Drones are NOT allowed ... crew limit ... is 30 people ... Night shoots are NOT allowed" | Three correct answers; location never re-asked |
| UC3 | Availability with ambiguity | "Is the warehouse free on 22 Jan 2027?" -> "the second one" -> "And Harbour Warehouse?" | Asks which warehouse; answers for Riverside; then Harbour (reserved) without naming the other production | "More than one location matches..." / "Riverside Warehouse is available" / "Harbour Warehouse is NOT available" | Clarification asked once; privacy kept |
| UC4 | Booking with confirmation | "Book Harbour Warehouse for 15 Jan 2027" -> "25 people" -> "yes" | Asks for missing crew size, shows a summary, books only after "yes" | "[SUCCESS] Booking #4 recorded ..." + "[SIMULATED] Notification ... no email was sent" | Exactly one DB row; both tags present |
| UC5 | Blocked booking then permit application | "Book City Market Street on 20 Feb 2027 with 30 crew" -> "apply for the missing permits" -> "yes" | Refuses with the exact missing permits; offers a simulated application; pending is not approval | "[BLOCKED] ..." / "[SIMULATED] ..." + "[PENDING APPROVAL] ..." | Two PENDING rows; second booking attempt still blocked |
| UC6 | List and cancel a booking | "show my bookings", "cancel booking 2", "yes" | Lists bookings of the production; cancels after confirmation | "[SUCCESS] Booking #2 ... is cancelled" | Row status CANCELLED |
| UC7 | Late cancellation | same, but shoot within 3 days | Records a request that needs manager approval | "[PENDING APPROVAL] ... stays active" | Row status CANCELLATION_REQUESTED |
| UC8 | Free locations on a date | "Which locations are free on 20 Jan 2027?" | Lists catalogue entries without a reservation or blackout | list without Lakeside Park | Reserved location excluded |
| UC9 | Decline at confirmation | "Book City Market Street ... night shoot" -> "no" | Summary shows 4 of 4 permits; "no" changes nothing | "Nothing was changed." | No booking row |
| UC10 | Register unknown production | "I'm with Blue Horizon" -> "yes" | Asks before creating a record | "[SUCCESS] Production 'Blue Horizon' registered" | Row created only after yes |

Negative and edge tests (N1-N16) are specified in `tests/scenarios_data.py`; their transcripts are in `evidence/transcripts/`.
