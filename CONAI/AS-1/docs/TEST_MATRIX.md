# Group 72 — Test Matrix

## 1. Purpose

This document defines the functional and negative test scenarios for the Film-Production Location and Permit Coordination Assistant. It records the scenarios demonstrated through the Streamlit chatbot and identifies the automated test execution that must be verified separately.

**Important:** Manual UI observations and automated unit-test results are different forms of evidence. A manual screenshot does not prove that automated tests passed. Mark an automated test as PASS only after running the relevant test command in the target environment.

## 2. Test environment

| Item | Value |
|---|---|
| Application | Film-Production Location and Permit Coordination Assistant |
| Group | Group 72 |
| Interface | Streamlit |
| Data store | Local SQLite |
| NLP/dialogue | Rule-based intent and entity extraction with session memory |
| Sample data | `src/data/sample_locations.csv` |
| Target execution environment | Linux / Prayogshala (record the actual Python version below) |
| Python version | `[Record output of python3 --version]` |
| Dependency installation | `python3 -m pip install -r requirements.txt` |
| Application launch | `python3 -m streamlit run src/app.py` |
| Automated test command | `python3 -m unittest discover -s tests -v` |

## 3. Sample data reference

The sample CSV contains five location records in total. The Bangalore conversational demonstration returned these three records:

| Location ID | Location | City | Type | Restriction shown |
|---|---|---|---|---|
| L001 | Palace Grounds | Bangalore | Outdoor | Noise restrictions after 10 PM |
| L003 | Riverside Park | Bangalore | Outdoor | Environmental clearance required |
| L005 | City Studio | Bangalore | Studio | Maximum 50 people |

The complete source dataset is `src/data/sample_locations.csv`. Permit and booking outcomes depend on the records initialized in the local SQLite database.

## 4. Manual functional test cases

The following cases reflect the observed chatbot interactions. They are included as demonstrated scenarios; rerun them after the final repository restructuring if the source code or database initialization changes.

| Test ID | Scenario | Input / steps | Expected result | Observed result | Evidence |
|---|---|---|---|---|---|
| M01 | Location discovery | `Show me locations in Bangalore` | Display matching Bangalore locations and their identifiers/details. | Returned L001, L003, and L005. | `evidence/screenshots/` — location search screenshot |
| M02 | Permit lookup for one location | `Check permit status for location L001` | Display the permit status for L001. | L001 / Palace Grounds displayed as Approved. | `evidence/screenshots/` — single permit screenshot |
| M03 | Restriction lookup | `What are the restrictions for location L001?` | Display restrictions associated with L001. | Noise restrictions after 10 PM displayed. | `evidence/screenshots/` — restriction screenshot |
| M04 | Availability for one location | `Is location L001 available on 25 January 2027?` | Report availability for L001 on the requested date. | Reported available in the isolated test conversation before a booking was created for that date. | `evidence/screenshots/` — availability screenshot |
| M05 | Booking confirmation and creation | `Book location L001 on 25 January 2027`, then reply `Yes`. | Validate availability and permit; ask for confirmation; create booking only after Yes. | Booking created successfully; a booking ID was returned. | `evidence/screenshots/` — booking confirmation screenshot |
| M06 | Multi-turn location memory | `Show me locations in Bangalore`; then `Which of these locations have approved permits?` | Reuse the locations returned by the first message. | Checked L001, L003, and L005; all three were displayed as Approved. | `evidence/screenshots/` — multi-turn permit screenshot |
| M07 | Multi-turn restrictions | After M06, ask `What are the restrictions for these locations?` | Reuse the selected locations and display each restriction. | Displayed restrictions for L001, L003, and L005. | `evidence/screenshots/` — multi-turn restrictions screenshot |
| M08 | Multi-turn availability | After M06, ask `Are these locations available on 25 January 2027?` | Check each remembered location for the requested date. | L001 was already booked; L003 and L005 were available. | `evidence/screenshots/` — multi-location availability screenshot |

## 5. Negative and edge test cases

| Test ID | Scenario | Input / steps | Expected result | Observed result | Evidence |
|---|---|---|---|---|---|
| N01 | Unknown location — permit | `Check permit status for location L999` | Return a clear no-record/not-found response; do not crash. | Displayed `No matching permit records found.` | `evidence/screenshots/` — invalid permit screenshot |
| N02 | Unknown location — availability | `Is location L999 available on 25 January 2027?` | Reject the unknown location and report that it was not found. | Displayed `Location ID not found.` | `evidence/screenshots/` — invalid availability screenshot |
| N03 | Incomplete booking | `Book L001` | Ask the user to provide the missing filming date; do not create a booking. | Asked for a location and filming date / example format. | `evidence/screenshots/` — incomplete booking screenshot |
| N04 | User cancels booking | `Book location L003 on 26 January 2027`; reply `No`. | Cancel the pending request; do not create a booking. | Displayed `Booking request cancelled. No booking was created.` | `evidence/screenshots/` — cancellation screenshot |
| N05 | Duplicate booking | Attempt `Book location L001 on 25 January 2027` after L001 has already been booked for that date. | Reject the duplicate/conflicting booking. | Displayed `Location is already booked on this date.` | `evidence/screenshots/` — duplicate booking screenshot |

## 6. Automated test execution

Run from the repository root in the target Linux environment:

```bash
python3 --version
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

If the repository contains only `tests/test_core.py`, the command discovers that module. If additional test modules are added, ensure they contain executable test cases and follow the `unittest` discovery naming convention (`test_*.py`).

### Automated test record

| Field | Record |
|---|---|
| Date/time executed | `[Fill after execution]` |
| Environment | `[Prayogshala / local Linux / other]` |
| Python version | `[Actual command output]` |
| Test command | `python3 -m unittest discover -s tests -v` |
| Number of tests run | `[Actual terminal count]` |
| Result | `[PASS / FAIL — based only on terminal output]` |
| Screenshot | `evidence/screenshots/automated_unit_tests.png` |

Do not pre-fill the automated test result as PASS. Capture the actual terminal output and update this table after successful execution. If a test fails, record the failure and fix or explain it before submission.

## 7. Evidence capture checklist

Capture screenshots from the final running version of the application. Ensure the screenshot shows enough of the user prompt and assistant response to identify the test.

- [ ] Location discovery
- [ ] Single-location permit check
- [ ] Restriction lookup
- [ ] Single-location availability
- [ ] Booking pending confirmation
- [ ] Booking created after Yes
- [ ] Multi-turn memory: location search followed by permit lookup
- [ ] Multi-turn restrictions
- [ ] Multi-location availability
- [ ] Invalid location permit lookup
- [ ] Invalid location availability
- [ ] Incomplete booking request
- [ ] Booking cancellation after No
- [ ] Duplicate booking prevention
- [ ] Automated unit-test terminal output

Store screenshots under `evidence/screenshots/`. Use descriptive filenames such as `M01_location_search.png`, `M05_booking_confirmed.png`, and `N05_duplicate_booking.png`. Keep `evidence/conversation_transcripts.txt` aligned with the screenshots.

## 8. Overall test status

| Test category | Current record |
|---|---|
| Manual functional scenarios | The scenarios listed in Sections 4 and 5 were demonstrated in the shared Streamlit screenshots. Re-run after final restructuring. |
| Multi-turn conversation memory | Demonstrated for permit, restriction, and availability follow-ups. |
| Booking workflow | Confirmation, cancellation, incomplete request, and duplicate rejection demonstrated. |
| Automated unit tests | **Pending verification in the final Prayogshala environment.** |
| Clean-environment installation | Verify using the README commands in the final repository layout. |

## 9. Exit criteria

The Phase I test evidence is ready for review when:

1. The final code runs from the documented repository structure.
2. All manual scenarios above have been rerun against the final code.
3. Expected and observed results agree, or deviations are documented.
4. Automated tests have been executed and the actual output is saved.
5. Evidence screenshots and the transcript are committed under `evidence/`.
6. The README, architecture document, test matrix, and report describe the same version of the project.
