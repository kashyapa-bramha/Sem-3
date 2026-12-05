# BITS Pilani WILP — Conversational AI
## Assignment 1 — Phase I: Conversational AI System Design and Core Implementation
### Group 72: Film-Production Location and Permit Coordination Assistant

**Course:** AIMLCZG521 — Conversational AI (S1-26)  
**Assessment:** Phase I — Core Implementation  
**Marks:** 10  
**Team size:** Exactly four members  
**Group ID:** 72  
**Topic:** Film-production location and permit coordination assistant

---

## 1. Assignment Guidelines

- Follow project requirements, cite sources, acknowledge AI assistance, and label diagrams and results.
- Define and justify evaluation metrics appropriate to the application.
- Explain deployment techniques, how they work, and design trade-offs. If built-in APIs or pre-trained pipelines are used, explain their operation and suitability.
- Make experiments reproducible. Document model identifiers, quantization settings, inference frameworks, batch sizes, test workloads, library versions, and measurement procedures. Repeat measurements where appropriate.
- Clearly label and explain figures, tables, architecture diagrams, workflow diagrams, and evaluation results.
- All group members are expected to contribute equally. Individual marks may differ based on contribution.
- Use **BITS Prayogshala** for development and testing. Include screenshots in the report for verification.

## 2. Assignment Overview

| Item | Requirement |
|---|---|
| Course | Conversational AI (S1-26_AIMLCZG521) |
| Assessment | Phase I — Core Implementation; implementation-based group assignment |
| Marks | 10 |
| Team size | Exactly four students |
| Project topic | Group-selected real-world conversational AI problem; **Group 72 topic is fixed as Film-production location and permit coordination assistant** |

One project must be developed continuously across both phases. A working, reproducible software implementation is compulsory. Slides, designs, platform configuration alone, or literature surveys do not qualify as implementation.

## 3. Learning Objectives and Course Alignment

- Build a functioning, context-aware conversational AI application using appropriate NLP/LLM, retrieval, memory, tool integration, or dialogue-management methods.
- Justify architecture, demonstrate actual source-code ownership, and evaluate behaviour against realistic user scenarios.
- Apply course topics: L1–L8 for core design, tools, memory, retrieval and RAG; L9–L16 for advanced planning, evaluation, security, AgentOps and governance, as applicable.
- Use Python and suitable open-source/local/commercial components. No single framework or model is prescribed.

## 4. Team Formation, Project Approval and Scope

- Register exactly four members with registration numbers and identify a coordinator. All four must own demonstrable technical work.
- Submit a project title, target users, problem statement, five initial use cases, proposed architecture, and planned Phase II extension for faculty approval.
- The selected topic must be original or based on an illustrative topic; domain relevance and implementation feasibility govern approval.
- Use only authorized or synthetic datasets. Avoid real credentials, personally identifiable information, and unapproved external actions.
- Maintain the same repository and project in both phases. Preserve tagged or clearly identifiable snapshots for each submission.

### Group 72 — Approved Topic Context

**Domain/topic:** Film-production location and permit coordination assistant.

**Phase I implementation:** Track filming locations, permits, approved dates, restrictions and production requirements. Prevent location bookings from proceeding when mandatory approvals are missing.

**Possible Phase II extension:** Location-document RAG, calendar conflict detection, permit-status monitoring and production-team notifications.

> The project scope may be refined with faculty approval, but the core domain and project identity should remain consistent across phases.

## 5. Mandatory Phase I Deliverables and Acceptance Evidence

### D1. Problem Definition and Use Cases

Include:
- Project title, domain and real-world problem.
- Target users, expected benefits and project boundaries.
- Measurable objectives and functional requirements.
- At least **five distinct conversational scenarios**, each with example user input, expected behaviour, output and success criteria.

**Acceptance evidence:** Approved scope and use-case table. Avoid generic claims.

### D2. Architecture and Design

Include:
- High-level and component diagrams.
- User-to-response pipeline and data flows.
- Model/framework selection and justification.
- Dialogue state/context design.
- Input preprocessing, retrieval/model/intent handling, application logic, state persistence and response generation, as applicable.

**Acceptance evidence:** Annotated architecture diagram, module-interface descriptions and technology decision table.

### D3. Working Core Implementation

Implement:
- A running user interface or callable API.
- Input handling.
- Project-appropriate intent/retrieval/generation.
- Basic multi-turn state.
- Backend logic and error handling.
- Integration of major components.
- Execution of at least five use cases.
- Substantive original code that the team can explain (not only configuration of a hosted chatbot).

**Acceptance evidence:** Executable code, startup command, repository files, demonstration and five working transcripts.

### D4. Initial Tests and Limitations

Provide:
- Functional tests with expected and actual results.
- Successful and unsuccessful scenarios.
- Screenshots/logs and current limitations.
- At least **five scenario tests** and at least **two negative/edge-input tests**.
- Conversational-quality evaluation covering ambiguity, clarification, context retention, avoiding repeated questions, and handling requests the system cannot fulfil.
- At least one multi-turn test where information from an earlier turn is used correctly in a later turn without being repeated.
- At least one negative test showing graceful recovery from invalid input, unavailable tool, incomplete information, or failed operation. The app must not crash or falsely claim an operation was completed.
- Tool/backend actions must distinguish **successful execution**, **simulated execution**, **failed execution**, and **pending approval**. Never report success unless the action actually succeeded or is explicitly identified as a simulation.

**Acceptance evidence:** Test table, actual outputs, defects and known constraints.

### D5. Member-Owned Implementation

- Assign a real technical module to each of the four members.
- Record files/functions, commits, challenge and resolution for each member.
- Each member must explain and run their module in the Microsoft Stream recording.

**Acceptance evidence:** Four-person contribution matrix, time-coded video and matching repository evidence.

## 6. Technical Report Organization

The technical report should include:

1. Cover page and identification of all four members.
2. Abstract.
3. Approved problem statement and five use cases.
4. Requirements and measurable objectives.
5. Architecture and data flow.
6. Design choices and technology justification.
7. Source-code implementation and screenshots.
8. Conversation transcripts.
9. Test cases and results.
10. Limitations.
11. Individual contribution matrix.
12. Microsoft Stream and GitHub links.
13. References.

## 7. Individual Technical Contribution and Microsoft Stream Video

Record a **12–20 minute screen-and-voice demonstration**. All four members must be individually identified and receive meaningful presentation and execution time.

Each member must:
- Identify their own files/functions/classes/APIs/configurations.
- Explain design choices.
- Run or test their own implementation.
- Describe one technical challenge and its resolution.

The recording must show:
- Application startup.
- Repository structure.
- Execution of relevant scenarios.
- Evidence of working code.

Slides-only presentations or one presenter speaking for all four are insufficient.

Upload the recording to Microsoft Stream and provide a working institutional-access link. Test playback and faculty permissions before submission. The report, repository commits and video must agree. Missing or unverifiable individual evidence can reduce or eliminate individual-evidence marks.

### Contribution Matrix

| Member | Registration No. | Technical contribution | Video timestamp | Demonstrated component | Repository evidence |
|---|---|---|---|---|
| Member 1 | [Reg] | [Module] | [mm:ss–mm:ss] | [Execution] | [Commit/file] |
| Member 2 | [Reg] | [Module] | [mm:ss–mm:ss] | [Execution] | [Commit/file] |
| Member 3 | [Reg] | [Module] | [mm:ss–mm:ss] | [Execution] | [Commit/file] |
| Member 4 | [Reg] | [Module] | [mm:ss–mm:ss] | [Execution] | [Commit/file] |

### Individual Accountability

Group technical components are assessed using shared implementation evidence. The **2-mark individual contribution/video component** is awarded separately to each student. Evaluators may adjust an individual score if code ownership, execution, explanation or video evidence is missing or contradictory. Equal group membership does not imply equal marks. Peer statements alone are insufficient. Faculty may request a live viva, code walkthrough or fresh execution to verify ownership.

## 8. Assessment Rubric (10 Marks)

| Criterion | Maximum marks | Excellent (100%) | Satisfactory (75%) | Partial (50%) | Inadequate (0–25%) |
|---|---:|---|---|---|---|
| Problem definition and use-case analysis | 1 | Complete, correct, reproducible and evidenced | Mostly working; minor gaps | Significant omissions or unstable evidence | Absent, nonfunctional or unverifiable |
| System architecture and technical design | 2 | Complete, correct, reproducible and evidenced | Mostly working; minor gaps | Significant omissions or unstable evidence | Absent, nonfunctional or unverifiable |
| Core functional implementation | 4 | Complete, correct, reproducible and evidenced | Mostly working; minor gaps | Significant omissions or unstable evidence | Absent, nonfunctional or unverifiable |
| Initial testing and execution evidence | 1 | Complete, correct, reproducible and evidenced | Mostly working; minor gaps | Significant omissions or unstable evidence | Absent, nonfunctional or unverifiable |
| Individual contribution and video demonstration | 2 | Complete, correct, reproducible and evidenced | Mostly working; minor gaps | Significant omissions or unstable evidence | Absent, nonfunctional or unverifiable |

Scoring: apply the performance level to each criterion’s maximum. Use evidence-based intermediate scores when justified. The individual video criterion is scored per member. Evaluators verify execution by inspecting the repository, source/commits, running representative inputs, comparing logs/screenshots and matching the recorded demonstration.

## 9. Repository, Report and Submission Package

Submit:
- One technical report as PDF.
- GitHub repository URL with readable commit history and a phase tag.
- Microsoft Stream video URL.
- Individual contribution matrix.
- Screenshots, transcripts and test results.
- Reproduction instructions.

The README must explain:
- Project purpose.
- Architecture.
- Prerequisites.
- Setup and installation.
- Run commands.
- Expected input/output.
- Tests.
- Limitations.
- Team ownership.

Include dependency files (e.g., `requirements.txt`), a safe `.env.example` with placeholders, and documented model/API prerequisites. Never commit secrets or confidential data.

**Naming convention:** `Group_72_A1_PhaseI_Report.pdf`  
**Repository tag:** `assignment-1`

### Suggested Repository Structure

```text
Group_72_Film_Location_Permit_Assistant/
├── report/
├── src/
├── tests/
├── evidence/
├── docs/
├── README.md
├── requirements.txt
├── .env.example
├── CONTRIBUTIONS.md
└── STREAM_LINK.txt
```

## 10. Academic Integrity and Permitted AI Tools

- AI-assisted coding is permitted only within applicable course rules. Disclose meaningful tools, prompts/use and generated components.
- All submitted code must be understood, tested and defensible by its credited authors.
- Copying a complete repository, fabricated tests/videos, plagiarism, falsified commits or misrepresented contributions are prohibited and subject to institutional rules.
- Do not expose private keys, passwords or personal data.
- Course rules state that deadlines are not extended, late assignments are not evaluated, and plagiarism may nullify marks.

## 11. Final Student Checklist

- [ ] Four registered members; approved project and consistent project identity.
- [ ] Working code and reproducible setup; no hardcoded credentials.
- [ ] Phase-specific technical requirements implemented and tested.
- [ ] Report PDF, architecture, evidence, results and limitations included.
- [ ] GitHub URL, readable README, commits and phase tag included.
- [ ] All four individual technical explanations and executable demos included.
- [ ] Microsoft Stream link opens for faculty; timestamps and contribution matrix match.
- [ ] Correct LMS upload and deadline verified.

## 12. Individual Contribution Declaration

We declare that the identified contributions are accurate, code and evaluation evidence are authentic, AI assistance is disclosed, and every member can explain and reproduce their own work.

| Member | Registration No. | Owned source files/tasks | Commit IDs/evidence | Signature/date |
|---|---|---|---|---|
| 1 | [] | [] | [] | [] |
| 2 | [] | [] | [] | [] |
| 3 | [] | [] | [] | [] |
| 4 | [] | [] | [] | [] |

---

# Appendix A — Group 72 Topic Requirements

## Film-production Location and Permit Coordination Assistant

### Phase I — Core Implementation

Track:
- Filming locations.
- Permits.
- Approved dates.
- Restrictions.
- Production requirements.

**Core rule:** Prevent location bookings from proceeding when mandatory approvals are missing.

### Possible Phase II Extension

- Location-document RAG.
- Calendar conflict detection.
- Permit status monitoring.
- Production-team notifications.

### Suggested Technology Stack (from assignment)

- Python.
- Flask.
- SQLite.

The stack is suggested, not mandatory. Any chosen alternative should be justified and its operation documented.

---

## Notes for the Group 72 Implementation

These are practical interpretations of the assignment topic to help translate the stated requirements into implementation tasks. They are not additional official requirements:

- Model location records with location details, availability, permitted filming activities, restrictions, capacity/access conditions and status.
- Model permits/approvals with issuing authority, approval status, required documents, valid dates and conditions.
- Represent booking requests with requested location, production, dates, activity, crew/equipment details and required approvals.
- Enforce a validation workflow: **request → check availability → validate requirements/restrictions → verify mandatory approvals → confirm or reject/pending**.
- Keep booking actions truthful: confirmed, simulated, failed, or awaiting approval must be explicit.
- Include realistic scenarios such as searching for a location, checking availability, requesting a booking, identifying missing permits, resolving a date conflict, and querying the status of a booking/permit.
- For testing, use synthetic locations, permits and production data unless authorized data is available.
