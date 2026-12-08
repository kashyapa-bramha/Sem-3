# Film-production location and permit coordination assistant

Group 72 - Conversational AI (S1-26_AIMLCZG521), Assignment 1 Phase I.

A multi-turn conversational assistant for location managers. It answers permit, restriction and availability
questions, books locations, applies for permits (simulated) and cancels bookings, and **refuses to proceed while a
mandatory approval is missing**. Every backend action is labelled `SUCCESS`, `SIMULATED`, `FAILED`,
`PENDING APPROVAL` or `BLOCKED`; the bot never reports success unless the operation really happened.

No LLM or API key is needed: NLU is rule-based (regex + fuzzy matching), dialogue management and rules are our own
code, data is synthetic and stored in SQLite.

## Architecture (short)

```
User -> Web UI / CLI / JSON API -> Flask (validation) -> DialogueManager
         DialogueManager -> NLU (intent + entities) ; StateStore (sessions table)
         DialogueManager -> ToolBox -> rules.evaluate (pure) ; PermitRegistry (simulated, can be offline) ; SQLite
```

Full diagrams, interface tables and the technology decision table: [docs/D2_architecture.md](docs/D2_architecture.md).
Problem definition and use cases: [docs/D1_problem_and_use_cases.md](docs/D1_problem_and_use_cases.md).

## Prerequisites
- Python 3.10 or newer (tested on 3.12), pip
- No external services, no API keys

## Setup

Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # optional; defaults work without it
```
Linux/macOS:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run

| Command | What it does |
|---|---|
| `python run.py` | Web chat UI and API at http://127.0.0.1:5000 |
| `python run.py --cli` | Chat in the terminal (`/reset`, `/quit`) |
| `python run.py --reset-db` | Drop and re-seed `data/film_assistant.db` |

For reproducible demos set the reference date first (otherwise today's real date is used, and the seed data
are dated Jan-Mar 2027):
```powershell
$env:ASSISTANT_TODAY = "2026-12-06"
python run.py
```

### Expected input / output
```
you> I'm with Monsoon Diaries
bot> Noted: you are working on Monsoon Diaries. I'll use it for permit checks and bookings.
you> Book Harbour Warehouse for 15 Jan 2027
bot> How many crew members will be on site?
you> 25 people
bot> Please confirm this booking: ... Permit check: 3 of 3 required permits approved for this date.
you> yes
bot> [SUCCESS] Booking #4 recorded in the booking database: ...
     [SIMULATED] Notification to the Harbour Warehouse owner: simulated only; no email or message was sent.
```
More samples (26 scenarios): [evidence/transcripts/](evidence/transcripts/).

### API
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/chat -Method POST -ContentType application/json `
  -Body '{"message":"Is Old Fort Courtyard approved for 10 Feb 2027?","session_id":"demo1"}'
```
| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | `{"message": "...", "session_id": "optional"}` -> `reply`, `intent`, `statuses`, `awaiting`, `entities`, `latency_ms` |
| `GET /api/sessions/<id>` | Current dialogue state (debug) |
| `GET /api/locations`, `GET /api/health` | Catalogue and health |
| `POST /api/admin/registry` | Demo only: `{"online": false}` simulates a permit-registry outage. Needs header `X-Admin-Token`; disabled unless `ADMIN_TOKEN` is set |
| `POST /api/admin/permits/<id>/decide` | Demo only: `{"decision": "approve"|"reject"}` stands in for the authority |

## Synthetic data
Productions: *Monsoon Diaries*, *Neon Alley*, *Silver Reel*. Locations: Harbour Warehouse, Riverside Warehouse,
Old Fort Courtyard, City Market Street, Lakeside Park, Sunrise Beach, Central Railway Platform 3, Grand Hotel Ballroom.
Say `help` or `list locations` in the chat for details. All data are invented; no real people or permits.

## Tests and evidence

```powershell
python -m pytest -v                         # 81 tests: unit, scenario, negative, API, safety sweep
python scripts/run_scenarios.py             # writes evidence/transcripts/*.md and scenario_results.json
python evaluation/run_eval.py               # NLU accuracy, safety sweep, context and latency -> evidence/eval_results.json
python scripts/make_diagrams.py             # docs/diagrams/*.png
python scripts/make_report.py               # report/Group_72_A1_PhaseI_Report.pdf (reads evidence/)
```
`tests/scenarios_data.py` is the single source of truth for the 10 use-case and 16 negative/edge scenarios used by both
pytest and the transcript generator.

| Evidence | Location |
|---|---|
| Pytest log | `evidence/pytest_log.txt` |
| Scenario transcripts + results | `evidence/transcripts/`, `evidence/scenario_results.json` |
| Evaluation metrics | `evidence/eval_results.json`, `evidence/eval_console.txt` |
| Live API demo (server started with `python run.py`) | `evidence/api_demo.txt` |
| Screenshots | Add your own from BITS Prayogshala to `evidence/screenshots/` |

## Current limitations (details in the report, section 9)
- Rule-based NLU: 100 % on the main labelled set but only 72 % on the harder stress set (unusual verbs/phrasings).
- Day-level dates only; no time slots or multi-day shoots.
- Permit registry, owner notification and cancellation approval are simulated.
- No end-user authentication, rate limiting or HTTPS; Flask development server; SQLite single writer.
- Phase II (planned): location-document RAG with citations, calendar conflict detection, permit status monitoring,
  production-team notifications, approval workflow.

## Team ownership
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| Member | Module | Main files |
|---|---|---|
| 1 | Data model, business rules, tools | `db.py`, `seed_data.py`, `rules.py`, `registry.py`, `tools.py` |
| 2 | NLU and evaluation data | `nlu.py`, `dateparse.py`, `evaluation/` |
| 3 | Dialogue manager and state | `dialogue.py`, `state.py`, `responses.py`, `models.py` |
| 4 | API/UI, tests, scripts, docs | `app.py`, `cli.py`, `config.py`, `run.py`, `templates/`, `tests/`, `scripts/` |

## Repository layout
```
src/film_assistant/   application code      tests/       pytest suite and shared scenarios
evaluation/           metrics               scripts/     evidence, diagrams, report generators
evidence/             generated evidence    docs/        D1, D2, AI disclosure, diagrams
report/               PDF report            run.py       entry point
```

## AI assistance
Disclosed in [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md).
