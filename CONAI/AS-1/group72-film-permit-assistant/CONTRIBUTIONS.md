# Contributions - Group 72 (Film-production location and permit coordination assistant)

> Fill in every `[ ... ]` placeholder with real data before submission. Commit IDs, video timestamps and the
> "challenge and resolution" text must reflect what each member actually did; evaluators compare this file with the
> repository history and the Stream recording.

## Team

| Member | Name | Registration No. | Role |
|---|---|---|---|
| 1 | [name] | [reg no.] | Data model, business rules and tool layer |
| 2 | [name] | [reg no.] | Language understanding (NLU) and evaluation data |
| 3 | [name] | [reg no.] | Dialogue manager, state and responses |
| 4 | [name] | [reg no.] | API/UI, tests, scripts, documentation (coordinator) |

Coordinator: [name]

## Individual contribution matrix (D5)

| Member | Registration No. | Technical contribution | Video timestamp | Demonstrated component | Repository evidence |
|---|---|---|---|---|---|
| 1 | [reg no.] | SQLite schema + seed data, rule engine, simulated permit registry, tool layer with action statuses | [mm:ss-mm:ss] | Run `pytest tests/test_rules.py`, show blocked booking and the audit log | [commit IDs] / `src/film_assistant/db.py`, `seed_data.py`, `rules.py`, `registry.py`, `tools.py` |
| 2 | [reg no.] | Rule-based NLU: preprocessing, intent classifier, entity extraction, date parser, evaluation sets | [mm:ss-mm:ss] | Run `python evaluation/run_eval.py`, parse live utterances | [commit IDs] / `nlu.py`, `dateparse.py`, `evaluation/`, `tests/test_nlu.py` |
| 3 | [reg no.] | Multi-turn dialogue manager: slot filling, clarification, confirmation, context carry-over, response templates | [mm:ss-mm:ss] | Walk through UC3, UC4, UC5 transcripts in the CLI | [commit IDs] / `dialogue.py`, `state.py`, `responses.py`, `models.py` |
| 4 | [reg no.] | Flask API + web UI, CLI, configuration, security checks, scenario/API tests, evidence scripts, report | [mm:ss-mm:ss] | Start the app, call `/api/chat`, run `pytest` and `scripts/run_scenarios.py` | [commit IDs] / `app.py`, `cli.py`, `config.py`, `run.py`, `templates/`, `tests/`, `scripts/` |

## Challenge and resolution (one per member; replace with your own account)

| Member | Technical challenge | Resolution in the code |
|---|---|---|
| 1 | A booking could pass validation and then clash with another booking written a moment later. | `book()` re-validates at execution time and a partial unique index (`uq_active_booking`) makes the database itself reject a second active booking for the same location and date. |
| 2 | "the warehouse" matches two locations; "31 Feb" is a date-shaped string that is not a date. | Weighted token scoring returns a candidate list instead of guessing; the date parser distinguishes "no date" from "invalid date" and never silently picks another date. |
| 3 | A reply such as "30" can be a crew size, a menu choice or noise depending on what the bot asked. | The state keeps an `awaiting` field; each reply is interpreted against it, and an invalid value clears the slot so an old value cannot be reused silently. |
| 4 | Making results reproducible and keeping admin/test hooks from becoming attack surface. | Fixed reference date and seeds, shared scenario data for tests and evidence, admin endpoints disabled unless a token is configured and compared with `hmac.compare_digest`. |

## Individual contribution declaration

We declare that the identified contributions are accurate, code and evaluation evidence are authentic, AI assistance is
disclosed (see `docs/AI_DISCLOSURE.md`), and every member can explain and reproduce their own work.

| Member | Registration No. | Owned source files / tasks | Commit IDs / evidence | Signature / date |
|---|---|---|---|---|
| 1 | [ ] | [ ] | [ ] | [ ] |
| 2 | [ ] | [ ] | [ ] | [ ] |
| 3 | [ ] | [ ] | [ ] | [ ] |
| 4 | [ ] | [ ] | [ ] | [ ] |
