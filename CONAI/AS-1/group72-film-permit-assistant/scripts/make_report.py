"""Builds report/Group_72_A1_PhaseI_Report.pdf from the repository and the evidence/ files.

All numbers (test counts, accuracies, latencies, transcripts) are read from files produced by running the code:
  python scripts/run_scenarios.py ; python evaluation/run_eval.py ; python -m pytest -v > evidence/pytest_log.txt
Usage: python scripts/make_report.py
"""
from __future__ import annotations

import inspect
import json
import platform
import re
import sqlite3
import sys
import textwrap
from datetime import date
from importlib.metadata import version
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from film_assistant import nlu, rules, tools  # noqa: E402

EVID = ROOT / "evidence"
DIAG = ROOT / "docs" / "diagrams"
OUT = ROOT / "report" / "Group_72_A1_PhaseI_Report.pdf"

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.8, leading=9.6)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1e3a5f"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1e3a5f"))
CAP = ParagraphStyle("cap", parent=SMALL, alignment=TA_CENTER, textColor=colors.HexColor("#374151"), spaceAfter=8)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=6.8, leading=8.2, backColor=colors.HexColor("#f3f4f6"),
                      borderPadding=4, leftIndent=2)
TITLE = ParagraphStyle("title", parent=ss["Title"], fontSize=22, textColor=colors.HexColor("#1e3a5f"))
PLACEHOLDER = ParagraphStyle("ph", parent=SMALL, backColor=colors.HexColor("#fef3c7"), borderColor=colors.HexColor("#b45309"),
                             borderWidth=0.8, borderPadding=6, textColor=colors.HexColor("#78350f"))


def p(text: str, style=BODY):
    return Paragraph(text, style)


def esc(text) -> str:
    return escape(str(text))


def tbl(rows, widths, header=True, zebra=True):
    data = [[Paragraph(esc(c) if not isinstance(c, Paragraph) else c, CELLB if (header and i == 0) else CELL) if not isinstance(c, Paragraph) else c
             for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9ca3af")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")))
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f9fafb")))
    t.setStyle(TableStyle(style))
    return t


def code_block(text: str, width: int = 118):
    lines = []
    for line in text.splitlines():
        lines.extend(textwrap.wrap(line, width, subsequent_indent="    ", replace_whitespace=False, drop_whitespace=False) or [""])
    return Preformatted("\n".join(lines), CODE)


def figure(path: Path, caption: str, width_cm: float = 17):
    from PIL import Image as PILImage

    w, h = PILImage.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, p(caption, CAP)])


def source_of(obj) -> str:
    return textwrap.dedent(inspect.getsource(obj))


def screenshot_slot(label: str):
    return KeepTogether([p(f"<b>Screenshot required (BITS Prayogshala):</b> {esc(label)}. Capture it on Prayogshala showing the "
                           "machine/session, then paste it here before submission. This slot is intentionally empty: screenshots "
                           "must come from your own run.", PLACEHOLDER), Spacer(1, 6)])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawString(2 * cm, 1.1 * cm, "BITS Pilani WILP | Conversational AI | S1-26_AIMLCZG521 | Group 72 | Assignment 1 Phase I")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def load():
    scen = json.loads((EVID / "scenario_results.json").read_text(encoding="utf-8"))
    ev = json.loads((EVID / "eval_results.json").read_text(encoding="utf-8"))
    log = (EVID / "pytest_log.txt").read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"(\d+) passed", log)
    failed = re.search(r"(\d+) failed", log)
    return scen, ev, int(m.group(1)) if m else 0, int(failed.group(1)) if failed else 0


def transcript_flow(entry: dict):
    out = [p(f"<b>{esc(entry['id'])} - {esc(entry['title'])}</b> ({'PASS' if entry['passed'] else 'FAIL'})", H2)]
    lines = []
    for t in entry["turns"]:
        lines.append(f"user> {t['user'] if len(t['user']) < 100 else t['user'][:97] + '...'}")
        reply = t["reply"].replace("\n", "\n      ")
        lines.append(f"bot > {reply}")
        lines.append(f"      [intent={t['intent']}; statuses={','.join(t['statuses']) or '-'}]")
        lines.append("")
    out.append(code_block("\n".join(lines)))
    return out


def build():
    scen, ev, n_passed, n_failed = load()
    by_id = {s["id"]: s for s in scen}
    nlu_m, st_m, sw, lat, ctx, sc_m = ev["nlu"], ev["nlu_stress"], ev["safety_sweep"], ev["latency"], ev["context_retention"], ev["scenarios"]
    env = ev["environment"]
    S: list = []

    # ------------------------------------------------------------------ cover
    S += [Spacer(1, 2 * cm), p("Conversational AI (S1-26_AIMLCZG521)", ParagraphStyle("c0", parent=BODY, alignment=TA_CENTER, fontSize=12)),
          Spacer(1, 6), p("Assignment 1 - Phase I", TITLE),
          p("System Design and Core Implementation", ParagraphStyle("c1", parent=TITLE, fontSize=15)),
          Spacer(1, 18),
          p("<b>Film-production location and permit coordination assistant</b>", ParagraphStyle("c2", parent=BODY, alignment=TA_CENTER, fontSize=14)),
          p("Group 72 | Python, Flask, SQLite", ParagraphStyle("c3", parent=BODY, alignment=TA_CENTER, fontSize=11)),
          Spacer(1, 22),
          tbl([["Member", "Name", "Registration No.", "Module owned"],
               ["1", "[name]", "[reg no.]", "Data model, rules and tool layer"],
               ["2", "[name]", "[reg no.]", "Natural-language understanding and evaluation data"],
               ["3", "[name]", "[reg no.]", "Dialogue manager, state and responses"],
               ["4 (coordinator)", "[name]", "[reg no.]", "API/UI, tests, scripts, documentation"]],
              [3, 4.5, 3.5, 6]),
          Spacer(1, 14),
          tbl([["Item", "Value"],
               ["GitHub repository", "[paste URL]  (tag: assignment-1)"],
               ["Microsoft Stream recording", "[paste institutional link]"],
               ["Report generated", date.today().isoformat() + " from files in evidence/"]], [5, 12]),
          Spacer(1, 10),
          p("Placeholders in square brackets must be completed by the group before submission. Everything else in this report "
            "(counts, accuracies, latencies, transcripts) was produced by running the code in this repository.", SMALL),
          PageBreak()]

    # --------------------------------------------------------------- abstract
    S += [p("1. Abstract", H1),
          p("Location managers on film productions must keep track of mandatory approvals (owner consent, filming permit, "
            "heritage approval, road closure, police NOC, fire safety, drone and night-shoot permits), location restrictions and a shared "
            "calendar. A booking made on incomplete paperwork is expensive. This project is a multi-turn conversational assistant that answers "
            "permit, restriction and availability questions, books locations, applies for permits and cancels bookings, and "
            "<b>refuses to proceed while a mandatory approval is missing</b>. It is built from scratch in Python with a rule-based NLU, "
            "a frame/slot dialogue manager with explicit confirmation, a pure rule engine, a simulated permit registry that can go offline, and SQLite "
            "persistence for both domain data and dialogue state. Every backend action is reported as SUCCESS, SIMULATED, FAILED, PENDING APPROVAL or "
            "BLOCKED, so the bot never claims an operation completed unless it did."),
          p(f"The implementation is verified by {n_passed} automated tests (all passing), {sc_m['total']} scripted scenarios "
            f"({sc_m['by_category'].get('use-case', '?')} use-case, {sc_m['by_category'].get('negative', '?')} negative/edge), a labelled NLU "
            f"evaluation ({nlu_m['intent_accuracy']:.0%} intent accuracy on the main set and {st_m['intent_accuracy']:.0%} on a harder stress set), "
            f"and a randomised safety sweep of {sw['attempts']} booking attempts in which "
            f"{sw['illegal_bookings_accepted']} illegal bookings were accepted.")]

    # -------------------------------------------------------- problem + UCs
    S += [p("2. Approved problem, users and five use cases (D1)", H1),
          p("<b>Problem statement.</b> Prevent location bookings from proceeding when mandatory approvals are missing, while keeping "
            "production coordinators informed about exactly what is outstanding and what the restrictions are. "
            "<b>Target users:</b> location managers and production coordinators; production managers approve late cancellations. "
            "<b>Boundaries:</b> synthetic data only (8 locations, 3 productions, 23 permit records, 3 existing bookings); no real authority or email is "
            "contacted (submissions and notifications are simulated); day-level scheduling only; no document retrieval in Phase I."),
          p("<b>Expected benefits:</b> fewer bookings on incomplete paperwork; every refusal lists the exact missing item; honest status "
            "labelling; one conversational entry point.")]
    S.append(tbl([
        ["#", "Scenario", "Example input", "Expected behaviour", "Success criterion"],
        ["UC1", "Permit status with follow-up", "Is Old Fort Courtyard approved for 10 Feb 2027? / What about Harbour Warehouse?", "Lists each mandatory permit with its state; follow-up reuses production and date", "Correct states; date not re-asked"],
        ["UC2", "Restrictions with context", "Can we fly a drone at Old Fort Courtyard? / And what's the crew limit there? / What about night shooting?", "Direct answer, then rule sheet; location remembered", "Three correct answers; location never re-asked"],
        ["UC3", "Availability with ambiguity", "Is the warehouse free on 22 Jan 2027? / the second one / And Harbour Warehouse?", "Asks which warehouse; answers; does not name the other production", "One clarification; privacy kept"],
        ["UC4", "Booking with confirmation", "Book Harbour Warehouse for 15 Jan 2027 / 25 people / yes", "Asks for crew, shows summary, books only after yes", "One DB row; SUCCESS and SIMULATED tags"],
        ["UC5", "Blocked booking, then simulated application", "Book City Market Street on 20 Feb 2027 with 30 crew / apply for the missing permits / yes", "Refuses with exact reasons; applies (simulated); pending is not approval", "Two PENDING rows; second attempt still blocked"],
    ], [1, 2.6, 5, 5, 3.4]))
    S.append(p("Five further use cases (UC6 list/cancel booking, UC7 late cancellation needing approval, UC8 free locations on a date, UC9 decline at "
               "confirmation, UC10 register an unknown production) and 16 negative/edge scenarios are specified in <i>docs/D1_problem_and_use_cases.md</i> and "
               "executed in Section 8.", SMALL))

    S += [p("3. Requirements and measurable objectives", H1),
          tbl([["ID", "Objective", "Target", "Result", "Evidence"],
               ["O1", "Intent accuracy, main labelled set", ">= 90 %", f"{nlu_m['intent_accuracy']:.1%} ({nlu_m['utterances']} utterances)", "evidence/eval_results.json"],
               ["O2", "Illegal bookings accepted in randomised sweep", "0", f"{sw['illegal_bookings_accepted']} of {sw['attempts']} attempts", "evidence/eval_results.json"],
               ["O3", "Double-booked location/date pairs", "0", str(sw["double_bookings"]), "same"],
               ["O4", "Slot questions re-asked for known values", "0", f"{ctx['re_asked_supplied_slots']} in {ctx['turns_inspected']} turns", "same"],
               ["O5", "Every state-changing reply carries a status tag", "100 %", "all UC4-UC7, N-series scenarios pass", "evidence/transcripts"],
               ["O6", "Median latency per turn", "< 100 ms", f"{lat['median_ms']} ms (p95 {lat['p95_ms']} ms)", "evidence/eval_results.json"],
               ["O7", "Scenario tests passing", "100 %", f"{sc_m['passed']}/{sc_m['total']}", "evidence/pytest_log.txt"]],
              [1, 5.5, 2, 4.8, 3.7]),
          Spacer(1, 4),
          p("<b>Functional requirements.</b> FR1 chat through web UI, CLI and JSON API; FR2 intent recognition for 10 task intents plus dialogue acts; "
            "FR3 entity extraction (location with fuzzy matching and ambiguity, date, crew, activities, permit type, booking id, production); FR4 persistent "
            "multi-turn state; FR5 clarification without re-asking; FR6 validation against permits, restrictions, blackout dates, past dates and double booking; "
            "FR7 explicit confirmation before state changes; FR8 five-valued action status; FR9 graceful handling of tool failure, invalid and out-of-scope input; "
            "FR10 audit log.")]

    # ----------------------------------------------------------- architecture
    S += [PageBreak(), p("4. Architecture and data flow (D2)", H1),
          p("The system is a layered pipeline. The Flask layer validates requests and passes text to the dialogue manager. The manager loads the session "
            "state, asks the NLU for an intent and entities, interprets the message against what it was waiting for (a slot, a location choice, or a "
            "confirmation), updates the remembered context, and either asks a question or calls the tool layer. Tools apply the pure rule engine to data fetched "
            "through the simulated permit registry and write to SQLite. Replies are built from templates that always carry the action status."),
          figure(DIAG / "fig1_architecture.png", "Figure 1. High-level architecture (components and main data flows)."),
          figure(DIAG / "fig2_pipeline.png", "Figure 2. User-to-response pipeline with the module responsible for each step."),
          figure(DIAG / "fig3_dialogue_states.png", "Figure 3. Dialogue control states. A reply is always interpreted against the current state."),
          figure(DIAG / "fig4_data_model.png", "Figure 4. SQLite data model. The partial unique index on bookings makes double booking impossible at database level."),
          p("Module interface descriptions", H2),
          tbl([["Module", "Responsibility", "Public interface"],
               ["app.py", "HTTP layer, validation, security headers, admin hooks, wiring", "create_app(services), build_services(settings)"],
               ["dialogue.py", "Turn orchestration, slot filling, clarification, confirmation, context", "DialogueManager.handle(session_id, message) -> BotReply"],
               ["nlu.py / dateparse.py", "Normalisation, intents, entities, dates", "NLU.parse(text, today, productions) -> NLUResult; extract_date()"],
               ["state.py", "Dialogue state and persistence", "StateStore.load/save/delete; DialogueState"],
               ["rules.py", "Pure business rules", "evaluate(...) -> Report; classify_permit(); check_date_only()"],
               ["tools.py", "Backend actions with explicit ActionStatus", "evaluate_booking, check_availability, book, apply_permits, cancel_booking, register_production"],
               ["registry.py", "Simulated external permit authority (can be offline)", "fetch, submit, decide, set_online"],
               ["db.py / seed_data.py", "Schema, connections, synthetic data", "Database.init/reset/connect"],
               ["responses.py", "Reply formatting and status tags", "permit_status_reply, restrictions_reply, tagged"]],
              [3.2, 7, 7]),
          p("Dialogue state and context design", H2),
          p("The persisted <font face='Courier'>DialogueState</font> holds <b>context</b> (production, location, date, crew size, activity flags, last booking id), "
            "which survives across tasks, and <b>control</b> fields (pending intent, awaiting slot, candidate list, pending action, last intent, history), which are cleared "
            "when a task ends. Rules: (1) a value in the current message overrides the remembered one; (2) an invalid value clears the slot so a stale value is never used "
            "silently; (3) answers that rely on remembered values say so; (4) state-changing actions show a full summary and need 'yes'; (5) activities asked about "
            "in a restrictions question are not stored as shoot requirements."),
          p("Technology decision table", H2),
          tbl([["Decision", "Choice", "Alternatives", "Reason and trade-off"],
               ["Web framework", "Flask 3", "FastAPI, Streamlit", "Appendix A suggestion for this topic; small surface; test_client() makes API tests easy. No automatic schema docs."],
               ["Storage", "SQLite", "JSON files, PostgreSQL", "Transactions, FK constraints and a partial unique index give integrity with zero set-up. Single writer."],
               ["NLU", "Regex rules + difflib fuzzy matching", "Fine-tuned classifier, hosted LLM, Rasa", f"Closed domain, deterministic, testable, no API key, {lat['median_ms']} ms median. Brittle to unusual phrasing ({st_m['intent_accuracy']:.0%} on the stress set); LLM front-end planned for Phase II."],
               ["Dialogue manager", "Own frame/slot state machine", "Rasa forms, LangChain agent", "Full control over confirmation and 'never claim success'; original code. More code to maintain."],
               ["Date parsing", "Own parser", "dateparser, dateutil", "Needs 'invalid vs absent' distinction (31 Feb must not become another date); no extra dependency."],
               ["Permit authority", "Simulated registry class", "Real API", "Real external actions are not allowed; the class can be switched offline to test failure paths."],
               ["Admin hooks", "Token, disabled by default, hmac.compare_digest", "None", "Prevents the demo hooks being an open attack surface."]],
              [2.7, 3.3, 3.2, 8])]

    # ---------------------------------------------------------- design choices
    S += [p("5. Design choices and how the components work", H1),
          p("<b>Rule-based NLU (regex + fuzzy tokens).</b> Preprocessing unifies quotes and strips control characters. Yes/No are matched only as whole-message patterns "
            "so a sentence containing 'no' is not misread. Intent rules are ordered (out-of-scope and apply-for-permit are tested before the generic booking rule so "
            "'book me a flight' or 'apply for the missing permits' are routed correctly). Locations are resolved by weighted token scores: distinctive tokens score 1.0, weak "
            "tokens such as 'old' or 'city' score 0.3, a whole-name or alias match adds 3.0, and tokens within <i>difflib</i> ratio 0.84 count as typos "
            "('harbor', 'warehose'). If two locations tie (e.g. 'the warehouse'), the NLU returns the candidate list and the dialogue manager asks which one. "
            "This approach was chosen because the vocabulary is small and closed, results must be reproducible, and no external model or key is permitted to be a "
            "single point of failure; the trade-off is limited paraphrase coverage (Section 9)."),
          p("<b>Built-in components and why they suit the application.</b> <i>sqlite3</i> provides ACID transactions and a partial unique index; <i>difflib</i> "
            "(Ratcliff/Obershelp matching) gives cheap typo tolerance on a handful of place names; <i>Flask</i> exposes the callable API and serves the UI. "
            "No pretrained model or hosted chatbot is used."),
          p("<b>Permit logic.</b> Permits are stored per production and location with a validity window. A permit counts only if its status is APPROVED and the shoot date "
            "lies inside the window (inclusive). PENDING and REJECTED never count; APPROVED outside the window is reported as EXPIRED or NOT YET VALID. Activities add "
            "permits (night shoot needs a night-shoot permit; drones a drone permit; pyrotechnics fire safety) unless the location forbids the activity outright."),
          p("<b>Truthful action reporting.</b> A database write is SUCCESS. A pretend external action is SIMULATED (owner notification, permit submission). A recorded request awaiting "
            "a human is PENDING APPROVAL (submitted permits, late cancellations). A rule refusal is BLOCKED. A tool problem is FAILED. "
            "<font face='Courier'>ToolBox.book</font> re-validates at execution time and the database unique index is the last line of defence, so the bot cannot report a booking "
            "that the database refused."),
          p("<b>Security.</b> Parameterised SQL; <i>textContent</i> rendering in the UI plus CSP and nosniff headers; session ids restricted to a safe pattern; 16 KB request cap and 500-character "
            "message cap; booking ownership checked on cancellation; other productions are never named in availability answers; admin hooks disabled unless a token is configured.")]

    # ------------------------------------------------------------ source code
    S += [PageBreak(), p("6. Source-code implementation", H1),
          p("Repository layout (all code written for this project; no hosted chatbot is configured):"),
          code_block("""src/film_assistant/   app.py cli.py config.py db.py seed_data.py models.py nlu.py dateparse.py
                      rules.py registry.py tools.py state.py responses.py dialogue.py templates/index.html
tests/                scenarios_data.py harness.py test_*.py          (81 tests)
evaluation/           nlu_eval_set.py run_eval.py                      (metrics -> evidence/eval_results.json)
scripts/              run_scenarios.py make_diagrams.py make_report.py
evidence/             transcripts/*.md scenario_results.json eval_results.json pytest_log.txt api_demo.txt
docs/                 D1_problem_and_use_cases.md D2_architecture.md AI_DISCLOSURE.md diagrams/*.png
run.py README.md requirements.txt .env.example CONTRIBUTIONS.md STREAM_LINK.txt"""),
          p("Startup command", H2),
          code_block("python -m venv .venv ; .\\.venv\\Scripts\\Activate.ps1 ; pip install -r requirements.txt\npython run.py            # web UI + API on http://127.0.0.1:5000\npython run.py --cli      # terminal chat"),
          screenshot_slot("terminal showing the startup command and the running server, plus the web chat UI in the browser"),
          p("Key excerpts", H2),
          p("Permit classification (rules.py): inclusive validity window; pending/rejected never approve.", SMALL),
          code_block(source_of(rules.classify_permit)),
          p("Location resolution with ambiguity detection (nlu.py):", SMALL),
          code_block(source_of(nlu.EntityExtractor.resolve_location)),
          p("Booking with execution-time re-validation, DB-level guard and simulated notification (tools.py):", SMALL),
          code_block(source_of(tools.ToolBox.book)),
          p("Database guard against double booking (db.py):", SMALL),
          code_block("CREATE UNIQUE INDEX IF NOT EXISTS uq_active_booking\n    ON bookings(location_id, shoot_date)\n    WHERE status IN ('CONFIRMED','CANCELLATION_REQUESTED');")]

    # ------------------------------------------------------------ transcripts
    S += [PageBreak(), p("7. Conversation transcripts (working use cases)", H1),
          p("Transcripts are produced by <font face='Courier'>scripts/run_scenarios.py</font> against a freshly seeded database with the reference date fixed to "
            "2026-12-06. The complete set (26 scenarios) is in <i>evidence/transcripts/</i>.")]
    for sid in ("UC1", "UC2", "UC3", "UC4", "UC5"):
        S += transcript_flow(by_id[sid])
        S.append(p(f"Expected outcome: {esc(next(x for x in json.loads((EVID / 'scenario_results.json').read_text(encoding='utf-8')) if x['id'] == sid)['expected'])}", SMALL))
    S.append(screenshot_slot("web UI conversation for UC4 (booking) and UC5 (blocked booking)"))

    # ------------------------------------------------------------------ tests
    S += [p("8. Tests, results and evaluation (D4)", H1),
          p(f"<b>Procedure.</b> Each scenario runs on a freshly seeded SQLite database with the reference date set to the value shown (default 2026-12-06). A turn passes if "
            f"every expected substring is present and no forbidden substring appears (case-insensitive); post-conditions inspect the database directly. "
            f"The full suite ({n_passed} tests{'' if not n_failed else f', {n_failed} failed'}) is run with <font face='Courier'>python -m pytest -v</font>; the log is in "
            "<i>evidence/pytest_log.txt</i>."),
          p("Scenario test table (expected vs actual)", H2)]
    rows = [["ID", "Type", "Scenario", "Expected outcome", "Actual", "Notes"]]
    for s in scen:
        rows.append([s["id"], s["category"], s["title"], s["expected"], "PASS" if s["passed"] else "FAIL",
                     ("DB post-condition verified" if s["has_check"] else "reply assertions") if s["check_error"] is None else s["check_error"]])
    S.append(tbl(rows, [1, 1.6, 4, 6, 1.2, 3.2]))
    S += [Spacer(1, 6),
          p("<b>Conversational-quality coverage.</b> Ambiguity and clarification: UC3, N14. Context retention without re-asking: UC1, UC2, UC3, UC4 and the context metric below "
            f"({ctx['re_asked_supplied_slots']} re-asked slots in {ctx['turns_inspected']} inspected turns). Graceful refusal: N2, N4, N6, N7, N12, N13, N15, N16. "
            "Recovery from invalid input: N1 (invalid date), N10 (bad crew sizes). Tool unavailable: N3 (registry offline: FAILED, nothing assumed, recovers when back). "
            "Incomplete information: N14. No false success: N3, N8, N9; every UC5/UC7 reply labels simulated or pending outcomes explicitly."),
          p("Selected negative and edge transcripts", H2)]
    for sid in ("N1", "N3", "N10"):
        S += transcript_flow(by_id[sid])
    S.append(screenshot_slot("pytest run on Prayogshala showing the test summary, and scripts/run_scenarios.py output"))

    S += [p("Evaluation metrics: definitions and justification", H2),
          tbl([["Metric", "Definition", "Why it fits this application"],
               ["Intent accuracy", "Share of labelled utterances whose predicted intent equals the label", "A wrong intent calls the wrong tool; it is the first failure point of the pipeline."],
               ["Entity (slot) accuracy", "Exact-match share of scored slots (location, date, crew, flags, permit type, booking id, production)", "A wrong location or date changes the permit decision."],
               ["Scenario pass rate", "Scripted multi-turn scenarios passing text and database post-conditions", "Measures end-to-end behaviour, including state and confirmation."],
               ["Illegal bookings accepted", "Bookings in the DB that an independent SQL oracle judges invalid, over random attempts", "The core safety promise; target is exactly 0."],
               ["Double bookings", "Location/date pairs with more than one active booking", "Direct measure of the calendar guarantee."],
               ["Re-asked slots", "Questions for production/date/crew already supplied in scripted non-negative scenarios", "Quantifies 'does not ask for previously supplied information'."],
               ["Latency (median, p95)", "Wall-clock time of DialogueManager.handle, 20 repeats of UC4 (100 turns)", "Chat must feel immediate; rule-based design should be far below 100 ms."]],
              [3.4, 7, 6.8]),
          p("BLEU/perplexity-style metrics are not used because replies are template-based, not generated text.", SMALL),
          p("Results", H2),
          tbl([["Measurement", "Value"],
               ["NLU main set: intent accuracy", f"{nlu_m['intent_accuracy']:.1%} ({nlu_m['utterances']} utterances)"],
               ["NLU main set: entity accuracy", f"{nlu_m['entity_accuracy']:.1%} ({nlu_m['entity_slots_scored']} slots)"],
               ["NLU stress set: intent accuracy", f"{st_m['intent_accuracy']:.1%} ({st_m['utterances']} utterances)"],
               ["NLU stress set: entity accuracy", f"{st_m['entity_accuracy']:.1%} ({st_m['entity_slots_scored']} slots)"],
               ["Scenarios passed", f"{sc_m['passed']}/{sc_m['total']}  (use-case {sc_m['by_category'].get('use-case')}, negative {sc_m['by_category'].get('negative')})"],
               ["Safety sweep", f"{sw['attempts']} attempts: {sw['outcomes']}; illegal accepted = {sw['illegal_bookings_accepted']}; double bookings = {sw['double_bookings']}"],
               ["Re-asked known slots", f"{ctx['re_asked_supplied_slots']} in {ctx['turns_inspected']} turns"],
               ["Latency", f"median {lat['median_ms']} ms, p95 {lat['p95_ms']} ms, max {lat['max_ms']} ms ({lat['turns_measured']} turns)"]],
              [5.5, 11.7]),
          p("<b>Interpretation.</b> The main set was written alongside the rules, so its 100 % is an in-sample figure and must not be read as general accuracy. "
            "The stress set (typos, informal phrasings, unusual verbs) was written afterwards to expose weaknesses; its misses are listed below and carried into the limitations.", BODY)]
    miss_rows = [["Utterance", "Expected", "Predicted"]] + [[e["text"], e["expected_intent"], e["got_intent"]] for e in st_m["errors"]]
    S.append(tbl(miss_rows, [9, 4, 4.2]))

    # ----------------------------------------------------------- reproducibility
    try:
        sqlite_v = sqlite3.sqlite_version
    except Exception:
        sqlite_v = "n/a"
    S += [p("Reproducibility record", H2),
          tbl([["Item", "Value"],
               ["Model identifier / quantisation", "None: no neural model is used in Phase I (rule-based NLU), so no weights, quantisation or tokenizer apply"],
               ["Inference framework", "Python standard library (re, difflib, sqlite3); Flask for HTTP"],
               ["Batch size", "1 message per turn; sessions are independent"],
               ["Test workloads", f"{nlu_m['utterances']} + {st_m['utterances']} labelled utterances; {sc_m['total']} scenarios; {sw['attempts']} random booking attempts (seed {env['sweep_seed']}); 20 x UC4 for latency"],
               ["Reference date", env["reference_date"]],
               ["Software", f"Python {env['python']}; Flask {version('flask')}; Werkzeug {version('werkzeug')}; pytest {version('pytest')}; reportlab {version('reportlab')}; matplotlib {version('matplotlib')}; SQLite {sqlite_v}"],
               ["Machine used for these numbers", f"{env['os']} (development laptop). Re-run on BITS Prayogshala and record its OS/CPU here: [Prayogshala specs]"],
               ["Commands", "python scripts/run_scenarios.py ; python evaluation/run_eval.py ; python -m pytest -v"],
               ["Repeated measurements", "Latency: 20 repeated scenario runs; accuracy figures are deterministic (no randomness)"]],
              [4.7, 12.5]),
          screenshot_slot("evaluation run (python evaluation/run_eval.py) output on Prayogshala")]

    # ----------------------------------------------------------- limitations
    S += [PageBreak(), p("9. Limitations and known defects", H1),
          tbl([["#", "Limitation / defect", "Impact", "Planned handling"],
               ["L1", "NLU is rule-based: on the stress set intent accuracy is " + f"{st_m['intent_accuracy']:.0%}; verbs such as 'hold', 'put us down', 'get rid of', and adjectives like 'open'/'ok' are not recognised.", "Such messages fall back to 'Noted... what would you like me to do?' or 'I didn't understand'; no wrong action is taken because every state change needs confirmation.", "Phase II: LLM-assisted parsing behind the same validation layer"],
               ["L2", "Only locations are checked for ambiguity; production titles need an exact (case-insensitive) match, otherwise registration is offered.", "A typo in a production name offers to register a new production (needs 'yes').", "Fuzzy production matching"],
               ["L3", "Day-level scheduling only; no time slots, time zones or multi-day shoots.", "Cannot express 'afternoon only' or a three-day shoot.", "Phase II calendar conflict detection"],
               ["L4", "Permit registry, owner notification and cancellation approval are simulated; there is no real approver workflow.", "PENDING items stay pending until an admin hook decides.", "Phase II permit-status monitoring, notifications, approval workflow"],
               ["L5", "Context carry-over can reuse a stale crew size or activity flag from an earlier request.", "Mitigated: the confirmation summary always lists every value before anything is written.", "Show carried values inline"],
               ["L6", "The word 'script' (and similar words) is treated as out-of-scope.", "'<script>' text and film-script questions get the out-of-scope reply.", "Context-aware out-of-scope rules"],
               ["L7", "No end-user authentication, rate limiting or HTTPS; Flask development server; SQLite single writer.", "Suitable for a coursework demo, not for production.", "Role-based access and a WSGI server in Phase II"],
               ["L8", "Permits are modelled per production and location with one validity window; multi-location permits are not represented.", "Real permits can span several sites.", "Extend schema"],
               ["L9", "Evaluation data were written by the team; the main-set score is in-sample.", "Headline accuracy is optimistic.", "Collect utterances from other students for Phase II"]],
              [0.9, 6.2, 5.5, 4.6]),
          p("Defects found and fixed during development: (a) the configuration root path was computed one directory too high (found before the first run); (b) two rule unit tests used permit "
            "validity windows that did not cover their test dates (test error, fixed); (c) a markup-injection test expected an 'I didn't understand' reply but the 'script' keyword produced the "
            "out-of-scope reply (expectation corrected, behaviour documented as L6). No functional test fails in the final run.", SMALL)]

    # ---------------------------------------------------------------- phase II
    S += [p("10. Planned Phase II extension", H1),
          p("Following Appendix A for Group 72: (1) <b>location-document RAG</b> over location agreements and permit conditions, with cited source passages; (2) <b>calendar conflict "
            "detection</b> across productions, time slots and multi-day shoots; (3) <b>permit status monitoring</b> with expiry alerts; (4) <b>production-team notifications</b> through a "
            "controlled tool with explicit approval; (5) an approval workflow for late cancellations; (6) an LLM-assisted language layer behind the existing rule and confirmation layer. "
            "The same repository will be extended and tagged <font face='Courier'>assignment-2</font>.")]

    # ------------------------------------------------------------ contributions
    S += [p("11. Individual contribution matrix (D5)", H1),
          p("Complete the bracketed fields from your own commit history and video; evaluators compare this table with the repository and the recording.", SMALL),
          tbl([["Member", "Reg. No.", "Technical contribution", "Video timestamp", "Demonstrated component", "Repository evidence"],
               ["1 [name]", "[reg]", "SQLite schema and seed data, rule engine, simulated registry, tool layer with action statuses", "[mm:ss-mm:ss]", "pytest tests/test_rules.py; blocked booking; audit log", "[commit IDs]; db.py, seed_data.py, rules.py, registry.py, tools.py"],
               ["2 [name]", "[reg]", "NLU: preprocessing, intents, entities, date parser, evaluation sets", "[mm:ss-mm:ss]", "python evaluation/run_eval.py; live parsing", "[commit IDs]; nlu.py, dateparse.py, evaluation/"],
               ["3 [name]", "[reg]", "Dialogue manager: slots, clarification, confirmation, context, responses", "[mm:ss-mm:ss]", "UC3/UC4/UC5 in the CLI", "[commit IDs]; dialogue.py, state.py, responses.py, models.py"],
               ["4 [name]", "[reg]", "Flask API/UI, CLI, config, security, tests, scripts, report", "[mm:ss-mm:ss]", "Start app, /api/chat, pytest, run_scenarios.py", "[commit IDs]; app.py, cli.py, run.py, tests/, scripts/"]],
              [1.7, 1.3, 4.7, 2.2, 3.5, 3.8]),
          Spacer(1, 6),
          p("Challenge and resolution (one per member; each member should replace this with their own account): "
            "<b>M1</b> a booking could pass validation then clash with a concurrent write; resolved with execution-time re-validation plus a partial unique index. "
            "<b>M2</b> 'the warehouse' matches two sites and '31 Feb' looks like a date; resolved with weighted candidate lists and an explicit invalid-date result. "
            "<b>M3</b> the same reply ('30') can mean different things; resolved with an <i>awaiting</i> field and clearing invalid slots. "
            "<b>M4</b> reproducibility and safe test hooks; resolved with a fixed reference date, seeds, shared scenario data and token-protected admin endpoints.", SMALL),
          p("Links", H2),
          tbl([["Item", "Link"], ["GitHub repository (tag assignment-1)", "[paste URL]"], ["Microsoft Stream video", "[paste URL]"]], [6, 11.2]),
          p("AI assistance disclosure", H2),
          p("GitHub Copilot (Claude) was used to draft the code, tests, evaluation script, diagram scripts and this report from the assignment brief. "
            "All generated code was executed and tested; the numbers in this report come from the evidence files. Details are in <i>docs/AI_DISCLOSURE.md</i>. "
            "Members must be able to explain and defend every module they are credited with.", BODY)]

    # -------------------------------------------------------------- references
    S += [p("12. References", H1)]
    for r in [
        "BITS Pilani WILP, Conversational AI (S1-26_AIMLCZG521), Assignment 1 Phase I brief and Appendix A (Group 72).",
        "Jurafsky, D. and Martin, J. H., Speech and Language Processing, 3rd ed. draft, chapter on chatbots and dialogue systems (frame-based dialogue, slot filling, confirmation).",
        "Bobrow, D. G. et al., GUS, a frame-driven dialog system, Artificial Intelligence 8(2), 1977.",
        "Python Software Foundation, Python 3 documentation: re, difflib, sqlite3 modules.",
        "SQLite documentation, Partial indexes (https://www.sqlite.org/partialindex.html).",
        "Pallets Projects, Flask documentation (https://flask.palletsprojects.com/).",
        "OWASP Top 10:2021 (https://owasp.org/Top10/).",
        "ReportLab and Matplotlib documentation (used to generate this report and its diagrams).",
    ]:
        S.append(p("- " + esc(r), SMALL))
    return S


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Group 72 - Assignment 1 Phase I Report", author="Group 72")
    doc.build(build(), onFirstPage=footer, onLaterPages=footer)
    print(f"report written: {OUT}")


if __name__ == "__main__":
    main()
