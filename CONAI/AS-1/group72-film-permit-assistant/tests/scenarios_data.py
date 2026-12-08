"""Shared scenario definitions used by pytest and by scripts/run_scenarios.py (evidence generation).

Each Turn lists substrings that MUST appear (expect) and MUST NOT appear (forbid) in the bot reply.
Matching is case-insensitive.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Turn:
    say: str
    expect: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()
    before: Callable | None = None  # optional hook run before sending (e.g. toggle a tool offline)


@dataclass
class Scenario:
    id: str
    title: str
    category: str  # "use-case" | "multi-turn" | "negative"
    objective: str
    turns: list[Turn]
    today: str = "2026-12-06"
    setup: Callable | None = None
    check: Callable | None = None  # check(svc) -> error string or None
    expected_outcome: str = ""


def _count(svc, sql: str, *args) -> int:
    with svc.db.connect() as conn:
        return conn.execute(sql, args).fetchone()[0]


def _prod(title: str) -> str:
    return f"(SELECT id FROM productions WHERE title='{title}')"


def _check_booking_created(svc):
    n = _count(svc, f"SELECT COUNT(*) FROM bookings WHERE location_id='L1' AND shoot_date='2027-01-15' AND production_id={_prod('Monsoon Diaries')} AND status='CONFIRMED'")
    return None if n == 1 else f"expected exactly 1 confirmed booking, found {n}"


def _check_two_pending(svc):
    n = _count(svc, f"SELECT COUNT(*) FROM permits WHERE production_id={_prod('Monsoon Diaries')} AND location_id='L4' AND status='PENDING'")
    return None if n == 2 else f"expected 2 pending permits, found {n}"


def _check_cancelled(svc):
    st = _count(svc, "SELECT COUNT(*) FROM bookings WHERE id=2 AND status='CANCELLED'")
    return None if st == 1 else "booking #2 should be CANCELLED"


def _check_cancel_requested(svc):
    st = _count(svc, "SELECT COUNT(*) FROM bookings WHERE id=2 AND status='CANCELLATION_REQUESTED'")
    return None if st == 1 else "booking #2 should be CANCELLATION_REQUESTED"


def _check_no_new_booking(svc):
    n = _count(svc, "SELECT COUNT(*) FROM bookings")
    return None if n == 3 else f"booking count changed: {n} (expected the 3 seeded rows)"


def _check_booking2_untouched(svc):
    n = _count(svc, "SELECT COUNT(*) FROM bookings WHERE id=2 AND status='CONFIRMED'")
    return None if n == 1 else "booking #2 must remain CONFIRMED"


def _check_registered(svc):
    n = _count(svc, "SELECT COUNT(*) FROM productions WHERE title='Blue Horizon'")
    return None if n == 1 else "production 'Blue Horizon' should be registered"


def _offline(svc):
    svc.registry.set_online(False)


def _online(svc):
    svc.registry.set_online(True)


M = "I'm with Monsoon Diaries"

SCENARIOS: list[Scenario] = [
    Scenario(
        "UC1", "Permit status check with follow-up", "use-case",
        "User checks whether a location's permits are cleared; a follow-up reuses the remembered date.",
        [
            Turn("We're shooting Monsoon Diaries", ("Monsoon Diaries",)),
            Turn("Is Old Fort Courtyard approved for 10 Feb 2027?",
                 ("Heritage approval: PENDING", "Filming permit: APPROVED", "Owner consent: APPROVED", "Not cleared"),
                 ("Permits are cleared",)),
            Turn("What about Harbour Warehouse?",
                 ("Harbour Warehouse", "Permits are cleared", "Using 10 Feb 2027 from earlier"), ("For which date",)),
        ],
        expected_outcome="Old Fort shows Heritage approval PENDING and is not cleared; Harbour Warehouse is cleared; the date is reused without asking.",
    ),
    Scenario(
        "UC2", "Location restrictions with context carry-over", "use-case",
        "User asks about drones, then crew limit and night shooting without repeating the location.",
        [
            Turn("Can we fly a drone at Old Fort Courtyard?", ("Drones are NOT allowed",)),
            Turn("And what's the crew limit there?", ("30 people", "Old Fort Courtyard"), ("Which location",)),
            Turn("What about night shooting?", ("Night shoots are NOT allowed",), ("Which location",)),
        ],
        expected_outcome="All three answers refer to Old Fort Courtyard; the location is asked only once (never).",
    ),
    Scenario(
        "UC3", "Availability check with ambiguity clarification", "use-case",
        "An ambiguous location name triggers a clarification question; later turns reuse the date.",
        [
            Turn("Is the warehouse free on 22 Jan 2027?", ("More than one location matches", "Harbour Warehouse", "Riverside Warehouse")),
            Turn("the second one", ("Riverside Warehouse is available on 22 Jan 2027",)),
            Turn("And Harbour Warehouse?", ("Harbour Warehouse is NOT available", "already reserved"), ("For which date", "Silver Reel")),
        ],
        expected_outcome="Bot asks which warehouse, answers for Riverside, then reports Harbour as reserved without naming the other production.",
    ),
    Scenario(
        "UC4", "Booking with confirmation (success + simulated notification)", "use-case",
        "Multi-turn booking: production remembered, crew size requested, explicit confirmation, success and simulated owner notice.",
        [
            Turn("Hi", ("Hello",)),
            Turn(M, ("Monsoon Diaries",)),
            Turn("Book Harbour Warehouse for 15 Jan 2027", ("How many crew",), ("Which production",)),
            Turn("25 people", ("Please confirm", "Harbour Warehouse", "15 Jan 2027", "Crew: 25", "3 of 3")),
            Turn("yes", ("[SUCCESS] Booking #", "[SIMULATED]", "no email or message was sent")),
        ],
        check=_check_booking_created,
        expected_outcome="One confirmed booking row exists; reply tags SUCCESS for the DB write and SIMULATED for the owner notice.",
    ),
    Scenario(
        "UC5", "Blocked booking, then simulated permit application", "use-case",
        "Booking is refused because permits are rejected/missing; user applies for them (simulated, pending).",
        [
            Turn(M, ("Monsoon Diaries",)),
            Turn("Book City Market Street on 20 Feb 2027 with 30 crew",
                 ("[BLOCKED]", "Road closure permit was REJECTED", "Police NOC has no application", "apply for the missing permits"),
                 ("[SUCCESS]",)),
            Turn("apply for the missing permits", ("Road closure permit", "Police NOC", "SIMULATION", "yes")),
            Turn("yes", ("[SIMULATED]", "[PENDING APPROVAL]", "SIM-", "No real authority"), ("[SUCCESS]",)),
            Turn("Book City Market Street on 20 Feb 2027 with 30 crew", ("[BLOCKED]", "still PENDING"), ("[SUCCESS]",)),
        ],
        check=_check_two_pending,
        expected_outcome="Booking blocked twice; two PENDING permit rows created; pending permits are not treated as approved.",
    ),
    Scenario(
        "UC6", "List and cancel a booking", "use-case",
        "Bookings are listed and a far-future booking is cancelled after confirmation.",
        [
            Turn("I'm with Silver Reel", ("Silver Reel",)),
            Turn("show my bookings", ("#2", "Lakeside Park", "#3", "Harbour Warehouse")),
            Turn("cancel booking 2", ("Cancel booking #2",)),
            Turn("yes", ("[SUCCESS]", "cancelled")),
        ],
        check=_check_cancelled,
        expected_outcome="Booking #2 status becomes CANCELLED.",
    ),
    Scenario(
        "UC7", "Late cancellation needs approval", "use-case",
        "A cancellation within 3 days of the shoot is recorded as pending approval, not as done.",
        [
            Turn("I'm with Silver Reel", ("Silver Reel",)),
            Turn("cancel booking 2", ("Cancel booking #2",)),
            Turn("yes", ("[PENDING APPROVAL]", "stays active"), ("[SUCCESS]",)),
        ],
        today="2027-01-19",
        check=_check_cancel_requested,
        expected_outcome="Booking #2 becomes CANCELLATION_REQUESTED and the reply says it stays active.",
    ),
    Scenario(
        "UC8", "Free locations on a date", "use-case",
        "User asks which locations are free; reserved ones are excluded.",
        [Turn("Which locations are free on 20 Jan 2027?", ("Harbour Warehouse", "Sunrise Beach"), ("Lakeside Park",))],
        expected_outcome="Lakeside Park (reserved on 20 Jan) is not listed.",
    ),
    Scenario(
        "UC9", "Night-shoot booking confirmed then declined", "use-case",
        "A booking that needs a night-shoot permit passes validation; the user declines at confirmation.",
        [
            Turn("I'm with Neon Alley", ("Neon Alley",)),
            Turn("Book City Market Street for 25 Feb 2027 with 20 crew, night shoot", ("Please confirm", "night shoot", "4 of 4")),
            Turn("no", ("cancelled that request", "Nothing was changed")),
        ],
        check=_check_no_new_booking,
        expected_outcome="No booking row is created after the user says no.",
    ),
    Scenario(
        "UC10", "Register an unknown production", "use-case",
        "An unknown production title requires confirmation before a database record is created.",
        [
            Turn("I'm with Blue Horizon", ("don't have a production called \"Blue Horizon\"",)),
            Turn("yes", ("[SUCCESS]", "registered", "no permits on file")),
        ],
        check=_check_registered,
        expected_outcome="Production row created only after explicit confirmation.",
    ),
    # ------------------------------------------------------------------ negative / edge tests
    Scenario(
        "N1", "Invalid calendar date, then recovery", "negative",
        "31 Feb is rejected, the bot asks again, and the flow completes with a valid date.",
        [
            Turn(M, ("Monsoon Diaries",)),
            Turn("Book Harbour Warehouse for 31 Feb 2027", ("not a valid calendar date", "For which date"), ("[SUCCESS]",)),
            Turn("15 Jan 2027", ("How many crew",)),
        ],
        check=_check_no_new_booking,
        expected_outcome="No booking is created; the conversation recovers and continues.",
    ),
    Scenario(
        "N2", "Unknown location", "negative", "A location outside the catalogue is not guessed.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book the Eiffel Tower on 15 Jan 2027", ("don't have a location called \"Eiffel Tower\"", "Which location"), ("[SUCCESS]",))],
        check=_check_no_new_booking,
        expected_outcome="Bot refuses to invent a location and asks again.",
    ),
    Scenario(
        "N3", "Permit registry offline (unavailable tool) and recovery", "negative",
        "With the registry down, the bot reports FAILED, assumes nothing and creates no booking; it recovers when the registry is back.",
        [
            Turn(M, ("Monsoon Diaries",)),
            Turn("Is Harbour Warehouse approved for 15 Jan 2027?", ("[FAILED]", "not reachable", "not assumed anything"), ("APPROVED", "[SUCCESS]"), before=_offline),
            Turn("Book Harbour Warehouse for 15 Jan 2027 with 20 crew", ("[FAILED]", "No booking was created"), ("[SUCCESS]",)),
            Turn("book it", ("[FAILED]",), (), None),
            Turn("book it", ("Please confirm",), ("[FAILED]",), before=_online),
        ],
        check=_check_no_new_booking,
        expected_outcome="Three FAILED replies, no DB changes; after the registry returns the same context leads straight to a confirmation.",
    ),
    Scenario(
        "N4", "Date in the past", "negative", "A past shoot date is refused.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book Harbour Warehouse for 1 Jan 2020 with 10 crew", ("[BLOCKED]", "in the past"), ("[SUCCESS]",))],
        check=_check_no_new_booking, expected_outcome="BLOCKED; no booking.",
    ),
    Scenario(
        "N5", "Empty and over-long input", "negative", "Input validation happens before NLU.",
        [Turn("    ", ("empty",)), Turn("a" * 501, ("too long",))],
        expected_outcome="Friendly validation errors; no crash.",
    ),
    Scenario(
        "N6", "Out-of-scope request", "negative", "The bot declines tasks it cannot do.",
        [Turn("What's the weather like at the beach tomorrow?", ("outside what I can help with",), ("Sunrise Beach",))],
        expected_outcome="Polite refusal without hallucinated weather.",
    ),
    Scenario(
        "N7", "Crew over limit plus unresolved permit", "negative", "Several rule violations are all reported.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book Old Fort Courtyard for 10 Feb 2027 with 45 crew",
              ("[BLOCKED]", "exceeds the Old Fort Courtyard limit of 30", "Heritage approval is still PENDING"))],
        check=_check_no_new_booking, expected_outcome="BLOCKED with both reasons.",
    ),
    Scenario(
        "N8", "Confirmation with nothing pending", "negative", "A stray 'yes' does not trigger any action.",
        [Turn("yes", ("nothing waiting for confirmation",), ("[SUCCESS]",))],
        check=_check_no_new_booking, expected_outcome="No action executed.",
    ),
    Scenario(
        "N9", "Cancelling another production's booking", "negative", "Booking ownership is enforced.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("cancel booking 2", ("[BLOCKED]", "can't find booking #2"), ("[SUCCESS]",))],
        check=_check_booking2_untouched, expected_outcome="Booking #2 untouched.",
    ),
    Scenario(
        "N10", "Invalid crew values then recovery", "negative", "Non-numeric and negative crew sizes are rejected.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book Harbour Warehouse for 15 Jan 2027", ("How many crew",)),
         Turn("abc", ("couldn't read", "How many crew")),
         Turn("-5", ("not valid", "How many crew")),
         Turn("20", ("Please confirm", "Crew: 20"))],
        check=_check_no_new_booking, expected_outcome="Bot re-asks twice and then proceeds to confirmation.",
    ),
    Scenario(
        "N11", "Injection-style and markup input", "negative", "Hostile text is treated as plain text.",
        [Turn("Book Harbour Warehouse'; DROP TABLE bookings;-- for 15 Jan 2027", (), ("traceback", "sqlite")),
         Turn("<script>alert(1)</script>", ("help",), ("traceback", "<script>alert"))],
        check=_check_no_new_booking, expected_outcome="No SQL error; tables intact; no booking created.",
    ),
    Scenario(
        "N12", "Double booking prevented", "negative", "A date reserved by another production blocks the booking without naming them.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book Harbour Warehouse for 22 Jan 2027 with 20 crew", ("[BLOCKED]", "already reserved by another production"), ("Silver Reel",))],
        check=_check_no_new_booking, expected_outcome="BLOCKED; privacy preserved.",
    ),
    Scenario(
        "N13", "Night shoot at a location that forbids it", "negative", "Activity restrictions are enforced.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book Old Fort Courtyard on 10 Feb 2027 with 20 crew for a night shoot", ("[BLOCKED]", "Night shoots are not allowed"))],
        check=_check_no_new_booking, expected_outcome="BLOCKED.",
    ),
    Scenario(
        "N14", "Incomplete request asks before acting", "negative", "A bare 'book' triggers slot questions, not guesses.",
        [Turn("book", ("Which production",))],
        check=_check_no_new_booking, expected_outcome="Clarification question only.",
    ),
    Scenario(
        "N15", "Blackout date", "negative", "A location blackout date is respected.",
        [Turn(M, ("Monsoon Diaries",)),
         Turn("Book Harbour Warehouse for 14 Feb 2027 with 20 crew", ("[BLOCKED]", "blackout"))],
        check=_check_no_new_booking, expected_outcome="BLOCKED.",
    ),
    Scenario(
        "N16", "Drone without a drone permit", "negative", "Extra permits triggered by the activity are required.",
        [Turn("I'm with Neon Alley", ("Neon Alley",)),
         Turn("Book City Market Street for 25 Feb 2027 with 20 crew and a drone", ("[BLOCKED]", "Drone permit has no application"), ("[SUCCESS]",))],
        check=_check_no_new_booking, expected_outcome="BLOCKED with the drone-permit reason.",
    ),
]

SCENARIO_BY_ID = {s.id: s for s in SCENARIOS}
