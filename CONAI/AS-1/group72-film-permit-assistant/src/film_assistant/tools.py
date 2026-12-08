"""Backend actions the dialogue manager may call. Each returns an explicit ActionStatus."""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date

from . import rules
from .config import Settings
from .db import Database, now_iso, row_to_location
from .models import ActionStatus, ToolResult
from .registry import PermitRegistry, RegistryUnavailable

log = logging.getLogger("film_assistant.tools")


class ToolBox:
    def __init__(self, db: Database, registry: PermitRegistry, settings: Settings):
        self.db = db
        self.registry = registry
        self.settings = settings

    # ---- catalogue lookups -------------------------------------------------
    def list_locations(self) -> list[dict]:
        with self.db.connect() as conn:
            return [row_to_location(r) for r in conn.execute("SELECT * FROM locations ORDER BY id")]

    def get_location(self, location_id: str) -> dict | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM locations WHERE id=?", (location_id,)).fetchone()
        return row_to_location(row) if row else None

    def list_productions(self) -> list[str]:
        with self.db.connect() as conn:
            return [r["title"] for r in conn.execute("SELECT title FROM productions ORDER BY id")]

    def production_id(self, title: str) -> int | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT id FROM productions WHERE title=?", (title,)).fetchone()
        return row["id"] if row else None

    def production_title(self, production_id: int) -> str:
        with self.db.connect() as conn:
            return conn.execute("SELECT title FROM productions WHERE id=?", (production_id,)).fetchone()["title"]

    def register_production(self, session_id: str, title: str) -> ToolResult:
        try:
            with self.db.connect() as conn:
                conn.execute("INSERT INTO productions(title) VALUES (?)", (title,))
        except sqlite3.IntegrityError:
            return ToolResult(ActionStatus.FAILED, f"A production called '{title}' already exists.")
        self.audit(session_id, "register_production", ActionStatus.SUCCESS, {"title": title})
        return ToolResult(ActionStatus.SUCCESS, f"Production '{title}' registered in the local database.")

    # ---- read-only checks --------------------------------------------------
    def active_bookings(self, location_id: str, on: str) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bookings WHERE location_id=? AND shoot_date=? AND status IN ('CONFIRMED','CANCELLATION_REQUESTED')",
                (location_id, on),
            ).fetchall()
        return [dict(r) for r in rows]

    def check_availability(self, location: dict, on: str) -> ToolResult:
        findings = rules.check_date_only(location, on, self.settings.today())
        findings += [
            rules.Finding("DOUBLE_BOOKING", f"{location['name']} is already reserved on {rules.pretty(on)}.")
            for _ in self.active_bookings(location["id"], on)
        ]
        status = ActionStatus.BLOCKED if findings else ActionStatus.SUCCESS
        return ToolResult(status, "", {"findings": findings})

    def evaluate_booking(self, production_id: int | None, location: dict, on: str, crew: int | None,
                         flags: dict[str, bool]) -> ToolResult:
        """Verify permits via the registry and apply all rules. FAILED means 'could not verify'."""
        if production_id is None:
            rows: list[dict] = []
        else:
            try:
                rows = self.registry.fetch(production_id, location["id"])
            except RegistryUnavailable:
                log.warning("permit registry unavailable during evaluation")
                return ToolResult(
                    ActionStatus.FAILED,
                    "The permit registry is not reachable right now, so I cannot verify permits.",
                )
        report = rules.evaluate(location, rows, self.active_bookings(location["id"], on), on, crew, flags,
                                self.settings.today(), production_id)
        return ToolResult(ActionStatus.SUCCESS, "", {"report": report})

    def list_bookings(self, production_id: int) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT b.*, l.name AS location_name FROM bookings b JOIN locations l ON l.id=b.location_id"
                " WHERE b.production_id=? ORDER BY b.shoot_date, b.id",
                (production_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def free_locations(self, on: str) -> list[dict]:
        today = self.settings.today()
        return [
            loc for loc in self.list_locations()
            if not rules.check_date_only(loc, on, today) and not self.active_bookings(loc["id"], on)
        ]

    # ---- state-changing actions -------------------------------------------
    def book(self, session_id: str, production_id: int, location: dict, on: str, crew: int,
             flags: dict[str, bool]) -> ToolResult:
        """Re-validates at execution time, then writes the booking. Owner notification is simulated."""
        ev = self.evaluate_booking(production_id, location, on, crew, flags)
        if ev.status is ActionStatus.FAILED:
            self.audit(session_id, "book", ActionStatus.FAILED, {"reason": "registry unavailable", "location": location["id"], "date": on})
            return ToolResult(ActionStatus.FAILED, ev.message + " No booking was created.")
        report: rules.Report = ev.data["report"]
        if not report.allowed:
            self.audit(session_id, "book", ActionStatus.BLOCKED, {"findings": [f.code for f in report.blocking]})
            return ToolResult(ActionStatus.BLOCKED, "No booking was created.", {"report": report})
        try:
            with self.db.connect() as conn:
                ts = now_iso()
                cur = conn.execute(
                    "INSERT INTO bookings(production_id, location_id, shoot_date, crew_size, night, drone, pyro,"
                    " status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,'CONFIRMED',?,?)",
                    (production_id, location["id"], on, crew, int(flags.get("night", False)),
                     int(flags.get("drone", False)), int(flags.get("pyro", False)), ts, ts),
                )
                booking_id = cur.lastrowid
        except sqlite3.IntegrityError:
            self.audit(session_id, "book", ActionStatus.BLOCKED, {"reason": "unique index: double booking"})
            return ToolResult(ActionStatus.BLOCKED, f"{location['name']} was reserved by someone else a moment ago. No booking was created.")
        self.audit(session_id, "book", ActionStatus.SUCCESS, {"booking_id": booking_id, "location": location["id"], "date": on})
        notice = ToolResult(
            ActionStatus.SIMULATED,
            f"Notification to the {location['name']} owner: simulated only; no email or message was sent.",
        )
        self.audit(session_id, "notify_owner", ActionStatus.SIMULATED, {"booking_id": booking_id})
        return ToolResult(ActionStatus.SUCCESS, f"Booking #{booking_id} recorded.", {"booking_id": booking_id}, [notice])

    def apply_permits(self, session_id: str, production_id: int, location: dict, on: str,
                      permit_types: list[str]) -> list[ToolResult]:
        results: list[ToolResult] = []
        for ptype in permit_types:
            label = rules.PERMIT_LABELS.get(ptype, ptype)
            try:
                sub = self.registry.submit(production_id, location["id"], ptype, on)
            except RegistryUnavailable:
                self.audit(session_id, "apply_permit", ActionStatus.FAILED, {"permit": ptype})
                results.append(ToolResult(ActionStatus.FAILED, f"{label}: the permit registry is not reachable; no application was submitted."))
                continue
            self.audit(session_id, "apply_permit", ActionStatus.SIMULATED, {"permit": ptype, **sub})
            pending = ToolResult(
                ActionStatus.PENDING_APPROVAL,
                f"{label} for {rules.pretty(on)} is awaiting the authority's decision. It does not count as approved yet.",
            )
            results.append(ToolResult(
                ActionStatus.SIMULATED,
                f"{label}: application {sub['reference_no']} recorded. No real authority was contacted.",
                sub, [pending],
            ))
        return results

    def cancel_booking(self, session_id: str, production_id: int, booking_id: int) -> ToolResult:
        today = self.settings.today()
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT b.*, l.name AS location_name FROM bookings b JOIN locations l ON l.id=b.location_id"
                " WHERE b.id=? AND b.production_id=?", (booking_id, production_id)).fetchone()
            if row is None:
                self.audit(session_id, "cancel_booking", ActionStatus.BLOCKED, {"booking_id": booking_id})
                return ToolResult(ActionStatus.BLOCKED, f"I can't find booking #{booking_id} for your production, so nothing was changed.")
            if row["status"] == "CANCELLED":
                return ToolResult(ActionStatus.BLOCKED, f"Booking #{booking_id} is already cancelled.")
            if row["status"] == "CANCELLATION_REQUESTED":
                return ToolResult(ActionStatus.BLOCKED, f"A cancellation for booking #{booking_id} is already awaiting approval.")
            days_left = (date.fromisoformat(row["shoot_date"]) - today).days
            if days_left < self.settings.cancel_approval_window_days:
                conn.execute("UPDATE bookings SET status='CANCELLATION_REQUESTED', updated_at=? WHERE id=?", (now_iso(), booking_id))
                status, msg = ActionStatus.PENDING_APPROVAL, (
                    f"Cancellation of booking #{booking_id} ({row['location_name']}, {rules.pretty(row['shoot_date'])}) needs production-manager "
                    f"approval because the shoot is within {self.settings.cancel_approval_window_days} days. "
                    "The booking stays active until it is approved.")
            else:
                conn.execute("UPDATE bookings SET status='CANCELLED', updated_at=? WHERE id=?", (now_iso(), booking_id))
                status, msg = ActionStatus.SUCCESS, (
                    f"Booking #{booking_id} ({row['location_name']}, {rules.pretty(row['shoot_date'])}) is cancelled in the booking database.")
        self.audit(session_id, "cancel_booking", status, {"booking_id": booking_id})
        return ToolResult(status, msg)

    # ---- audit -------------------------------------------------------------
    def audit(self, session_id: str | None, action: str, status: ActionStatus, detail: dict) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO audit_log(ts, session_id, action, status, detail) VALUES (?,?,?,?,?)",
                (now_iso(), session_id, action, status.value, json.dumps(detail, default=str)),
            )
