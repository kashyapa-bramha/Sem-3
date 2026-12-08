"""Simulated external permit registry.

Stands in for a council/permit-authority service. Reads and writes the local permits table, but is
treated as an *external* dependency: it can be offline, and submissions to it are SIMULATED.
"""
from __future__ import annotations

from .db import Database, now_iso


class RegistryUnavailable(RuntimeError):
    """Raised when the (simulated) permit registry cannot be reached."""


class PermitRegistry:
    def __init__(self, db: Database, online: bool = True):
        self.db = db
        self.online = online

    def set_online(self, online: bool) -> None:
        self.online = online

    def _require_online(self) -> None:
        if not self.online:
            raise RegistryUnavailable("permit registry is offline")

    def fetch(self, production_id: int, location_id: str) -> list[dict]:
        self._require_online()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM permits WHERE production_id=? AND location_id=?", (production_id, location_id)
            ).fetchall()
        return [dict(r) for r in rows]

    def submit(self, production_id: int, location_id: str, permit_type: str, shoot_date: str) -> dict:
        """Record a PENDING application. No real authority is contacted."""
        self._require_online()
        with self.db.connect() as conn:
            cur = conn.execute(
                "INSERT INTO permits(production_id, location_id, permit_type, status, valid_from, valid_to,"
                " reference_no, note, updated_at) VALUES (?,?,?,'PENDING',?,?,NULL,'simulated application',?)",
                (production_id, location_id, permit_type, shoot_date, shoot_date, now_iso()),
            )
            pid = cur.lastrowid
            ref = f"SIM-{permit_type[:3]}-{pid:05d}"
            conn.execute("UPDATE permits SET reference_no=? WHERE id=?", (ref, pid))
        return {"permit_id": pid, "reference_no": ref}

    def decide(self, permit_id: int, decision: str) -> bool:
        """Stand-in for the authority's decision (admin/demo use only)."""
        status = {"approve": "APPROVED", "reject": "REJECTED"}.get(decision)
        if status is None:
            raise ValueError("decision must be 'approve' or 'reject'")
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE permits SET status=?, updated_at=? WHERE id=? AND status='PENDING'",
                (status, now_iso(), permit_id),
            )
            return cur.rowcount == 1
