"""Dialogue state and its SQLite-backed persistence."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from .db import Database, now_iso

HISTORY_LIMIT = 30


@dataclass
class DialogueState:
    session_id: str
    turn: int = 0
    # carried context (remembered across turns so the user never repeats it)
    production_id: int | None = None
    production_title: str | None = None
    location_id: str | None = None
    date: str | None = None
    crew_size: int | None = None
    flags: dict[str, bool] = field(default_factory=dict)
    permit_type: str | None = None
    booking_id: int | None = None
    last_booking_id: int | None = None
    # dialogue control
    pending_intent: str | None = None
    awaiting: str | None = None  # a slot name, "location_choice" or "confirmation"
    candidates: list[str] = field(default_factory=list)
    pending_action: dict[str, Any] | None = None
    pending_registration: str | None = None
    last_intent: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    def add_history(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})
        del self.history[:-HISTORY_LIMIT]

    def clear_task(self) -> None:
        self.pending_intent = None
        self.awaiting = None
        self.candidates = []
        self.pending_action = None
        self.pending_registration = None
        self.permit_type = None
        self.booking_id = None

    def snapshot(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("history")
        return d


class StateStore:
    def __init__(self, db: Database):
        self.db = db

    def load(self, session_id: str) -> DialogueState:
        with self.db.connect() as conn:
            row = conn.execute("SELECT state_json FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            return DialogueState(session_id=session_id)
        data = json.loads(row["state_json"])
        known = DialogueState.__dataclass_fields__.keys()
        return DialogueState(**{k: v for k, v in data.items() if k in known})

    def save(self, state: DialogueState) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, state_json, updated_at) VALUES (?,?,?)"
                " ON CONFLICT(session_id) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at",
                (state.session_id, json.dumps(asdict(state)), now_iso()),
            )

    def delete(self, session_id: str) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
